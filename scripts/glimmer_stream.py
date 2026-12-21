"""Compare the Glimmer per-token read budget to a measured Metal stream scan."""

import argparse
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_study as gl
from scripts.verify_shortlist_experts import require

SIZE = 1 << 30
PASSES = 16
ROUNDS = 9
SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void scan(device const uint4 *p, device uint *out,
                 uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    uint4 sum = 0;
    #pragma unroll
    for (uint k=0; k<16; k++) sum += p[i+k*n];
    uint total = simd_sum(sum.x+sum.y+sum.z+sum.w);
    if (!(i&31)) out[i>>5] = total;
}
"""


def check(record, cache_bytes):
    times = record["seconds"]
    require(
        record["bytes"] == SIZE
        and record["passes"] == PASSES
        and len(times) == ROUNDS
        and all(0 < t < math.inf for t in times)
        and record["gpu_sum"] == record["cpu_sum"] != 0
        and record["source"] == gl.sf.sha(SOURCE.encode())
        and cache_bytes > 0,
        "invalid stream comparison",
    )
    return {
        "median_read_gb_s": SIZE * PASSES / statistics.median(times) / 1e9,
        "fastest_read_gb_s": SIZE * PASSES / min(times) / 1e9,
        "cache_gb_s_at_36": 36 * cache_bytes / 1e9,
    }


def measure(path):
    gl.glimmer_archive.entropy._destination(path)
    scan = torch.mps.compile_shader(SOURCE).scan
    host = np.random.default_rng(17).integers(0, 2**32, size=SIZE // 4, dtype="u4")
    checksum = int(host.sum()) % (1 << 32)
    buf = torch.from_numpy(host.view("i4")).to("mps")
    del host
    threads = SIZE // (16 * 16)
    out = torch.empty(threads // 32, dtype=torch.int32, device="mps")
    times = []
    torch.mps.synchronize()
    for i in range(ROUNDS + 1):
        start = time.perf_counter()
        for _ in range(PASSES):
            scan(buf, out, threads=threads, group_size=256)
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        actual = int(out.cpu().numpy().view("u4").sum()) % (1 << 32)
        require(actual == checksum, "bad Metal checksum")
        if i:
            times.append(elapsed)
    record = {
        "bytes": SIZE,
        "passes": PASSES,
        "seconds": times,
        "gpu_sum": actual,
        "cpu_sum": checksum,
        "source": gl.sf.sha(SOURCE.encode()),
    }
    gl.write(path, record)
    print("Median GB/s", SIZE * PASSES / statistics.median(times) / 1e9)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    measure(p.parse_args().path)
