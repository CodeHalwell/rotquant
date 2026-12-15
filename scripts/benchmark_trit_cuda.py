"""Measure PTQ1_0 layer parity, latency and peak live Torch allocations on CUDA."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch

from rotquant.trit_cuda import _SOURCE, _nvcc, fused_trits
from rotquant.trits import TritLinear


def _measure(op, warmup, repeats):
    for _ in range(warmup):
        op()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    pairs = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        op()
        end.record()
        pairs.append((start, end))
    torch.cuda.synchronize()
    times = [start.elapsed_time(end) for start, end in pairs]
    return {
        "median_ms": statistics.median(times),
        "samples_ms": times,
        "peak_extra_torch_bytes": torch.cuda.max_memory_allocated() - before,
    }


@torch.inference_mode()
def benchmark(args):
    if not torch.cuda.is_available() or not torch.version.cuda or not _nvcc():
        raise RuntimeError("requires NVIDIA CUDA and nvcc")
    if args.rotation & (args.rotation - 1) or args.rotation > 1024 or args.width % args.rotation:
        raise ValueError("rotation must be a power of two up to 1024 dividing width")
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    source = torch.nn.Linear(args.width, args.rows, bias=False, device="cuda", dtype=dtype)
    layer = TritLinear.from_linear(source, block=args.rotation, seed=args.seed).eval()
    del source
    results = []
    for tokens in args.tokens:
        x = torch.randn(1, tokens, args.width, device="cuda", dtype=dtype)

        def project(value=x):
            return layer(value)

        reference = project()
        with fused_trits(strict=True):
            candidate = project()  # Exclude compilation and first launch from timings.
        torch.cuda.synchronize()
        tol = 2e-3 if dtype == torch.float16 else 2e-5
        torch.testing.assert_close(candidate, reference, rtol=tol, atol=tol)
        diff = (candidate.float() - reference.float()).abs()
        row = {
            "tokens": tokens,
            "max_abs_error": diff.max().item(),
            "mean_abs_error": diff.mean().item(),
            "tolerance": {"atol": tol, "rtol": tol},
        }
        del reference, candidate, diff
        row["portable"] = _measure(project, args.warmup, args.repeats)
        with fused_trits(strict=True):
            row["fused"] = _measure(project, args.warmup, args.repeats)
        latency = row["fused"]["median_ms"]
        if not math.isfinite(latency) or latency <= 0:
            raise RuntimeError("unmeasurable fused latency")
        row["speedup"] = row["portable"]["median_ms"] / latency
        results.append(row)
    return {
        "protocol": "rotquant-trit-cuda-layer-v1",
        "scope": "One synthetic projection. Times exclude fitting, compilation and warm-up.",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "kernel_sha256": hashlib.sha256(_SOURCE.read_bytes()).hexdigest(),
        "dtype": args.dtype,
        "width": args.width,
        "rows": args.rows,
        "rotation": args.rotation,
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "stored_bytes": layer.blocks.nbytes + layer.act_rotation.signs.nbytes,
        "results": results,
    }


def _positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=_positive, default=2560)
    parser.add_argument("--rows", type=_positive, default=4096)
    parser.add_argument("--rotation", type=_positive, default=512)
    parser.add_argument("--tokens", type=_positive, nargs="+", default=[1, 32])
    parser.add_argument("--warmup", type=_positive, default=3)
    parser.add_argument("--repeats", type=_positive, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    result = benchmark(args)
    body = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
