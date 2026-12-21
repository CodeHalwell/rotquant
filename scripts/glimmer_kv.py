"""RotQuant K/V storage for Glimmer's two 128-channel Metal KV heads."""

from functools import lru_cache

import torch

from rotquant.kv_cache import KVQuantConfig, build_kv_rotation, build_scalar_codebook
from scripts import glimmer_fast as fast


def config(bits):
    if bits not in (4, 8):
        raise ValueError("Expected a 4 or 8 bit RotQuant KV cache")
    return KVQuantConfig(bits=bits, group_size=128, rotation_block=128, seed=0)


@lru_cache(maxsize=2)
def source(bits):
    cfg = config(bits)
    grid = build_scalar_codebook(cfg.codebook, 1 << bits).centroids
    bounds = (grid[:-1] + grid[1:]) * 0.5

    def values(x):
        return ",".join(str(float(v)) + "f" for v in x)

    text = ["#include <metal_stdlib>", "using namespace metal;", f"#define RQ_BITS {bits}"]
    for name, value in (("ksign", False), ("vsign", True)):
        signs = build_kv_rotation(128, cfg, value=value).signs
        v = ",".join("float4(" + values(row) + ")" for row in signs.reshape(32, 4))
        text.append(f"constant float4 rq_{name}[32] = {{{v}}};")
    for name, data in (("grid", grid), ("bounds", bounds)):
        text.append(f"constant float rq_{name}[{len(data)}] = {{{values(data)}}};")
    text.append(fast.SHADER.with_name("glimmer_kv.metal").read_text())
    return "\n".join(text) + "\n"


class Packed:
    """No persistent FP32 shadow. Batch prefill stores its post-RoPE keys directly."""

    def __init__(self, capacity, bits, layers=52):
        if not 1 <= capacity <= 2048 or not 1 <= layers <= 52:
            raise ValueError("Invalid KV capacity")
        self.source = source(bits)
        self.bits = bits
        self.lib = torch.mps.compile_shader(self.source)
        self.phase = fast.phases(capacity)
        self.kv = [
            torch.empty((capacity, 4, 1 + 4 * bits), device="mps", dtype=torch.int32)
            for _ in range(layers)
        ]

    def store(self, layer, x):
        if (
            x.dtype != torch.float32
            or x.device.type != "mps"
            or x.ndim != 3
            or x.shape[1:] != (4, 128)
            or not 0 <= layer < len(self.kv)
            or not 1 <= len(x) <= len(self.kv[layer])
        ):
            raise ValueError("Invalid prefill KV")
        self.lib.rq_prefill(x.contiguous(), self.kv[layer], threads=len(x) * 128, group_size=128)
