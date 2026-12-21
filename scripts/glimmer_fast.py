"""Reusable Metal projections from Glimmer rANS packets."""

from dataclasses import dataclass
from statistics import median
from time import perf_counter

import numpy as np
import torch

from scripts import glimmer_metal as gm

SHADER = gm.GPU.with_name("glimmer_fast.metal")


@dataclass
class Projection:
    codes: torch.Tensor
    coeff: torch.Tensor
    width: int

    @property
    def nbytes(self):
        return self.codes.nbytes + self.coeff.nbytes


class Fast(gm.Metal):
    def __init__(self):
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal is required")
        self.lib = torch.mps.compile_shader(gm.GPU.read_text() + "\n" + SHADER.read_text())
        self.lut = torch.empty(32 * 4096, dtype=torch.int32, device="mps")

    def load(self, frame, width):
        n, stripe, _ = gm.inspect_packet(frame, width)
        threads = n // stripe
        raw = torch.from_numpy(np.frombuffer(frame, "u1").copy()).to("mps")
        codes = torch.empty((n, 32), device="mps", dtype=torch.int32)
        coeff = torch.empty((n, 2), device="mps", dtype=torch.float32)
        bad = torch.empty(threads, dtype=torch.int32, device="mps")
        self.lib.gl_tables(raw, self.lut, threads=512, group_size=64)
        self.lib.gl_cache(
            raw, self.lut, codes, coeff, bad, threads=threads, group_size=min(threads, 64)
        )
        if bad.any().item():
            raise ValueError("Invalid cached stream")
        return Projection(codes, coeff, width)

    def dot(self, p, x):
        if x.shape != (p.width,) or x.dtype != torch.float32:
            raise ValueError("Expected FP32 vector")
        groups = p.width // 256
        rows = p.codes.size(0) // groups
        out = torch.empty(rows, device="mps", dtype=torch.float32)
        self.lib.gl_cached_dot(
            p.codes,
            p.coeff,
            x.contiguous().to("mps"),
            out,
            groups,
            threads=rows * 32,
            group_size=min(rows, 4) * 32,
        )
        return out


def compare(gpu, frame, width, x):
    x = x.to("mps")
    expected = gpu.run(frame, width) @ x
    torch.mps.synchronize()
    start = perf_counter()
    p = gpu.load(frame, width)
    setup = perf_counter() - start

    def timed(func, count):
        y = func()
        torch.mps.synchronize()
        err = float(((y - expected).norm() / expected.norm().clamp_min(1.0e-12)).item())
        if not 0 <= err < 1.0e-4:
            raise ValueError(("dot", err))
        times = []
        for _ in range(5):
            t = perf_counter()
            for _ in range(count):
                func()
            torch.mps.synchronize()
            times.append((perf_counter() - t) / count)
        return {"seconds": median(times), "samples": times, "error": err}

    return {
        "cache_bytes": p.nbytes,
        "setup": setup,
        "direct": timed(lambda: gpu.run(frame, width, x), 1),
        "cache": timed(lambda: gpu.dot(p, x), 20),
    }


def phases(capacity):
    angle = torch.arange(capacity, dtype=torch.float32)[:, None] * (
        500000.0 ** (-torch.arange(0, 128, 2) / 128)
    )
    return torch.stack((angle.cos(), angle.sin()), -1).to("mps")


class Incremental:
    """Single-token grouped attention with persistent, already rotated keys."""

    def __init__(self, capacity, layers=52):
        if not 1 <= capacity <= 2048 or not 1 <= layers <= 52:
            raise ValueError("Invalid KV capacity")
        self.lib = torch.mps.compile_shader(SHADER.with_name("glimmer_step.metal").read_text())
        self.kv = [
            torch.empty((capacity, 4, 128), device="mps", dtype=torch.float32)
            for _ in range(layers)
        ]
        self.phase = phases(capacity)

    def step(self, x, i, pos, weight, linear):
        from scripts.glimmer_study import norm

        if not 0 <= pos < self.kv[i].size(0):
            raise ValueError("Bad cache index")
        angle = 0 if i % 4 == 3 else pos
        y = norm(x, weight("attn_norm"))
        q, k, v, gate = (linear("attn_" + role, y) for role in ("q", "k", "v", "gate"))
        a = torch.empty_like(q)
        self.lib.gl_kv(
            k,
            v,
            weight("attn_k_norm"),
            self.phase,
            self.kv[i],
            pos,
            angle,
            threads=64,
            group_size=32,
        )
        self.lib.gl_attention(
            q,
            gate,
            weight("attn_q_norm"),
            self.phase,
            self.kv[i],
            a,
            pos,
            angle,
            threads=1024,
            group_size=32,
        )
        x = x + norm(linear("attn_output", a), weight("post_attention_norm"), 1.0e-8)
        y = norm(x, weight("ffn_norm"))
        u = linear("ffn_gate", y)
        v = linear("ffn_up", y)
        h = torch.empty_like(v)
        self.lib.gl_swiglu(u, v, h, threads=h.numel() // 4, group_size=64)
        return x + norm(linear("ffn_down", h), weight("post_ffw_norm"), 1.0e-8)
