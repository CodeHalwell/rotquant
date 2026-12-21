"""Benchmark batched Metal dispatches and fused residuals on the same weight cache."""

import argparse
from pathlib import Path

import torch

from scripts import glimmer_fast as fast
from scripts import glimmer_metal_decode as dec
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_mixed as mix
from scripts import glimmer_speed as speed
from scripts import glimmer_study as gl


def buffers(session, prefix, names, sizes):
    result = []
    for name, rows in zip(names, sizes, strict=True):
        p = session.cache[prefix + name + ".weight", 0]
        valid = (
            p.rows == rows
            if hasattr(p, "rows")
            else (p.codes.shape == (rows * 26, 32) and p.coeff.shape == (rows * 26, 2))
        )
        if p.width != 6656 or not valid:
            raise ValueError("Grouped projection shape")
        result.extend([p.codes, p.coeff])
    return result


class Grouped:
    """Reuse intermediates while evaluating one sequence with a resident Session."""

    def __init__(self, session, state):
        self.session = session
        self.state = state
        if not session.cache or len(state.kv) != 52:
            raise ValueError("Need a resident Glimmer model")
        self.layers = []
        norms = session.norms
        for i in range(52):
            prefix = f"blk.{i}."
            att = buffers(
                session, prefix + "attn_", ("q", "k", "v", "gate"), (4096, 256, 256, 4096)
            )
            ff = buffers(session, prefix + "ffn_", ("gate", "up"), (19968, 19968))
            next_norm = f"blk.{i + 1}.attn_norm.weight" if i < 51 else "output_norm.weight"
            self.layers.append(
                (
                    att,
                    ff,
                    norms[prefix + "attn_k_norm.weight"],
                    norms[prefix + "attn_q_norm.weight"],
                    session.cache[prefix + "attn_output.weight", 0],
                    session.cache[prefix + "ffn_down.weight", 0],
                    norms[prefix + "post_attention_norm.weight"],
                    norms[prefix + "ffn_norm.weight"],
                    norms[prefix + "post_ffw_norm.weight"],
                    norms[next_norm],
                )
            )
        self.tmp = [
            torch.empty(n, device="mps", dtype=torch.float32)
            for n in (4096, 256, 256, 4096, 4096, 19968, 19968, 19968)
        ]

    def __call__(self, token, pos, *, logits=True):
        state = self.state
        if not 0 <= pos < state.kv[0].size(0) or not 0 <= token < 202048:
            raise ValueError("Bad position or token")
        lib = state.lib
        gpu = self.session.gpu
        rows = getattr(gpu, "group_rows", 1)
        q, k, v, gate, a, u, w, h = self.tmp
        x = gl.norm(self.session.embed(token))
        y = gl.norm(x, self.session.norms["blk.0.attn_norm.weight"])
        for i, (att, ff, kn, qn, ao, down, post, pre, postff, next_norm) in enumerate(self.layers):
            angle = 0 if i % 4 == 3 else pos
            gpu.lib.gl_qkvg(
                *att, y, q, k, v, gate, threads=8704 * 32 // rows, group_size=128 // rows
            )
            lib.gl_kv(k, v, kn, state.phase, state.kv[i], pos, angle, threads=64, group_size=32)
            lib.gl_attention(
                q, gate, qn, state.phase, state.kv[i], a, pos, angle, threads=1024, group_size=32
            )
            lib.gl_residual(gpu.dot(ao, a), post, x, pre, y, threads=256, group_size=256)
            gpu.lib.gl_pair(*ff, y, u, w, threads=39936 * 32 // rows, group_size=128 // rows)
            lib.gl_swiglu(u, w, h, threads=4992, group_size=64)
            lib.gl_residual(gpu.dot(down, h), postff, x, next_norm, y, threads=256, group_size=256)
        if not logits:
            return None
        return self.session.logits(
            torch.cat(
                [self.session.linear("output.weight", y, r) for r in range(0, 202048, pack.TILE)]
            )
        )


def benchmark(folder, path, steps, repeats):
    if not 1 <= repeats <= 8 or not 1 <= steps <= 256:
        raise ValueError("Need 1 to 8 repeats of 1 to 256 tokens")
    gl.glimmer_archive.entropy._destination(path)
    with torch.inference_mode():
        reader = mix.Reader(folder)
        ids = dec.Packed.tokenize(reader, "Hello")
        session = speed.Session(reader, fast.Fast(), True)
        # Warm both implementations. Include Metal completion and transfer in the timed steps.
        _, ref = session.run(ids, 2, incremental=True, record=True)
        session.run(ids, 2, ref, grouped=True)
        trials = []
        for i in range(repeats):
            order = ["incremental", "grouped"]
            if i % 2:
                order.reverse()
            trial = {"order": order}
            ref = None
            for name in order:
                trial[name], ref = session.run(
                    ids, steps, ref, incremental=True, grouped=name == "grouped", record=ref is None
                )
                print(name, trial[name]["tokens_per_second"], flush=True)
            trials.append(trial)
        gl.write(
            path,
            {
                "sha256": reader.receipt["sha256"],
                "cache_bytes": session.bytes(),
                "trials": trials,
                "driver_bytes_after": torch.mps.driver_allocated_memory(),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--steps", default=64, type=int)
    p.add_argument("--repeats", default=4, type=int)
    args = p.parse_args()
    benchmark(args.folder, args.report, args.steps, args.repeats)
