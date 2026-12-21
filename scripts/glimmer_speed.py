"""Time direct and cached Metal generation on the identical RQGLMX2 model."""

import argparse
import shutil
import time
from pathlib import Path

import torch

from scripts import glimmer_fast as fast
from scripts import glimmer_metal_decode as dec
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_mixed as mix
from scripts import glimmer_study as gl


def cache(reader, gpu, name, row):
    width = reader.index["tensors"][name]["shape"][0]
    if hasattr(gpu, "projection"):
        return gpu.projection(list(reader.read(name, row)), width, reader.perm.get(name))
    parts = [gpu.load(b, width) for b in reader.read(name, row)]
    if len(parts) == 1:
        return parts[0]
    order = reader.perm[name].to("mps")

    def arrange(blocks):
        combined = torch.cat(blocks)
        return combined.view(len(order), -1).index_select(0, order).reshape(-1, combined.shape[-1])

    return fast.Projection(
        arrange([p.codes for p in parts]), arrange([p.coeff for p in parts]), width
    )


class Session:
    def __init__(self, reader, gpu, warm=False, *, monitor=None):
        self.monitor = monitor
        self.reader = reader
        self.gpu = gpu
        self.token_map = getattr(reader, "token_map", None)
        self.logit_map = None if self.token_map is None else self.token_map.to("mps", torch.int32)
        self.cache = {}
        self.norms = {k: v.to("mps") for k, v in reader.norms.items()}
        self.lookup = None
        if warm:
            if getattr(gpu, "paged_vocab", False):
                from copy import copy

                from scripts.glimmer_lookup import Lookup

                self.lookup = Lookup(reader)
                reader = copy(reader)
                reader.packets = {
                    key: parts
                    for key, parts in reader.packets.items()
                    if key[0] != "token_embd.weight"
                }
            if hasattr(gpu, "load_cache"):
                entries = gpu.load_cache(reader, monitor)
            else:
                entries = (
                    ((name, row), cache(reader, gpu, name, row)) for name, row in reader.packets
                )
            if hasattr(gpu, "reserve") and not hasattr(gpu, "load_cache"):
                gpu.reserve(reader)
            for i, (key, projection) in enumerate(entries):
                self.cache[key] = projection
                if i % 32 == 0:
                    torch.mps.empty_cache()
                    if monitor is not None:
                        monitor()
                    elif shutil.disk_usage(reader.path).free < 6 << 30:
                        raise OSError("Disk pressure")
                    print("resident", i, self.bytes(), flush=True)
            if self.cache.keys() != reader.packets.keys():
                raise ValueError("Incomplete cache")
            torch.mps.synchronize()
            torch.mps.empty_cache()

    def bytes(self):
        mapping = self.logit_map.nbytes if self.logit_map is not None else 0
        return (
            mapping
            + sum(p.nbytes for p in self.cache.values())
            + sum(p.nbytes for p in self.norms.values())
        )

    def linear(self, name, x, row=0):
        if not self.cache:
            return self.reader.apply(self.gpu, name, row, x)
        return self.gpu.dot(self.cache[name, row], x)

    def logits(self, raw):
        if self.logit_map is not None:
            raw = raw.index_select(-1, self.logit_map)
        return gl.Glimmer.logits(raw)

    def embed(self, token):
        if self.token_map is not None:
            if not 0 <= token < len(self.token_map):
                raise ValueError("Unknown token")
            token = int(self.token_map[token])
        if self.lookup is not None:
            return self.lookup(token)
        row = token // pack.TILE * pack.TILE
        name = "token_embd.weight"
        if not self.cache:
            return self.reader.apply(self.gpu, name, row)[token - row].clone()
        p = self.cache[name, row]
        if hasattr(self.gpu, "embedding"):
            return self.gpu.embedding(p, token - row)
        out = torch.empty(p.width, device="mps", dtype=torch.float32)
        self.gpu.lib.gl_embedding(
            p.codes, p.coeff, out, (token - row) * p.width, threads=p.width, group_size=64
        )
        return out

    def next(self, token, states, pos, fused):
        if self.monitor is not None:
            self.monitor()
        x = gl.norm(self.embed(token))
        for i, kv in enumerate(states):
            prefix = f"blk.{i}."

            def weight(role, prefix=prefix):
                return self.norms[prefix + role + ".weight"]

            def linear(role, v, prefix=prefix):
                return self.linear(prefix + role + ".weight", v)

            x = (
                dec.step(x, i, kv, weight, linear)
                if fused is None
                else fused.step(x, i, pos, weight, linear)
            )
        x = gl.norm(x, self.norms["output_norm.weight"])
        return self.logits(
            torch.cat([self.linear("output.weight", x, r) for r in range(0, 202048, pack.TILE)])
        )

    def run(
        self, ids, steps, refs=None, *, incremental=False, grouped=False, record=False, stepper=None
    ):
        if not ids or steps < 1 or len(ids) + steps > 2048 or any(not 0 <= t < 202048 for t in ids):
            raise ValueError("Invalid token request")
        kv = [[] for _ in range(52)]
        fused = (
            fast.Incremental(len(ids) + steps)
            if (incremental or grouped) and stepper is None
            else None
        )
        if stepper is not None:
            next_token = stepper
        elif grouped:
            from scripts.glimmer_grouped import Grouped

            next_token = Grouped(self, fused)
        else:

            def next_token(token, pos):
                return self.next(token, kv, pos, fused)

        torch.mps.synchronize()
        decoded = []
        logits = []
        times = []
        diff = []
        for i in range(len(ids) + steps):
            start = time.perf_counter()
            y = next_token(ids[i] if i < len(ids) else decoded[-1], i).cpu()
            if hasattr(self.gpu, "check"):
                self.gpu.check()
            token = int(y.argmax())
            elapsed = time.perf_counter() - start
            if not torch.isfinite(y).all():
                raise ValueError("Invalid logits")
            if refs is not None and i < len(refs):
                diff.append(float((y - refs[i]).norm() / refs[i].norm()))
                if token != int(refs[i].argmax()) or not diff[-1] < 0.001:
                    raise ValueError(("Changed output", i, token, int(refs[i].argmax()), diff[-1]))
            times.append(elapsed)
            if i >= len(ids) - 1:
                decoded.append(token)
            if record or (fused is None and stepper is None):
                logits.append(y)
            print(
                "native"
                if stepper is not None
                else "grouped"
                if grouped
                else "incremental"
                if incremental
                else "cached"
                if self.cache
                else "direct",
                i,
                token,
                round(elapsed, 4),
                flush=True,
            )
        return {
            "ids": decoded,
            "prompt": ids,
            "prompt_seconds": times[: len(ids)],
            "decode_seconds": times[len(ids) :],
            "tokens_per_second": steps / sum(times[len(ids) :]),
            "relative_l2": diff,
        }, logits


def benchmark(folder, report, direct, hot):
    if direct < 1 or hot < direct:
        raise ValueError("Need a matched decode prefix")
    gl.glimmer_archive.entropy._destination(report)
    with torch.inference_mode():
        reader = mix.Reader(folder)
        gpu = fast.Fast()
        prompt = dec.Packed.tokenize(reader, "Hello")
        cold = Session(reader, gpu)
        ref, ys = cold.run(prompt, direct)
        del cold
        torch.mps.empty_cache()
        gl.write(report.with_suffix(".direct.json"), ref)
        start = time.perf_counter()
        resident = Session(reader, gpu, True)
        setup = time.perf_counter() - start
        trial, outputs = resident.run(prompt, hot, ys)
        gl.write(report.with_suffix(".cached.json"), trial)
        fused, _ = resident.run(prompt, hot, outputs, incremental=True)
        result = {
            "sha256": reader.receipt["sha256"],
            "direct": ref,
            "cached": trial,
            "incremental": fused,
            "cache_bytes": resident.bytes(),
            "cache_setup_seconds": setup,
            "driver_bytes_after": torch.mps.driver_allocated_memory(),
        }
        gl.write(report, result)
        print(ref["tokens_per_second"], trial["tokens_per_second"], setup, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--direct", type=int, default=3)
    p.add_argument("--cached", type=int, default=32)
    args = p.parse_args()
    benchmark(args.folder, args.report, args.direct, args.cached)
