"""Replay the resident Qwen4 prefix without any original routed expert tensors."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from rotquant.moe_cuda import FusedMoE, route
from scripts.evaluate_qwen4_prefix import checked_fits
from scripts.optimise_qwen4_prefix import Source, sha, write
from scripts.qwen4_layer_pack import load_moe


def _check(x, router, rows, index, document):
    start = document * len(x)
    keys = f"layer{index:02}.gain."
    for suffix, value in zip(("ids", "scores"), route(x, router), strict=True):
        expected = rows[keys + suffix][start : start + len(x)]
        if not torch.equal(value.cpu(), expected):
            raise ValueError(f"Routing mismatch at layer {index} document {document} {suffix}")


class ResidentPrefix:
    """Resident attention and MoE blocks for the fixed windows in the compact row cache."""

    def __init__(self, source, model, lock_sha256):
        self.blocks = []
        for i, fit in enumerate(checked_fits(source, model, lock_sha256)):
            layer, _ = source.load(i, context_only=True)
            packed = load_moe(model / f"layer{i:02}" / "gain", fit["manifest_sha256"])
            self.blocks.append((layer, FusedMoE(packed)))

    def __call__(self, hidden, ids, check=None):
        for i, (layer, mlp) in enumerate(self.blocks):

            def step(x, idx=i, branch=mlp):
                if check:
                    check(x, branch.router, idx)
                return branch(x)

            hidden = layer(hidden, ids, step)
        return hidden


def _validate(prefix, source, docs, initial, records):
    # The observation layer ends at the router. Its MLP is neither materialised nor timed.
    observer, mlp = source.load(source.layers)
    router = mlp["gate.weight"].to("cuda", torch.float32)
    sizes = [len(ids) for ids in docs]
    if len(set(sizes)) != 1:
        raise ValueError("Expected fixed length windows")
    for j, (ids, x) in enumerate(zip(docs, initial, strict=True)):
        visited = []

        def check(value, r, i, doc=j, calls=visited):
            _check(value, r, records, i, doc)
            calls.append(i)

        y = prefix(x, ids, check)

        def stop(value, record=check):
            record(value, router, source.layers)
            return torch.zeros_like(value)

        observer(y, ids, stop)
        if visited != list(range(source.layers + 1)) or not torch.isfinite(y).all():
            raise RuntimeError("Incomplete resident prefix replay")


@torch.inference_mode()
def replay(cache, model, lock_sha256, routing, routing_sha256, output):
    if output.exists():
        raise FileExistsError(output)
    if sha(routing) != routing_sha256:
        raise ValueError("Routing receipt changed")
    source = Source(cache)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    prefix = ResidentPrefix(source, model, lock_sha256)
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated() - before
    docs, initial = source.inputs("test")
    _validate(prefix, source, docs, initial, load_file(routing))
    # One 128-token prompt. All reference checks are complete before the timing loop.
    args = (initial[0], docs[0])
    prefix(*args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        out = prefix(*args)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        del out
    report = {
        "lock_sha256": lock_sha256,
        "routing_sha256": routing_sha256,
        "layers": source.layers,
        "documents": len(docs),
        "tokens": sum(map(len, docs)),
        "matching_routers": source.layers + 1,
        "exact_ids_and_scores": True,
        "resident_torch_bytes": resident,
        "routed_bytes": sum(m.experts.nbytes for _, m in prefix.blocks),
        "peak_torch_bytes": torch.cuda.max_memory_allocated(),
        "context_rows": source.metadata["rows"],
        "prompt_tokens": len(docs[0]),
        "seconds": times,
        "median_seconds": statistics.median(times),
        "scope": "All resident decoder blocks, one prompt from embeddings through the last residual. Excludes input lookup, next router, final norm and output head.",
    }
    print(report, flush=True)
    print(write(output, report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "model", "routing", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--routing-sha256", required=True)
    replay(**vars(parser.parse_args()))
