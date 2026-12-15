"""Compare portable and direct packed KV on frozen 4B teacher projections."""

from __future__ import annotations

import argparse
import statistics
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch

from rotquant.kv_cuda import fused_kv
from scripts.benchmark_packed_inference import CACHE, _write, prompt_ids
from scripts.native_hashing import digest
from scripts.probe_kv_adaptive import PAGE_SIZE, PROBES, _relative_error, _run
from scripts.probe_qwen35_kv_cuda import CONTEXTS, DECODE, _prefix, _project
from scripts.replay_qwen35_fp16 import CASE_HASH, CONFIG_HASH, SOURCE_HASH

LAYER_CACHE = replace(CACHE, seed=CACHE.seed + 2 * 3)


def _compare(data, project, repeats, backend):
    raw = tuple(x.cuda() for x in data)
    samples = {name: [] for name in ("dense", "portable", "fused")}
    if backend == "cuda":
        samples["replay"] = []
    outputs = {}
    for step in range(repeats + 1):
        for name in list(samples) if step % 2 == 0 else reversed(samples):
            native = name in ("fused", "replay")
            context = (
                fused_kv(strict=True, backend=backend, replay=name == "replay")
                if native
                else nullcontext()
            )
            with context as stats:
                output, details = _run(raw, None if name == "dense" else LAYER_CACHE, PAGE_SIZE)
            if native and (stats[backend] != DECODE or stats["fallback"]):
                raise RuntimeError("cache kernel was bypassed")
            if not step:
                outputs[name] = output
                continue
            if not torch.equal(output, outputs[name]):
                raise ValueError(f"nondeterministic {name} decode")
            samples[name].append(details)
    reference = outputs["portable"]
    result = {}
    for name, rows in samples.items():
        if name != "dense" and (
            rows[0]["precision"] != samples["portable"][0]["precision"]
            or rows[0]["storage_bytes"]["codes"] != samples["portable"][0]["storage_bytes"]["codes"]
        ):
            raise ValueError("different packed cache budgets")
        y = outputs[name]
        result[name] = {
            "projected_relative_mse": _relative_error(project(y), project(outputs["dense"])),
            "queries_per_second": DECODE / statistics.median(v["decode_seconds"] for v in rows),
            "write_seconds": statistics.median(v["cache_write_seconds"] for v in rows),
            "samples": rows,
        }
    diff = (outputs["fused"].float() - reference.float()).abs()
    exact = torch.equal(outputs["replay"], reference) if "replay" in outputs else None
    return {
        "results": result,
        "max_error_vs_portable": float(diff.max()),
        "mean_error_vs_portable": float(diff.mean()),
        "replay_exact": exact,
        "passed": torch.allclose(outputs["fused"], reference, rtol=0.002, atol=0.002)
        and exact is not False,
        "speedup": result["fused"]["queries_per_second"] / result["portable"]["queries_per_second"],
    }


@torch.inference_mode()
def run(args):
    if args.repeats < 1:
        raise ValueError("positive repeat count required")
    weights = args.source / "model.safetensors"
    if digest(weights) != SOURCE_HASH or digest(args.source / "config.json") != CONFIG_HASH:
        raise ValueError("unexpected FP16 teacher")
    from scripts.qwen35_inference_model import _config

    cfg = _config(args.source / "config.json")
    cfg._attn_implementation = "sdpa"
    args.output.mkdir(parents=True, exist_ok=False)
    ids = prompt_ids(args.diagnostics, max(CONTEXTS) + DECODE)
    layer, rotary, hidden = _prefix(weights, cfg, ids)
    trials = []
    for length in CONTEXTS:
        q, k, v, gate = _project(layer, rotary, hidden[:, : length + DECODE], PROBES + DECODE)

        def project(y, gate=gate):
            return layer.self_attn.o_proj(y * gate[:, PROBES:])

        r = _compare(
            (q[:, :, PROBES:], k, v, q[:, :, :PROBES]), project, args.repeats, args.backend
        )
        r["prompt"] = length
        trials.append(r)
        _write(args.output / f"{length}.json", r)
        print(
            "KV",
            length,
            "speedup",
            r["speedup"],
            "max error",
            r["max_error_vs_portable"],
            "passed",
            r["passed"],
            flush=True,
        )
    _write(
        args.output / "summary.json",
        {
            "scope": "Qwen3.5-4B FP16 layer 3. Cyclic seed-0 prompt IDs. Four forced decode queries with precomputed Q/K/V. One warm-up, then alternating runs. Timed appends and attention only.",
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "teacher": SOURCE_HASH,
            "inputs": CASE_HASH,
            "rotation_seed": LAYER_CACHE.seed,
            "backend": args.backend,
            "decode": DECODE,
            "repeats": args.repeats,
            "runs": trials,
        },
    )
    if not all(t["passed"] for t in trials):
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "diagnostics", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "triton"), default="cuda")
    parser.add_argument("--repeats", type=int, default=2)
    run(parser.parse_args())
