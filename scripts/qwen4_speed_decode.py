"""Compare fused FP16 decode with the previous mapped Qwen4 implementation.

Each request starts with a fresh KV cache. The expert cache stores immutable
weights selected solely from that request's prefill, with fixed GPU capacity.
For a smaller export that fits all expert banks, pass --resident 40
--host-embedding --modes baseline both. No staging runs in this configuration.
"""

from __future__ import annotations

import argparse
import gc
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from scripts import qwen4_speed as speed
from scripts import qwen4_speed_check as check
from scripts import qwen4_speed_conv as conv
from scripts import qwen4_speed_delta as delta
from scripts import qwen4_speed_embedding as embedding
from scripts import qwen4_speed_holdout as holdout
from scripts import qwen4_speed_joint as joint
from scripts import qwen4_speed_sweep as sweep
from scripts.optimise_qwen4_prefix import write
from scripts.qwen4_speed_profile import _trace

# name -> convolution, recurrence, column tile, keep frequently used experts.
MODES = {
    "baseline": (False, None, 8, False),
    "conv": (True, None, 8, False),
    "delta": (False, "full", 8, False),
    "both": (True, "full", 8, False),
    "joint": (True, "joint", 16, False),
    "joint8": (True, "joint", 8, False),
    "hot": (False, None, 8, True),
    "hot_full": (True, "full", 8, True),
    "hot_joint": (True, "joint", 16, True),
    "hot_joint8": (True, "joint", 8, True),
    "hot_tile4": (True, "full", 4, True),
    "hot_state": (True, "state", 8, True),
    "hot_torch": (True, "torch", 8, True),
}
_RECENT = {"recent8": 8, "recent16": 16, "recent32": 32, "recent_joint": 16}
MODES.update(
    {mode: MODES["hot_joint" if mode == "recent_joint" else "hot_full"] for mode in _RECENT}
)
for _name in ("direct", "hyper"):
    MODES[_name] = MODES["joint"]
    for _slots in (8, 16):
        _RECENT[f"{_name}{_slots}"] = _slots
        MODES[f"{_name}{_slots}"] = MODES["hot_joint"]


@contextmanager
def _kernels(model, resident, mode, cache_mib):
    convolution, variant, tile, hot = MODES[mode]
    if resident == 40 and hot:
        raise ValueError("The prompt cache needs offloaded expert banks")
    if not isinstance(cache_mib, int) or hot and cache_mib <= 0:
        raise ValueError("Expected positive cache size in MiB per offloaded layer")
    capacity = cache_mib * 2**20 if hot else 0
    with ExitStack() as stack:
        context = stack.enter_context
        if variant == "joint":
            c = d = context(joint.accelerated(tile, direct=mode.startswith(("direct", "hyper"))))
        else:
            c = context(conv.accelerated()) if convolution else None
            d = context(delta.accelerated(variant, inplace=True, tile=tile)) if variant else None
        path = "combined" if resident == 40 else "mapped_combined"
        result = context(
            sweep.accelerated(
                model, resident, path, cache_bytes=capacity, recent=_RECENT.get(mode, 0)
            )
        )
        hyper = sweep.blocks.capture_prefixes(model) if mode.startswith("hyper") else None
        yield {**result, "conv": c, "delta": d, "hyper": hyper}


@contextmanager
def accelerated(model, resident_count, mode="hot_full", *, cache_mib=72, host_embedding=False):
    """Scope all changes to one frozen FP16 Qwen4 model on one CUDA stream.

    cache_mib is the per-host-bank VRAM budget. Start with an unpadded
    multi-token prefill. Do not share a graph between concurrent streams.
    """
    with ExitStack() as stack:
        host = None
        if host_embedding or MODES[mode][-1]:
            host = stack.enter_context(embedding.hosted(model))
        counters = stack.enter_context(_kernels(model, resident_count, mode, cache_mib))
        yield {**counters, "embedding": host}


def _traffic(model, resident, updates):
    tail = list(model.text.layers)[resident:]
    totals = [layer.mlp.branch.experts.target.stage.traffic() for layer in tail]
    misses, hits, read, saved = map(sum, zip(*totals, strict=True))
    if misses + hits != updates * len(tail) * 8 or read + saved <= 0:
        raise RuntimeError(f"Invalid final request traffic counters {totals}")
    return {
        "updates": updates,
        "hits": hits,
        "misses": misses,
        "host_bytes_read": read,
        "host_bytes_avoided": saved,
        "hit_fraction": hits / (hits + misses),
    }


def _dispatch_ok(counters):
    # Each linear block runs once on a side stream, then once while recording.
    # Subsequent calls replay the CUDA graph without calling Python.
    expected = 2 * counters["graphs"]["linear"]
    d = counters["delta"]
    return (d is None or d["inplace"] == expected) and all(
        stats is None or stats["fused"] == expected and not stats["fallback"]
        for stats in (counters["conv"], counters["delta"])
    )


def _trial(model, prompt, resident, reference, mode, args):
    with _kernels(model, resident, mode, args.cache_mib) as counters:
        result = speed._measure(model, prompt, None, counters["graphs"])
        timing = result["timing"]
        result["mode"] = mode
        result["dispatch_ok"] = _dispatch_ok(counters)
        for key in ("conv", "delta", "staging", "fusion"):
            stats = counters[key]
            result[key] = dict(stats) if stats is not None else None
        result["projections"] = sweep._projection_counts(counters["projections"], timing)
        result["hyper"] = sweep._projection_counts(counters["hyper"], timing)
        if MODES[mode][-1]:
            result["traffic_last_request"] = _traffic(model, resident, timing["updates"])
        result["check"] = check.compare(model, prompt, reference)
        if mode in args.trace:
            expected = timing["rounds"][0]["generated_ids"][:4]
            result["profiler"] = _trace(model, prompt, 4, expected)
        return result


def _compare_embeddings(reference, hosted):
    pairs = zip(reference[1], hosted[1], strict=True)
    equal = [check._compare_case(a, b) for a, b in pairs]
    if not equal or not all(row["bitwise_equal"] and row["identical_tokens"] for row in equal):
        raise RuntimeError("Embedding placement changed eager outputs")
    return equal


def _validate_modes(modes):
    if not modes or modes[0] != "baseline":
        raise ValueError("Run the previous mapped implementation first")
    hosted = [MODES[mode][-1] for mode in modes]
    if hosted != sorted(hosted):
        raise ValueError("Run all device embedding modes before host embedding modes")


def _load(args):
    if args.manifest_sha256 is None and args.artifact_bytes is None:
        return speed._load(args)
    digest, size = holdout._pins(holdout.second, args.manifest_sha256, args.artifact_bytes)
    holdout._verify_size(args.model, size)
    model, lookup, placement = holdout._custom_load(args, digest)
    if not placement["route_residual"]:
        raise ValueError("Mapped decode requires the rank-nine correction")
    return model, lookup, placement


@torch.inference_mode()
def run(args):
    _validate_modes(args.modes)
    args.output.mkdir(parents=True, exist_ok=False)
    prompt = speed._prompt(args.records).cuda()
    model, lookup, placement = _load(args)
    resident = placement["resident_expert_banks"]
    if not placement["offloaded_expert_banks"] and any(MODES[m][-1] for m in args.modes):
        raise ValueError("The prompt cache needs offloaded expert banks")
    write(
        args.output / "environment.json",
        {
            **speed._identity(args),
            "manifest_sha256": args.manifest_sha256 or speed.CHECKPOINT,
            "artifact_bytes": args.artifact_bytes or holdout._BYTES,
            "placement": placement,
            "host_embedding_from_start": args.host_embedding,
            "modes": args.modes,
            "check_updates": args.check_updates,
            "cache_mib_per_host_bank": args.cache_mib,
            "trace": args.trace,
            "shape": [128, 32],
        },
    )
    files = {}
    with ExitStack() as stack:
        host = stack.enter_context(embedding.hosted(model)) if args.host_embedding else None
        print("capturing eager reference", flush=True)
        reference = check.capture(model, prompt, updates=args.check_updates)
        original = reference
        for i, mode in enumerate(args.modes):
            name = f"{i:02d}-{mode}.json"
            print("starting", name, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            if MODES[mode][-1] and host is None:
                host = stack.enter_context(embedding.hosted(model))
                print("embedding", host, flush=True)
                reference = check.capture(model, prompt, updates=args.check_updates)
                checks = _compare_embeddings(original, reference)
                files["embedding.json"] = write(
                    args.output / "embedding.json", {"details": dict(host), "cases": checks}
                )
            result = _trial(model, prompt, resident, reference, mode, args)
            result["host_embedding"] = host is not None
            if i == 0:
                baseline = result["timing"]["rounds"][0]["generated_ids"]
                if baseline[: args.check_updates] != original[1][0].tokens:
                    raise RuntimeError("Baseline generation differs from eager reference")
            sweep._verdict(result, baseline)
            result["accepted"] &= result["dispatch_ok"]
            files[name] = write(args.output / name, result)
            print(
                name,
                "passed",
                result["accepted"],
                result["conv"],
                result["delta"],
                result.get("traffic_last_request"),
                flush=True,
            )
            del result
    write(
        args.output / "completed.json",
        {"files": files, "table": lookup.counters, "embedding": host},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "records", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--modes", nargs="+", choices=MODES, default=["baseline", "both", "hot", "hot_full"]
    )
    parser.add_argument("--trace", nargs="+", choices=MODES, default=[])
    parser.add_argument("--check-updates", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--cache-mib", type=int, default=72)
    parser.add_argument("--resident", type=int)
    parser.add_argument("--host-embedding", action="store_true", help="Map input rows in all modes")
    parser.add_argument("--manifest-sha256", help="Pin an alternate 15 GB checkpoint")
    parser.add_argument("--artifact-bytes", type=int, help="Exact size from the 15 GB lock")
    parser.set_defaults(dtype="fp16", cache=None, head=None, prepared=False)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
