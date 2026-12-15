"""Measure Qwen4 on one weight load with exact before/after checks.

Run the selected modes in the given order. Each mode pays for its own warmup
and each request has a new model cache. Only the bounded n-gram LRU persists.
Only use these graph wrappers with frozen inference weights on a single stream.
"""

from __future__ import annotations

import argparse
import gc
from contextlib import contextmanager
from pathlib import Path

import torch

from scripts import qwen4_speed as speed
from scripts import qwen4_speed_blocks as blocks
from scripts import qwen4_speed_check as check
from scripts import qwen4_speed_fused as fused
from scripts import qwen4_speed_indexed as indexed
from scripts import qwen4_speed_mapped as mapped
from scripts.optimise_qwen4_prefix import write

DEFAULT_MODES = ("eager", "mlp", "blocks", "indexed", "combined")
MODES = (*DEFAULT_MODES, "merged", "triton", "mapped", "mapped_combined")


def _prepare_merged(model):
    """Bind colocated projections before measuring either path.

    Both eager and merged forwards read the very same router and shared
    storage. Probes only select a candidate. Parity is checked on real calls.
    """
    layers = model.text.layers
    original = [layer.mlp for layer in layers]
    try:
        counts = fused.install_exact(model)
        return [layer.mlp for layer in layers], counts
    finally:
        for layer, adapter in zip(layers, original, strict=True):
            layer.mlp = adapter


@contextmanager
def _restore(model):
    # nn.Module.forward is normally a class method. Restore the original
    # binding without leaving graph wrappers or bound methods on the module.
    methods, adapters = [], []
    for layer in model.text.layers:
        adapters.append((layer, layer.mlp))
        for module in (layer, getattr(layer, "self_attn", None)):
            if module is not None:
                methods.append((module, vars(module).get("forward")))
    try:
        yield
    finally:
        for layer, mlp in adapters:
            layer.mlp = mlp
        for module, original in methods:
            if original is None:
                vars(module).pop("forward", None)
            else:
                module.forward = original


def _install(mode, model, resident, merged):
    if mode not in MODES:
        raise ValueError("Unrecognised speed mode")
    if mode == "eager":
        return None, None, None
    if mode == "mlp":
        return speed._graphs(model, resident), None, None
    fusion = None
    if mode == "merged":
        adapters, fusion = merged
        for layer, mlp in zip(model.text.layers, adapters, strict=True):
            layer.mlp = mlp
    elif mode == "triton":
        fusion = fused.install(model)
    elif mode in ("combined", "mapped_combined"):
        fusion = fused.install_safe(model)
    projections = indexed.install(model) if mode != "blocks" else None
    graphs = blocks.install(model, resident, partial=True)
    return graphs, projections, fusion


@contextmanager
def accelerated(model, resident_count, mode="indexed", *, cache_bytes=0, recent=0):
    """Temporarily accelerate batch-one decode on a frozen, loaded RotQuant model.

    Use the same CUDA stream for the entire scope. Graphs operate on the resident
    prefix and stop before the offloaded experts. Discard active caches when
    changing numerical modes. The merged path keeps a backup of the original
    shared weights until exit, so allow about 600 MB of additional headroom.
    Mapped modes pin all offloaded banks until the last replay completes.
    cache_bytes is an optional per-offloaded-layer device budget for weights
    selected by prefill routing. Use only on a single NVIDIA GPU.
    """
    saved = []
    with (
        mapped.active(model, resident_count, mode, cache_bytes=cache_bytes, recent=recent) as stage,
        _restore(model),
    ):
        try:
            if mode == "merged":
                for layer in model.text.layers:
                    b = layer.mlp.branch
                    saved.append((b, b.router, b.fixed))
            merged = _prepare_merged(model) if saved else None
            graphs, projections, fusion = _install(mode, model, resident_count, merged)
            yield {"graphs": graphs, "projections": projections, "fusion": fusion, "staging": stage}
        finally:
            for branch, router, fixed in saved:
                branch.router = router
                branch.fixed = fixed


def _projection_counts(projections, timing):
    if projections is None:
        return None
    installed = projections["installed"]
    calls = timing["updates"] * (timing["warmup_requests"] + len(timing["rounds"]))
    if (
        not installed
        or projections["captures"] != installed
        or projections["replays"] != installed * calls
        or projections["fallbacks"]
    ):
        raise RuntimeError(f"Unexpected indexed attention dispatch {projections}")
    return dict(projections)


def _trial(model, prompt, mode, placement, merged, reference, *, trace=False):
    resident = placement["resident_expert_banks"]
    with mapped.active(model, resident, mode) as stage, _restore(model):
        graphs, projections, fusion = _install(mode, model, resident, merged)
        if stage and graphs["partial"]:
            raise RuntimeError("Missed a mapped expert during graph installation")
        result = speed._measure(model, prompt, None, graphs)
        result["projections"] = _projection_counts(projections, result["timing"])
        result["fusion"] = fusion
        result["staging"] = stage
        result["mode"] = mode
        result["allocated_bytes_after_timing"] = torch.cuda.memory_allocated()
        # The measured counters must never include these two additional requests.
        result["check"] = check.compare(model, prompt, reference)
        if trace:
            from scripts.qwen4_speed_profile import _trace

            expected = result["timing"]["rounds"][0]["generated_ids"][:4]
            result["profiler"] = _trace(model, prompt, 4, expected)
        return result


def _verdict(result, reference_ids):
    tokens = result["timing"]["rounds"][0]["generated_ids"]
    same = tokens == reference_ids
    result["matches_eager_generation"] = same
    result["accepted"] = same and result["check"]["passed"]
    if result["mode"] == "eager" and not result["accepted"]:
        raise RuntimeError("Eager model failed its own repeatability check")


@torch.inference_mode()
def run(args):
    if args.modes[0] != "eager":
        raise ValueError("The first run must be eager")
    args.output.mkdir(parents=True, exist_ok=False)
    prompt = speed._prompt(args.records).cuda()
    model, lookup, placement = speed._load(args)
    merged = _prepare_merged(model) if "merged" in args.modes else None
    metadata = {
        **speed._identity(args),
        "placement": placement,
        "modes": args.modes,
        "check_updates": args.check_updates,
        "shape": [128, 32],
        "device_name": torch.cuda.get_device_name(),
    }
    write(args.output / "environment.json", metadata)
    reference = check.capture(model, prompt, updates=args.check_updates)
    reference_ids = None
    manifest = {}
    for i, mode in enumerate(args.modes):
        name = f"{i:02d}-{mode}.json"
        print("starting", name, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        result = _trial(model, prompt, mode, placement, merged, reference, trace=mode in args.trace)
        if i == 0:
            reference_ids = result["timing"]["rounds"][0]["generated_ids"]
        _verdict(result, reference_ids)
        manifest[name] = write(args.output / name, result)
        print(name, "passed", result["accepted"], "digest", manifest[name], flush=True)
        del result
    if args.quality:
        from scripts.qwen4_speed_quality import score

        quality = {
            "quality": score(model, args.records.parent),
            "manifest_sha256": metadata["manifest_sha256"],
        }
        manifest["quality.json"] = write(args.output / "quality.json", quality)
        print("quality", manifest["quality.json"], flush=True)
    write(args.output / "completed.json", {"files": manifest, "table": lookup.counters})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resident", type=int)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(DEFAULT_MODES))
    parser.add_argument("--check-updates", type=int, choices=range(1, 33), default=4)
    parser.add_argument("--trace", nargs="+", choices=MODES, default=[])
    parser.add_argument("--quality", action="store_true")
    parser.set_defaults(cache=None, prepared=False, head=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
