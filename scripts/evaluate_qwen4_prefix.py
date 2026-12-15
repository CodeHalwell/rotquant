"""Compare independently routed Qwen4 prefixes against the same frozen source."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from rotquant.moe_cuda import FusedMoE
from scripts.audit_qwen4_moe import MODEL, REVISION
from scripts.bench_qwen4_experts import benchmark
from scripts.optimise_qwen4_prefix import (
    POLICIES,
    Original,
    Source,
    advance,
    protected,
    sha,
    shared,
    write,
)
from scripts.qwen4_layer_pack import SHARED, load_moe


def metrics(y, ref):
    if y.shape != ref.shape or y.ndim != 2 or not len(y):
        raise ValueError("Incompatible token rows")
    delta = (y.double() - ref.double()).square().sum()
    power = ref.double().square().sum()
    if not torch.isfinite(delta + power) or power <= 0:
        raise ValueError("Invalid output energy")
    return {
        "relative_rmse": (delta / power).sqrt().item(),
        "mean_cosine": F.cosine_similarity(y, ref, dim=-1).mean().item(),
    }


def routing(reference, trial, count=256):
    """Compare selected sets and probability mass, allowing within-set permutations."""
    ref, weights = reference
    ids, scores = trial
    if (
        not len(ref)
        or ref.ndim != 2
        or ref.shape != ids.shape
        or ref.shape != weights.shape
        or ref.shape != scores.shape
        or not ref.shape[-1]
    ):
        raise ValueError("Invalid routing shape")
    maps = []
    for rows, p in (reference, trial):
        if (
            rows.dtype != torch.long
            or rows.min() < 0
            or rows.max() >= count
            or (rows.sort(-1).values.diff(dim=-1) == 0).any()
            or (p < 0).any()
            or not torch.allclose(p.sum(-1), torch.ones_like(p[:, 0]))
        ):
            raise ValueError("Invalid expert choices or weights")
        maps.append(p.new_zeros((len(p), count)).scatter_(1, rows, p))
    kept = (ref[:, :, None] == ids[:, None, :]).any(-1)
    return {
        "tokens": len(ref),
        "decisions": ref.numel(),
        "retained": int(kept.sum()),
        "top1_agreement": (ref[:, 0] == ids[:, 0]).double().mean().item(),
        "unchanged_set": kept.all(-1).double().mean().item(),
        "top8_overlap": kept.double().mean().item(),
        "retained_source_mass": (weights.double() * kept).sum(1).mean().item(),
        "mean_total_variation": (maps[0].double() - maps[1].double()).abs().sum(1).mean().item()
        / 2,
        "source_active": ref.unique().numel(),
        "active": ids.unique().numel(),
    }


def checked_fits(source, root, digest):
    path = root / "lock.json"
    if sha(path) != digest:
        raise ValueError("Selection lock changed")
    lock = json.loads(path.read_bytes())
    if (
        lock["revision"] != REVISION
        or lock["model"] != MODEL
        or lock["sources_sha256"] != source.digest
        or lock["layers"] != source.layers
        or len(lock["fit_sha256"]) != source.layers
        or tuple(lock["policies"]) != POLICIES
        or lock["calibration_rows"]
        != [r["row"] for r in source.records if r["split"] == "calibration"]
    ):
        raise ValueError("Mismatched selection lock")
    fits = []
    for index, pin in enumerate(lock["fit_sha256"]):
        path = root / f"layer{index:02}" / "fit.json"
        if sha(path) != pin:
            raise ValueError("Layer fit changed")
        fit = json.loads(path.read_bytes())
        if (
            fit["layer_idx"] != index
            or fit["tensor_bytes"] != fit["traffic"]["tensor_bytes"]
            or len(fit["traffic"]["upgraded_to_w4"]) != fit["w4"]
            or fit["calibration_tokens"] != 1024
        ):
            raise ValueError("Invalid calibration comparison")
        fits.append(fit)
    return fits


def branch(path, fit, mlp):
    packed = load_moe(path, fit["manifest_sha256"])
    if not torch.equal(packed.router, mlp["gate.weight"]) or not torch.equal(
        packed.shared, torch.cat([mlp[k].flatten() for k in SHARED])
    ):
        raise ValueError("Protected weights changed")
    return packed, FusedMoE(packed)


def evaluate_arm(folder, fit, key, ctx, docs, prev, baseline, bench):
    layer, mlp, router, fixed = ctx
    ref_hidden, ref = baseline
    args = (layer, docs, prev, router)
    if fit is None:
        _, values = advance(*args)
        return (
            None,
            values[1:3],
            {"routing": routing(ref[1:3], values[1:3]), "pre_router": metrics(values[0], ref[0])},
        )
    plan = fit if key == "gain" else fit[key]
    packed, runtime = branch(folder / key, plan, mlp)
    fused = runtime.experts
    hidden, values = advance(layer, docs, prev, runtime.router, runtime.fixed, fused)
    if not torch.equal(runtime(values[0][:128]), values[3][:128]):
        raise RuntimeError("Standalone packed MoE changed the first document")
    # Isolate quantisation at this site from drift propagated through earlier layers.
    local = fused(*ref[:3]) + shared(ref[0], fixed)
    ids = values[1]
    report = {
        "routing": routing(ref[1:3], values[1:3]),
        "pre_router": metrics(values[0], ref[0]),
        "local_moe": metrics(local, ref[3]),
        "propagated_moe": metrics(values[3], ref[3]),
        "hidden": metrics(torch.cat(hidden), torch.cat(ref_hidden)),
        "expert_gpu_bytes": fused.nbytes,
        "branch_gpu_bytes": runtime.nbytes,
        "artifact_bytes": plan["artifact_bytes"],
        "w4_slot_fraction": torch.isin(ids, ids.new_tensor(plan["upgraded_to_w4"]))
        .float()
        .mean()
        .item(),
    }
    if bench and key == "gain":
        report["benchmark"] = benchmark(fused, packed, *(v[:128] for v in values[:3]))
    return hidden, values[1:3], report


def evaluate_layer(source, index, fit, folder, docs, hidden, bench, records):
    layer, mlp = source.load(index)
    if fit is None:
        router, fixed = mlp["gate.weight"].to("cuda", torch.float32), None
    else:
        router, fixed = protected(mlp)
    baseline = advance(layer, docs, hidden["source"], router, fixed, Original(mlp) if fit else None)
    routes = {"source": baseline[1][1:3]}
    after = {"source": baseline[0]}
    result = {
        "index": index,
        "type": source.config["layer_types"][index],
        "probe_only": fit is None,
    }
    for key in POLICIES:
        after[key], routes[key], result[key] = evaluate_arm(
            folder, fit, key, (layer, mlp, router, fixed), docs, hidden[key], baseline, bench
        )
        if index == 0 and not all(
            torch.equal(a, b) for a, b in zip(routes["source"], routes[key], strict=True)
        ):
            raise ValueError("First-layer routing should be identical")
    for key, (ids, scores) in routes.items():
        records[f"layer{index:02}.{key}.ids"] = ids.cpu()
        records[f"layer{index:02}.{key}.scores"] = scores.cpu()
    return after, result


@torch.inference_mode()
def evaluate(cache, model, lock_sha256, output, *, bench=True):
    source = Source(cache)
    fits = checked_fits(source, model, lock_sha256)
    output.mkdir(parents=True)
    docs, start = source.inputs("test")
    hidden = dict.fromkeys(("source", *POLICIES), start)
    reports, records = [], {}
    for i, fit in enumerate([*fits, None]):
        begin = time.monotonic()
        print("evaluating", i, flush=True)
        hidden, report = evaluate_layer(
            source, i, fit, model / f"layer{i:02}", docs, hidden, bench, records
        )
        report["seconds"] = time.monotonic() - begin
        reports.append(report)
        write(output / f"layer{i:02}.json", report)
        print(
            i,
            "top8",
            *(round(report[k]["routing"]["top8_overlap"], 5) for k in POLICIES),
            "elapsed",
            round(report["seconds"], 1),
            flush=True,
        )
    path = output / "routing.safetensors"
    save_file(records, path)
    summary = {
        "lock_sha256": lock_sha256,
        "routing_sha256": sha(path),
        "model": MODEL,
        "revision": REVISION,
        "held_out_rows": [r["row"] for r in source.records if r["split"] == "test"],
        "held_out_tokens": sum(len(d) for d in docs),
        "layers": reports,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    print("report", write(output / "report.json", summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction, default=True)
    evaluate(**vars(parser.parse_args()))
