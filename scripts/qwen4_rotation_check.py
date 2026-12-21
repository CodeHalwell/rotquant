"""Paired layer-zero QAT controls on disjoint development windows.

The first eight windows are pinned source calibration. Two further groups
of eight come from the archived 64-window development split. Reserve its
last 48 windows for comparison only. No confirmation rows are accepted.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from rotquant.eval.statistics import bootstrap_mean_interval
from scripts import qwen4_recovery_blind as blind
from scripts import qwen4_source_train as tr


@torch.no_grad()
def _trace(source, rows):
    blind._data()._validate(rows, "dev")
    docs, hidden = source.inputs("calibration")
    if len(docs) != 8 or len(rows) != 64 or 1 in source.config["ple_layer_ids"]:
        raise ValueError("Expected eight calibration and 64 validation windows, no PLE on block 0")
    emb = tr.prep.tensor(source.root, source.metadata["inventory"][tr.prep.EMBED])
    for row in rows:
        ids = torch.tensor(row["ids"])
        docs.append(ids.cuda())
        hidden.append(emb[ids].to("cuda", torch.float32).repeat(1, source.config["hc_count"]))
    tokens = torch.stack(docs)
    if tokens.shape != (72, 128) or len(tokens.unique(dim=0)) != 72:
        raise ValueError("Incomplete or overlapping calibration and validation inputs")
    layer, mlp = source.load(0)
    router, _ = tr.protected(mlp)
    _, signals = tr.advance(layer, docs, hidden, router)
    return mlp, signals


@torch.no_grad()
def _mixture(x, ids, scores, gate_up, down, *, packed):
    # Keep only the active experts on the GPU. Accumulate in the original
    # router's slot order, as in optimise_qwen4_prefix.Original.
    order = ids.flatten().argsort(stable=True)
    counts = torch.bincount(ids.flatten(), minlength=len(down)).tolist()
    result = x.new_empty((ids.numel(), x.shape[-1]))
    for i, slots in enumerate(order.split(counts)):
        if not slots.numel():
            continue
        if packed:
            gu, d = (tr.qat.decode(bank[i], device=x.device) for bank in (gate_up, down))
        else:
            gu, d = (bank[i].to(x.device, torch.float32) for bank in (gate_up, down))
        gate, up = F.linear(x[slots // ids.shape[1]], gu).chunk(2, -1)
        result[slots] = F.linear(F.silu(gate) * up, d)
    return (result.view(*ids.shape, -1) * scores[..., None]).sum(1)


def _fit(mlp, signals, plan, fold, steps, learn):
    x, ids, scores = signals
    start = fold * 1024
    a = slice(start, start + 768)
    b = slice(start + 768, start + 896)
    train, _ = tr.routed_examples(x[a], ids[a], scores[a], 32)
    dev, counts = tr.routed_examples(x[b], ids[b], scores[b], 16)
    gates, downs, metrics = [], [], []
    for i in range(0, 256, 4):
        s = slice(i, i + 4)
        g, d, m = tr.qat.fit_pair(
            mlp["experts.gate_up_proj"][s],
            mlp["experts.down_proj"][s],
            train[s],
            dev_x=dev[s],
            steps=steps,
            seed=i,
            learn_rotation=learn,
            gate_fraction=plan["roles"]["gate_up"]["ternary_fraction"],
            down_fraction=plan["roles"]["down"]["ternary_fraction"],
            group_size=plan["group_size"],
        )
        gates.extend(g)
        downs.extend(d)
        metrics.extend(m)
    size = sum(map(len, gates)) + sum(map(len, downs))
    summary = tr._summarise(metrics)
    if size * 40 != plan["routed_bytes"] or bool(summary["nonzero_rotations"]) != learn:
        raise ValueError("Different byte budget or unexpected rotation mode")
    return gates, downs, {**summary, "bytes": size, "no_selection_routes": int((counts == 0).sum())}


def _errors(actual, target):
    if actual.shape != target.shape or len(target) != 48 * 128:
        raise ValueError("Expected 48 independent 128-token comparisons")
    numerator = (actual - target).square().view(48, -1).sum(1, dtype=torch.float64).cpu()
    denominator = target.square().view(48, -1).sum(1, dtype=torch.float64).cpu()
    if not (torch.isfinite(numerator + denominator).all() and (denominator > 0).all()):
        raise ValueError("Invalid paired error")
    return numerator, denominator


def _paired(fixed, learned):
    delta = learned - fixed
    lo, hi = bootstrap_mean_interval(delta, draws=2000, seed=17)
    return {
        "fixed": float(fixed.mean()),
        "learned": float(learned.mean()),
        "learned_minus_fixed": float(delta.mean()),
        "paired_document_ci95": [lo, hi],
        "learned_wins": int((delta < 0).sum()),
        "fixed_wins": int((delta > 0).sum()),
        "documents": len(delta),
    }


def run(cache, records, output):
    source = tr.Source(cache)
    if source.digest != tr.SOURCE:
        raise ValueError("Unexpected source")
    plan = tr.budgeter.plan(tr.budgeter.inventory(cache=cache), budget=11_000_000_000, mode="sign")
    mlp, signals = _trace(source, json.loads(records.read_bytes()))
    final = [t[24 * 128 :] for t in signals]
    target = _mixture(*final, mlp["experts.gate_up_proj"], mlp["experts.down_proj"], packed=False)
    output.mkdir(parents=True)
    results = []
    for fold, steps in ((0, 16), (1, 16), (2, 16), (0, 4), (0, 32)):
        comparisons = []
        for learn in (False, True):
            g, d, metrics = _fit(mlp, signals, plan, fold, steps, learn)
            sq, energy = _errors(_mixture(*final, g, d, packed=True), target)
            error = sq / energy
            comparisons.append(error)
            result = {
                "calibration_fold": fold,
                "steps": steps,
                "learn": learn,
                "metrics": metrics,
                "nmse": error.tolist(),
                "squared_error": sq.tolist(),
                "teacher_energy": energy.tolist(),
            }
            tr.write(output / f"f{fold}-{steps}-{int(learn)}.json", result)
            print("checked", fold, steps, learn, float(error.mean()), flush=True)
            del g, d
        paired = {"fold": fold, "steps": steps, **_paired(*comparisons)}
        print(paired, flush=True)
        results.append(paired)
    return tr.write(
        output / "report.json",
        {
            "source_sha256": source.digest,
            "dev_sha256": blind.RECORDS["dev"],
            "device": torch.cuda.get_device_name(),
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "paired": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "records", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    print(run(**vars(p.parse_args())))
