"""Allocate packed expert projections under a complete text-checkpoint byte budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_small_fit import COST, FORMAT, ROLES

# Per layer: BF16 router and shared branch, signs, int64 plan, four codebooks and container.
FIXED_LAYER = (524288 + 3 * 1048576 + 2048) * 2 + 256 * (2048 + 512) + 256 * 3 * 8 + 4096
LAYERS = 40


def expected_error(losses, prior):
    """Shrink per-expert observations towards a role-specific prior for sparse routing."""
    if losses.shape != (LAYERS, 256, 3, 4) or not np.isfinite(losses).all() or (losses < 0).any():
        raise ValueError("Expected non-negative finite projection errors")
    if not 0 <= prior <= 1:
        raise ValueError("Invalid shrinkage")
    mean = losses.mean(axis=1, keepdims=True)
    scale = mean[:, :, :, 1].mean(axis=2, keepdims=True)
    if np.any(scale <= 0):
        raise ValueError("Empty calibration layer")
    return ((1 - prior) * losses + prior * mean) / scale[..., None]


def allocate(losses, budget, prior=0.18):
    error = expected_error(losses, prior).reshape(-1, 4)
    cost = np.array(list(COST.values()), dtype=np.int64)
    if budget < len(error) * cost[0]:
        raise ValueError("Budget below ternary floor")
    left, right = 0.0, float(error.max() + 1) * cost[0] / np.diff(cost).min()
    for _ in range(48):
        mid = (left + right) / 2
        pick = np.argmin(error + mid * (cost / cost[0]), axis=1)
        if cost[pick].sum() <= budget:
            right = mid
        else:
            left = mid
    pick = np.argmin(error + right * (cost / cost[0]), axis=1)
    slack = budget - int(cost[pick].sum())
    if slack < 0:
        raise ValueError("Infeasible expert budget")
    _fill(error, cost, pick, slack)
    return (pick + 1).reshape(losses.shape[:-1])


def _fill(error, cost, pick, slack):
    """Break tied upgrades deterministically without exceeding a single byte."""
    i, j = np.where(cost[None, :] > cost[pick, None])
    charge = cost[j] - cost[pick[i]]
    gain = error[i, pick[i]] - error[i, j]
    minimum = np.diff(cost).min()
    old = pick.copy()
    for k in np.argsort(-gain / charge, kind="stable"):
        if slack < minimum or gain[k] <= 0:
            break
        if charge[k] <= slack and old[i[k]] == pick[i[k]]:
            pick[i[k]] = j[k]
            slack -= int(charge[k])


def _read(path):
    return json.loads(path.read_bytes())


def read_banks(folder, source):
    records = [_read(folder / f"bank{i:02}.json") for i in range(LAYERS)]
    if any(
        (r["source_sha256"], r["layer"], r["format"]) != (source, i, FORMAT)
        for i, r in enumerate(records)
    ):
        raise ValueError("Calibration provenance mismatch")
    losses = np.asarray([r["losses"] for r in records])
    return records, losses


def _select(state, plan):
    raw = [state[str(int(b))][e, k] for e, row in enumerate(plan) for k, b in enumerate(row)]
    keys = ("router", "shared", "signs", "down_signs", "book1", "book2", "book3", "book4")
    return {
        **{k: state[k] for k in keys},
        "bits": torch.from_numpy(plan.copy()),
        "codes": torch.cat(raw),
    }


def _layer(out, index, bank, plan):
    name = f"layer{index:02}.safetensors"
    path = out / name
    record = out / f"layer{index:02}.json"
    if record.exists():
        info = _read(record)
        if (
            info["plan"] != plan.tolist()
            or info["sha256"] != sha(path)
            or info["bank"] != bank["sha256"]
        ):
            raise ValueError("Existing layer conflicts with selection")
        return info
    payload = _select(bank["state"], plan)
    tmp = path.with_suffix(".tmp")
    save_file(payload, tmp)
    tmp.rename(path)
    info = {
        "name": name,
        "bytes": path.stat().st_size,
        "sha256": sha(path),
        "bank": bank["sha256"],
        "plan": plan.tolist(),
    }
    write(record, info)
    return info


def _choice(work, spec, losses, tokenizer_bytes):
    body = _read(work / "aux" / (spec["body"] + ".json"))
    table = _read(work / "aux" / (spec["table"] + ".json"))
    remaining = spec["target"] - tokenizer_bytes - body["artifact_bytes"] - table["artifact_bytes"]
    plan = allocate(losses, remaining - FIXED_LAYER * LAYERS - 512_000, spec["prior"])
    count = {
        name: np.bincount(plan[:, :, k].flatten(), minlength=5)[1:].tolist()
        for k, name in enumerate(ROLES)
    }
    return {"spec": spec, "body": body, "table": table, "plan": plan, "counts": count, "layers": []}


def _finish(out, choice, source):
    choice.pop("plan")
    choice["source_sha256"] = source
    choice["format"] = FORMAT
    cost = sum(layer["bytes"] for layer in choice["layers"])
    print(out.name, choice["counts"], cost, write(out / "recipe.json", choice), flush=True)


def select(cache, work, specs):
    source = sha(cache / "sources.json")
    records, losses = read_banks(work / "banks", source)
    tokenizer_bytes = (cache / "tokenizer.json").stat().st_size
    trials = {}
    for spec in specs:
        out = work / spec["name"]
        if (out / "recipe.json").exists() or out in trials:
            raise FileExistsError(out)
        out.mkdir(parents=True, exist_ok=True)
        trials[out] = _choice(work, spec, losses, tokenizer_bytes)
    for i, record in enumerate(records):
        path = work / "banks" / f"bank{i:02}.safetensors"
        if sha(path) != record["sha256"]:
            raise ValueError("Expert candidates changed")
        bank = {**record, "state": load_file(path)}
        for out, choice in trials.items():
            choice["layers"].append(_layer(out, i, bank, choice["plan"][i]))
        del bank
        print("selected", i, flush=True)
    for out, choice in trials.items():
        _finish(out, choice, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--specs", type=json.loads, required=True)
    select(**vars(parser.parse_args()))
