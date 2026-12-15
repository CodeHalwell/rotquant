"""Build matched B18, routing-only and teacher-recovered expert banks in one pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import silu

from rotquant.moe_fit_cuda import fit
from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_small_fit as base
from scripts.optimise_qwen4_prefix import Source, sha, write
from scripts.optimise_qwen4_small import _link_tree
from scripts.qwen4_layer_pack import SHARED
from scripts.qwen4_route_teacher import TRAIN, WIDTH, records
from scripts.qwen4_routed_plan import make_plan
from scripts.qwen4_scale_distill import distill
from scripts.qwen4_small_compare import SOURCE

PRIOR = "f00a15a24d9c838e3bf4a96e2dffd518dd782cb45a626c2474f9dcee0382787c"
RIDGE = {"distilled": 0.5, "shrink": 3.0}
NAMES = ("baseline", "routed", *RIDGE)
STRENGTH = 0.90
BATCH = 32


def read(path, pin=None):
    if pin and sha(path) != pin:
        raise ValueError(f"Checksum changed for {path.name}")
    return json.loads(path.read_bytes())


def _allocation(inputs, ref):
    prior = inputs / "prior"
    lock = read(prior / "lock.json", PRIOR)
    recipe = read(prior / "recipe.json", lock["recipe_sha256"])
    meta = read(prior / "model/manifest.json", lock["manifest_sha256"])
    stats = read(ref / "routing.json", read(ref / "reference.json")["fit_sha256"])
    fitting, _ = records(inputs)
    if read(ref / "training.json") != fitting[:TRAIN]:
        raise ValueError("Unexpected fitting windows")
    if any(sum(r["counts"]) != 8 * TRAIN * WIDTH for r in stats):
        raise ValueError("Incomplete teacher calibration")
    routed = make_plan(inputs / "receipts", stats, strength=STRENGTH)
    original = np.asarray([layer["plan"] for layer in recipe["layers"]])
    cost = np.asarray([0, *base.COST.values()])
    if original.shape != routed.shape or cost[original].sum() != cost[routed].sum():
        raise ValueError("Unmatched expert budgets")
    return recipe, meta, stats, original, routed


def _project(w, signs, books, old, new):
    """Fit the union of requested codes and scatter into the two row orders."""
    a, b = [None] * len(w), [None] * len(w)
    dense = torch.empty_like(w)
    for bits, book in books.items():
        indices = np.flatnonzero((old == bits) | (new == bits))
        if not len(indices):
            continue
        ix = torch.as_tensor(indices, device=w.device)
        packed, approx = fit(w[ix], signs[ix], bits, book)
        target = []
        for j, index in enumerate(indices):
            if old[index] == bits:
                a[index] = packed[j]
            if new[index] == bits:
                b[index] = packed[j]
                target.append(j)
        if target:
            use = torch.tensor(target, device=w.device)
            dense.index_copy_(0, ix[use], approx[use])
    return a, b, dense


def recover(packed, restored, x, target, weight, ridge):
    """Only scale words vary between the routed and recovered checkpoints."""
    # Solve all widths together. The solver consumes only the scale prefix
    # and copies the rest verbatim. Actual symbols never leave their pages.
    head = 2 * base.GROUPS
    scales = torch.stack([v[:head] for v in packed])
    words = scales.new_zeros((len(packed), base.COST[1]))
    words[:, :head] = scales
    fitted, matrix = distill(x, target, weight, restored, words, ridge=ridge)
    payload = [torch.cat([fitted[i, :head], v[head:]]) for i, v in enumerate(packed)]
    return payload, matrix


def _batch(mats, signs, books, old, new, x, weight):
    y_gate = base.linear(x, mats[0])
    y_up = base.linear(x, mats[1])
    target = [y_gate, y_up, base.linear(silu(y_gate) * y_up, mats[2])]
    codes = {k: [] for k in NAMES}
    outputs = {k: [] for k in NAMES[1:]}
    for j, w in enumerate(mats):
        a, b, m = _project(w, signs[int(j == 2)], books, old[:, j], new[:, j])
        codes["baseline"].append(a)
        codes["routed"].append(b)
        for key, pred in outputs.items():
            inputs = x if j < 2 else silu(pred[0]) * pred[1]
            dense = m
            if key in RIDGE:
                payload, dense = recover(b, m, inputs, target[j], weight, RIDGE[key])
                codes[key].append(payload)
            pred.append(base.linear(inputs, dense))
    errors = {k: ((v[-1] - target[-1]).square().sum(-1) * weight).sum() for k, v in outputs.items()}
    errors["power"] = (target[-1].square().sum(-1) * weight).sum()
    packed = {
        k: torch.cat([m for group in zip(*triples, strict=True) for m in group]).cpu()
        for k, triples in codes.items()
    }
    return packed, {k: v.item() for k, v in errors.items()}


def _source_mlp(source, i):
    prefix = f"{prep.PREFIX}{i}.mlp."
    return {
        key[len(prefix) :]: prep.tensor(source.root, spec)
        for key, spec in source.metadata["inventory"].items()
        if key.startswith(prefix)
    }


def _trace(ref, i, row):
    path = ref / f"fit{i:02}.safetensors"
    if sha(path) != row["trace_sha256"]:
        raise ValueError("Teacher trace mismatch")
    trace = load_file(path)
    if trace["x"].shape != (WIDTH * TRAIN, 2048):
        raise ValueError("Unexpected calibration dimensions")
    return base.calibration_rows(*(trace[key].cuda() for key in ("x", "ids", "scores")))[:2]


def _layer(i, mlp, x, weights, books, old, new):
    signs = base._signs(i)
    diagonals = [s.cuda() for s in signs]
    data = {
        "router": mlp["gate.weight"].clone(),
        "shared": torch.cat([mlp[k].flatten() for k in SHARED]),
        "signs": signs[0],
        "down_signs": signs[1],
        **{f"book{b}": v.cpu() for b, v in books.items()},
    }
    codes = {key: [] for key in NAMES}
    errors = {}
    for start in range(0, 256, BATCH):
        sl = slice(start, start + BATCH)
        gu = mlp["experts.gate_up_proj"][sl].to("cuda", torch.float32)
        mats = [t.contiguous() for t in gu.chunk(2, dim=1)]
        mats.append(mlp["experts.down_proj"][sl].to("cuda", torch.float32))
        packed, metrics = _batch(
            mats, [s[sl] for s in diagonals], books, old[sl], new[sl], x[sl], weights[sl]
        )
        for key, piece in packed.items():
            codes[key].append(piece)
        for key, value in metrics.items():
            errors[key] = errors.get(key, 0.0) + value
    return data, codes, errors


def _export(work, i, baseline, plans, data, codes):
    records = {}
    for name in NAMES:
        bits = plans[name][i]
        path = work / name / "model" / f"layer{i:02}.safetensors"
        payload = dict(data, bits=torch.from_numpy(bits.copy()), codes=torch.cat(codes[name]))
        staged = path.with_suffix(".tmp")
        save_file(payload, staged)
        digest = sha(staged)
        if name == "baseline" and digest != baseline["sha256"]:
            raise ValueError(f"Regenerated B18 layer {i} differs from the pinned checkpoint")
        if path.exists() and sha(path) != digest:
            raise ValueError("Inconsistent partial layer")
        staged.replace(path)
        records[name] = {"name": path.name, "bytes": path.stat().st_size, "sha256": digest}
    return records


def _bind_auxiliary(work, spec, meta, path):
    for key, directory in (("table", "ngram"), ("body", "body")):
        src = work / "aux" / spec[key]
        if sha(src / "manifest.json") != meta[key]["manifest_sha256"]:
            raise ValueError(f"{key} differs from the original balanced model")
        _link_tree(src, path / directory)
    os.link(work / "cache/tokenizer.json", path / "tokenizer.json")
    if sha(path / "tokenizer.json") != meta["tokenizer_sha256"]:
        raise ValueError("Incorrect tokenizer")


def _update(meta, recipe, name, plan, layers, ref):
    counts = {
        role: np.bincount(plan[:, :, j].flatten(), minlength=5)[1:].tolist()
        for j, role in enumerate(base.ROLES)
    }
    for document in (meta, recipe):
        document["spec"]["name"] = name
        document["counts"] = counts
    meta["layers"] = layers
    recipe["layers"] = [
        {**record, "plan": bits.tolist()} for record, bits in zip(layers, plan, strict=True)
    ]
    recipe.pop("rebalance", None)
    recipe["recovery"] = {
        "baseline_lock": PRIOR,
        "strength": STRENGTH,
        "ridge": RIDGE.get(name),
        "training_sha256": sha(ref / "training.json"),
        "statistics_sha256": sha(ref / "routing.json"),
    }


def seal(work, name, prior, manifest, plan, records):
    out = work / name
    meta, recipe = deepcopy(manifest), deepcopy(prior)
    if name != "baseline":
        _update(meta, recipe, name, plan, [r[name] for r in records], work / "reference")
    _bind_auxiliary(work, meta["spec"], meta, out / "model")
    checksum = write(out / "model/manifest.json", meta)
    total = sum(f.stat().st_size for f in (out / "model").rglob("*") if f.is_file())
    if total > 18_000_000_000:
        raise ValueError("Exceeded 18 GB")
    from scripts.optimise_qwen4_small import LOCK

    lock = {
        "manifest_sha256": checksum,
        "artifact_bytes": total,
        "recipe_sha256": write(out / "recipe.json", recipe),
        "teacher_lock": LOCK,
    }
    digest = write(out / "lock.json", lock)
    if name == "baseline" and digest != PRIOR:
        raise ValueError("Baseline lock changed")
    print("sealed", name, digest, total, flush=True)


def _resume(path, work):
    record = read(path)
    for name in NAMES:
        layer = record["layers"][name]
        if sha(work / name / "model" / layer["name"]) != layer["sha256"]:
            raise ValueError("Incomplete or corrupted layer on resume")
    return record["layers"]


@torch.inference_mode()
def run(work, inputs, limit=40):
    ref = work / "reference"
    prior, meta, stats, old, new = _allocation(inputs, ref)
    source = Source(work / "cache")
    if source.digest != SOURCE or not 1 <= limit <= 40:
        raise ValueError("Invalid source or layer count")
    plans = {k: old if k == "baseline" else new for k in NAMES}
    lock = {
        "plan": hashlib.sha256(new.astype("<i8").tobytes()).hexdigest(),
        "training": sha(ref / "routing.json"),
        "changed": int((new != old).sum()),
        "strength": STRENGTH,
        "ridge": RIDGE,
    }
    bank = work / "fit"
    bank.mkdir(exist_ok=True)
    if not (bank / "spec.json").exists():
        write(bank / "spec.json", lock)
    if read(bank / "spec.json") != lock:
        raise ValueError("Experiment changed on resume")
    print("plan", lock, flush=True)
    for name in NAMES:
        (work / name / "model").mkdir(exist_ok=True, parents=True)
    books = {b: c.cuda() for b, c in base.books().items()}
    layers = []
    for i in range(limit):
        path = bank / f"step{i:02}.json"
        if path.exists():
            layers.append(_resume(path, work))
            continue
        start = time.monotonic()
        trace = _trace(ref, i, stats[i])
        data, codes, errors = _layer(i, _source_mlp(source, i), *trace, books, old[i], new[i])
        exports = _export(work, i, prior["layers"][i], plans, data, codes)
        write(path, {"layers": exports, "calibration_sse": errors})
        layers.append(exports)
        del data, codes, trace
        print("fit", i + 1, round(time.monotonic() - start, 2), errors, flush=True)
    if limit == 40:
        for name in NAMES:
            seal(work, name, prior, meta, plans[name], layers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=40)
    run(**vars(parser.parse_args()))
