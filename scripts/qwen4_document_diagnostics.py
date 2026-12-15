"""Post-hoc, CPU-only diagnostics for the 24 scored Qwen4 C4 windows.

All token arrays use target offsets 1..127. The corresponding routing decision is
at the preceding input offset 0..126. Never bridge a document boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ARCHIVE = (
    Path(__file__).resolve().parents[1] / "research/results/qwen4_35b_a3b_hill_2026_12_13.json"
)
RECIPES = {"e15": "under15", "e18": "under18", "e20": "under2075", "b18": "variants/b18/balanced"}
GGUF = ("UD-IQ1_S", "UD-Q2_K_XL")
FOCUS = (869, 883)
LAGS = tuple(range(-4, 5))


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _verified(path, digest):
    _check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Hash mismatch for {path}")
    return path


def _load_score(root, gguf, key, evidence, extra):
    if key in RECIPES:
        folder = root / key / ("confirm" if extra else "")
        file, digest = (
            ("quality.json", "confirm_sha256") if extra else ("report.json", "report_sha256")
        )
        report = json.loads(_verified(folder / file, evidence[digest]).read_bytes())
        return load_file(_verified(folder / "routes.safetensors", report["routes_sha256"]))
    suffix = "extra" if extra else "metal"
    folder = gguf / f"{key}-{suffix}"
    receipt = _verified(folder / "report.json", evidence[f"{suffix}_report_sha256"])
    return load_file(
        _verified(folder / "scores.safetensors", json.loads(receipt.read_bytes())["scores_sha256"])
    )


def _check_pair(data, ref, quality, routed):
    ids, losses = data["input_ids"], data["nll"]
    _check(ids.dtype == np.int64 and np.array_equal(ids, ref["input_ids"]), "Window mismatch")
    _check(
        losses.shape == (len(ids), ids.shape[1] - 1)
        and losses.dtype == np.float32
        and np.isfinite(losses).all()
        and (losses >= 0).all(),
        "Invalid NLL",
    )
    for key in ("nll", "ids", "scores") if routed else ("nll",):
        if routed or "teacher_" + key in data:
            _check(np.array_equal(ref[key], data["teacher_" + key]), "Teacher mismatch")
    for scores, name in ((losses, "document_nll"), (ref["nll"], "teacher_document_nll")):
        _check(
            np.allclose(scores.mean(1, dtype=float), quality[name], rtol=0, atol=1e-10),
            "Document loss mismatch",
        )


def _route_inputs(data):
    n, width = data["input_ids"].shape
    ids, scores = data["ids"], data["scores"]
    _check(
        ids.shape == scores.shape == (40, n * width, 8)
        and ids.dtype == np.int64
        and ids.min() >= 0
        and ids.max() < 256
        and (np.diff(np.sort(ids), axis=-1) > 0).all()
        and scores.dtype == np.float32
        and (scores >= 0).all()
        and np.allclose(scores.sum(-1), 1, atol=1e-6)
        and (scores[..., 0] == scores.max(-1)).all(),
        "Invalid router trace",
    )
    return tuple(x.reshape(40, n, width, 8)[:, :, :-1, :] for x in (ids, scores))


def _load(root, gguf, comparison):
    levels = ["original8", "extra16"]
    rows = comparison["pooled24"]["rows"]
    teachers, trials = [], {k: [] for k in (*RECIPES, *GGUF)}
    _check(
        len(rows) == len(set(rows)) == 24
        and rows == comparison["original8"]["rows"] + comparison["extra16"]["rows"]
        and set(FOCUS) <= set(rows[8:]),
        "Unexpected C4 documents",
    )
    for index, split in enumerate(levels):
        details = comparison["teacher"][split]
        teacher = root / ("extra.safetensors" if index else "baseline/teacher.safetensors")
        ref = load_file(_verified(teacher, details["teacher_sha256"]))
        _check(ref["input_ids"].shape == (8 * (index + 1), 128), "Invalid teacher windows")
        _check(np.isfinite(ref["nll"]).all() and (ref["nll"] >= 0).all(), "Invalid teacher NLL")
        labels = [
            {"split": "test", "row": r, "ids": x.tolist()}
            for r, x in zip(comparison[split]["rows"], ref["input_ids"], strict=True)
        ]
        encoded = json.dumps(labels, separators=(",", ":"), sort_keys=True).encode()
        _check(
            hashlib.sha256(encoded).hexdigest() == details["records_sha256"], "C4 labels mismatch"
        )
        teachers.append(ref)
        for key, values in trials.items():
            data = _load_score(root, gguf, key, comparison["evidence"][key], index)
            _check_pair(data, ref, comparison[split]["vs_teacher"][key], key in RECIPES)
            values.append(data)

    def together(parts):
        return {
            k: np.concatenate([x[k] for x in parts], axis=int(k in ("ids", "scores")))
            for k in ("input_ids", "nll", "ids", "scores")
            if k in parts[0]
        }

    return rows, together(teachers), {k: together(value) for k, value in trials.items()}


def _history(ids):
    """Longest exact token sequence ending now that already ended in this prefix."""
    length = np.zeros(len(ids) - 1, dtype=int)
    distance = np.zeros_like(length)
    previous = np.zeros(len(ids) + 1, dtype=int)
    for i in range(1, len(ids)):
        same = ids[:i] == ids[i]
        previous[1 : i + 1] = (1 + previous[:i]) * same
        length[i - 1] = previous[1 : i + 1].max()
        if same.any():
            distance[i - 1] = i - np.flatnonzero(same)[-1]
    return length, distance


def _routing(ref, trial):
    """Metrics on normalized top-eight probabilities with zero mass off support."""
    ids, p = ref
    choices, q = trial
    match = ids[..., None] == choices[..., None, :]
    kept = match.any(-1)
    same_support = (match * q[..., None, :]).sum(-1)
    return {
        "top1": ids[..., 0] == choices[..., 0],
        "overlap": kept.mean(-1),
        "retained_mass": (p * kept).sum(-1),
        "tv": np.maximum(0, 1 - np.minimum(p, same_support).sum(-1)),
        "teacher_peak": p[..., 0],
        "trial_peak": q[..., 0],
    }


def _exposure(ref, recipe, banks):
    """Average role precision and calibration coverage, weighted by teacher routes."""
    source, weights = ref
    plan = np.asarray([r["plan"] for r in recipe["layers"]])
    mass = np.asarray([r["mass"] for r in banks])
    _check(
        plan.shape == (40, 256, 3)
        and np.isin(plan, (1, 2, 3, 4)).all()
        and mass.shape == (40, 256)
        and np.isfinite(mass).all()
        and mass.min() >= 0,
        "Invalid expert metadata",
    )
    _check([r["bank"] for r in recipe["layers"]] == [r["sha256"] for r in banks], "Wrong banks")
    index = (np.arange(len(plan))[:, None, None, None], source)
    bits = plan[index]
    return {
        "uncalibrated_mass": (weights * (mass[index] == 0)).sum(-1),
        "at_most_w2": (weights[..., None] * (bits <= 2)).sum(-2).mean(-1),
        "w4": (weights[..., None] * (bits == 4)).sum(-2).mean(-1),
    }


def _lag(tv, losses, lag):
    """Within-document centred correlation. Negative lag samples earlier routing."""
    _check(tv.shape == losses.shape and abs(lag) < tv.shape[-1], "Unaligned lag inputs")
    if lag < 0:
        tv, losses = tv[:, :lag], losses[:, -lag:]
    if lag > 0:
        tv, losses = tv[:, lag:], losses[:, :-lag]
    a, b = (m - m.mean(1, keepdims=True) for m in (tv, losses))
    denom = math.sqrt((a * a).sum() * (b * b).sum())
    return round(float((a * b).sum() / denom), 5) if denom else None


def _sum(x):
    return round(float(x.sum()), 6)


def _vec(x):
    return x.astype(float).round(5).tolist()


def _loss(delta, teacher, history):
    confident = teacher < 0.5
    return {
        "targets": int(delta.size),
        "net_nats": _sum(delta),
        "positive_nats": _sum(np.maximum(delta, 0)),
        "ppl_change_percent": round(100 * math.expm1(float(delta.mean())), 5),
        "first_seen_nats": _sum(delta[history == 0]),
        "repeated_bigram_nats": _sum(delta[history >= 2]),
        "confident_nats": _sum(delta[confident]),
        "confident_targets": int(confident.sum()),
        "confident_spikes": int((confident & (delta > 2)).sum()),
        "teacher_nll_over_4_nats": _sum(delta[teacher > 4]),
    }


def _document(delta, teacher, length, routes):
    result = _loss(delta, teacher, length)
    if routes:
        result["routing"] = {k: round(float(x.mean()), 5) for k, x in routes.items()}
    return result


def _profiles(routes, delta):
    tv = routes["tv"].mean(0, dtype=float)
    return {
        "layer": {k: _vec(x.mean((1, 2))) for k, x in routes.items()},
        "tv_lag_r": [_lag(tv, delta, k) for k in LAGS],
        "tv_abs_delta_lag_r": [_lag(tv, abs(delta), k) for k in LAGS],
    }


def _focus(delta, routes):
    result = {"delta_nats": _vec(delta)}
    if routes:
        result["predictor"] = {k: _vec(x.mean(0)) for k, x in routes.items()}
        result["tv_first_10"] = _vec(routes["tv"][:10].mean(0))
        result["tv_last_10"] = _vec(routes["tv"][-10:].mean(0))
    return result


def _contribution(delta, focus):
    selected = delta[focus].sum()
    total = delta.sum()
    return {
        "net_nats": round(float(selected), 6),
        "net_share": round(float(selected / total), 6) if total else None,
        "positive_share": round(
            float(np.maximum(delta[focus], 0).sum() / np.maximum(delta, 0).sum()), 6
        )
        if (delta > 0).any()
        else None,
    }


def _model(delta, teacher, lengths, rows, groups, routes):
    scores, detailed, aggregate = {}, {}, {}
    for i, row in enumerate(rows):
        token_routes = {k: x[:, i] for k, x in routes.items()}
        scores[row] = _document(delta[i], teacher[i], lengths[i], token_routes)
        if row in FOCUS:
            detailed[row] = _focus(delta[i], token_routes)
    for label, mask in groups.items():
        summary = _loss(delta[mask], teacher[mask], lengths[mask])
        if routes:
            summary.update(_profiles({k: x[:, mask] for k, x in routes.items()}, delta[mask]))
        aggregate[label] = summary
    subset = groups["focus2"]
    return {
        "contribution_pooled": _contribution(delta, subset),
        "contribution_extra": _contribution(delta[8:], subset[8:]),
        "documents": scores,
        "groups": aggregate,
        "focus": detailed,
    }


def _landmarks(ids, teacher, delta, rows):
    """Compare the largest four E20 setbacks per window against the same ID elsewhere."""
    result = []
    for i in np.flatnonzero(np.isin(rows, FOCUS)):
        for j in np.argsort(-delta["e20"][i], kind="stable")[:4]:
            token = ids[i, j + 1]
            mask = ids[:, 1:] == token
            mask[i] = False
            result.append(
                {
                    "row": rows[i],
                    "target": int(j + 1),
                    "id": int(token),
                    "teacher_probability": round(math.exp(-teacher[i, j]), 7),
                    "other_window_targets": int(mask.sum()),
                    "delta_nats": {k: round(float(d[i, j]), 5) for k, d in delta.items()},
                    "other_window_net_nats": {k: _sum(d[mask]) for k, d in delta.items()}
                    if mask.any()
                    else None,
                }
            )
    return result


def diagnose(root, unsloth, archive=ARCHIVE):
    raw = archive.read_bytes()
    comparison = json.loads(raw)["comparison"]
    rows, teacher, trials = _load(root, unsloth, comparison)
    ids, base = teacher["input_ids"], teacher["nll"].astype(float)
    ref = _route_inputs(teacher)
    lengths, distances = map(np.stack, zip(*map(_history, ids), strict=True))
    focus = np.isin(rows, FOCUS)
    groups = {
        "pooled24": np.ones(24, dtype=bool),
        "extra16": np.arange(24) >= 8,
        "focus2": focus,
        "controls22": ~focus,
        **{str(i): np.array(rows) == i for i in FOCUS},
    }
    banks = [(root / "banks" / f"bank{i:02}.json").read_bytes() for i in range(40)]
    bank_digest = hashlib.sha256(b"".join(banks)).hexdigest()
    banks = [json.loads(b) for b in banks]
    delta = {k: t["nll"].astype(float) - base for k, t in trials.items()}
    results = {}
    for name, data in trials.items():
        routes = {}
        if name in RECIPES:
            path = root / RECIPES[name] / "recipe.json"
            recipe = json.loads(
                _verified(path, comparison["evidence"][name]["recipe_sha256"]).read_bytes()
            )
            routes = _routing(ref, _route_inputs(data))
            routes.update(_exposure(ref, recipe, banks))
        results[name] = _model(delta[name], base, lengths, rows, groups, routes)
    return {
        "protocol": "qwen4-c4-document-diagnostics-v1",
        "measurements_sha256": hashlib.sha256(raw).hexdigest(),
        "calibration_bank_json_sha256": bank_digest,
        "rows": rows,
        "lag_offsets": LAGS,
        "definitions": {
            "alignment": "Target offsets 1..127, router input offsets 0..126. Layers 0..39.",
            "net": "Candidate minus teacher NLL, summed in nats. Positive means worse.",
            "confidence": "Teacher target NLL below 0.5. A spike adds over 2 nats.",
            "history": "Prior same-ID distance and longest exact suffix seen earlier in this document. Zero means unseen.",
            "routing": "Normalized top-eight distributions. TV is total variation. Peaks are maximum weights.",
            "exposure": "Teacher-weighted role fractions across gate, up and down. Uncalibrated mass uses zero calibration mass.",
            "lags": "Within-window centered Pearson r of layer-mean TV at predictor plus lag against signed or absolute excess NLL.",
            "scope": "Post-hoc. Matched text targets only. No GGUF routing traces.",
        },
        "history": {
            r: {
                "first_seen": int((lengths[i] == 0).sum()),
                "repeated_bigram": int((lengths[i] >= 2).sum()),
            }
            for i, r in enumerate(rows)
        },
        "focus": {
            rows[i]: {
                "teacher_nll": _vec(base[i]),
                "suffix_length": lengths[i].tolist(),
                "distance": distances[i].tolist(),
            }
            for i in np.flatnonzero(focus)
        },
        "landmarks": _landmarks(ids, base, delta, rows),
        "models": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "unsloth", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    args = p.parse_args()
    payload = json.dumps(
        diagnose(args.root, args.unsloth, args.archive), allow_nan=False, separators=(",", ":")
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(payload + "\n")


if __name__ == "__main__":
    main()
