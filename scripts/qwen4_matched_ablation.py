"""Compare reloaded IQ and RQQ1 frames for twelve Qwen4 experts.

The two calibration windows choose a replacement per expert. The 48 development
windows score that frozen selector. A separate, development-filtered recipe can
only veto its choices. It needs independent validation before deployment.
"""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from rotquant import qwen4_iq as iq
from scripts import qwen4_matched as matched
from scripts import qwen4_matched_qat as study
from scripts import qwen4_source_train as tr

CANDIDATES = (
    "balanced_fixed",
    "down_ptq",
    "down_fixed",
    "down_learned",
    "down_discrete",
    "down_discrete_angle",
)


def _iq(run, i, trace_pin, ids, threads):
    name = f"layer{i:02}"
    row = tr._read(run / (name + ".json"))
    path = run / "model" / (name + ".safetensors")
    matched._validate(row["layer"], path, i)
    if row["trace"] != trace_pin:
        raise ValueError("IQ was calibrated with a different trace")
    data = load_file(path)
    if set(data) != set(tr.PROTECTED + tr.ROLES) or any(
        data[k].dtype != torch.bfloat16 for k in tr.PROTECTED
    ):
        raise ValueError("Invalid protected IQ tensors")
    decoded = []
    for key, shape in matched.shapes(i).items():
        if data[key].shape != shape or data[key].dtype != torch.uint8:
            raise ValueError("Invalid packed IQ dimensions")
        decoded.append(iq.dequantize(data[key][ids], matched.kinds(i)[key], threads=threads))
    return decoded, row["layer"]


def _rqq(folder, label, detail, plan, seeds):
    path, fit = folder / (label + ".safetensors"), folder / (label + "-fit.json")
    if (
        path.is_symlink()
        or tr.sha(path) != detail["frame_sha256"]
        or tr.sha(fit) != detail["fit_sha256"]
        or detail["exact_reload"] is not True
    ):
        raise ValueError("Invalid QAT frame or fit receipt")
    data, metrics = load_file(path), tr._read(fit)
    if set(data) != set(tr.ROLES) or len(metrics) != len(seeds):
        raise ValueError("Incomplete sampled expert frames")
    decoded = []
    for key, sub in zip(tr.ROLES, ("gate", "down"), strict=True):
        spec, frames = plan["roles"][key], data[key]
        layout = (*spec["shape"], plan["group_size"], spec["ternary_rows"])
        if frames.shape != (len(seeds), spec["frame_bytes"]) or frames.dtype != torch.uint8:
            raise ValueError("Invalid RQQ1 dimensions")
        for row, data_row, seed in zip(frames, metrics, seeds, strict=True):
            packed = row.numpy().tobytes()
            if (
                study.qat._verify(packed) != layout
                or hashlib.sha256(packed).hexdigest() != data_row[sub]["sha256"]
                or data_row[sub]["seed"] != (seed if key == "gate_up" else seed ^ 0x5EED5EED)
            ):
                raise ValueError("Wrong RQQ1 expert order or projection")
        decoded.append(study.qat.decode_batch(frames))
    return decoded


def _select(signals, ids, teacher, arms, delta, room):
    """Use actual selection dispatches only. Retain IQ on ties or missing evidence.

    Reserve positive deltas without borrowing from smaller frames, so the
    development veto can always roll back individual replacements safely.
    """
    rows = []
    for j, expert in enumerate(ids.tolist()):
        count = int((signals[1] == expert).sum())
        losses = {}
        if count:
            for name, bank in arms.items():
                result = study.score(
                    signals,
                    ids[j : j + 1],
                    [w[j : j + 1] for w in teacher],
                    [w[j : j + 1] for w in bank],
                )
                losses[name] = result["weighted_nmse"]
        chosen = min(losses, key=lambda k: (losses[k], k != "iq")) if count else "iq"
        if chosen != "iq":
            if delta > room:
                chosen = "iq"
            else:
                room -= max(delta, 0)
        rows.append(
            {"expert": expert, "slot": j, "dispatches": count, "nmse": losses, "selected": chosen}
        )
    return rows, room


def _paired(base, candidate, *, documents=48):
    """Ratio of sums, resampling the same documents in every arm and layer."""
    x, y = (np.asarray(r["window_squared_error"], dtype=np.float64) for r in (base, candidate))
    if (
        type(documents) is not int
        or documents < 2
        or x.shape != (documents,)
        or y.shape != x.shape
        or not np.isfinite(x + y).all()
        or (x < 0).any()
        or (y < 0).any()
        or x.sum() <= 0
        or base["window_energy"] != candidate["window_energy"]
    ):
        raise ValueError("Incompatible paired measurements")
    indices = np.random.default_rng(17).integers(documents, size=(5000, documents))
    denom = x[indices].sum(1)
    ci = None
    if (denom > 0).all():
        change = 100 * (y[indices].sum(1) / denom - 1)
        ci = np.quantile(change, [0.025, 0.975]).tolist()
    return {
        "change_percent": float(100 * (y.sum() / x.sum() - 1)),
        "ci95_percent": ci,
        "wins": int((y < x).sum()),
        "ties": int((y == x).sum()),
    }


def _recommend(layer, rows, scores, size, old_size, pins):
    result = []
    for row in rows:
        j, choice = row["slot"], row["selected"]
        before, after = (scores[name]["experts"][j] for name in ("iq", "selected"))
        if before["id"] != row["expert"] or after["id"] != row["expert"]:
            raise ValueError("Development expert order changed")
        if choice != "iq" and after["nmse"] < before["nmse"]:
            result.append(
                {
                    "layer": layer,
                    "expert": row["expert"],
                    "slot": j,
                    "arm": choice,
                    "frames_sha256": pins[choice],
                    "iq_layer_sha256": pins["iq"],
                    "old_bytes": old_size,
                    "new_bytes": size,
                    "iq_dev_nmse": before["nmse"],
                    "replacement_dev_nmse": after["nmse"],
                }
            )
    return result


def _layer(cache, inventory, run, i, threads, room):
    signals, info = study.trace(run / "traces", i)
    ids, _, _, counts, selected_counts = study.sample(signals)
    folder = run / "qat" / f"layer{i:02}"
    prior = tr._read(folder / "report.json")
    seeds = (ids + i * 256).tolist()
    balanced, down = study.plans(inventory)
    if (
        prior["format"] != "qwen4-matched-qat-v1"
        or prior["trace"] != info
        or prior["expert_ids"] != ids.tolist()
        or prior["fit_counts"] != counts.tolist()
        or prior["selection_counts"] != selected_counts.tolist()
        or prior["seed"] != seeds
        or prior["plans"] != {"balanced": balanced, "down": down}
        or prior["steps"] != study.STEPS
    ):
        raise ValueError("Different calibration, sample or budget in QAT report")
    baseline, receipt = _iq(run, i, info["sha256"], ids, threads)
    old_size = receipt["payload"] // tr.EXPERTS
    new_size = down["routed_bytes"] // down["experts"]
    teacher = []
    for role in tr.ROLES:
        key = f"{tr.prep.PREFIX}{i}.mlp.experts.{role}_proj"
        teacher.append(tr.prep.tensor(cache, inventory[key])[ids].float())
    arms, pins = {"iq": baseline}, {"iq": receipt["sha256"]}
    for label in CANDIDATES:
        detail = prior["arms"][label]
        plan = balanced if label == "balanced_fixed" else down
        arms[label] = _rqq(folder, label, detail, plan, seeds)
        pins[label] = detail["frame_sha256"]
    selection = tuple(v[768:1024] for v in signals)
    rows, room = _select(selection, ids, teacher, arms, new_size - old_size, room)
    arms["selected"] = [
        torch.stack([arms[r["selected"]][k][r["slot"]] for r in rows]) for k in range(2)
    ]
    development = tuple(v[1024:] for v in signals)
    scores = {k: study.score(development, ids, teacher, v) for k, v in arms.items()}
    for label in CANDIDATES:
        for key in ("window_energy", "window_squared_error"):
            if not np.allclose(scores[label][key], prior["arms"][label][key], rtol=1e-6, atol=0):
                raise ValueError(f"Reloaded {label} did not reproduce the QAT comparison")
    recs = _recommend(i, rows, scores, new_size, old_size, pins)
    result = {
        "layer": i,
        "trace_sha256": info["sha256"],
        "payload_sha256": pins,
        "qat_report_sha256": tr.sha(folder / "report.json"),
        "iq_expert_bytes": old_size,
        "rqq1_expert_bytes": new_size,
        "selector": rows,
        "scores": scores,
        "paired_vs_iq": {k: _paired(scores["iq"], v) for k, v in scores.items() if k != "iq"},
    }
    return result, recs, room


def _summary(layers):
    totals = {}
    for key in ("iq", *CANDIDATES, "selected"):
        totals[key] = {
            field: np.sum([l["scores"][key][field] for l in layers], axis=0).tolist()
            for field in ("window_squared_error", "window_energy")
        }
    return {
        key: {
            "weighted_nmse": math.fsum(v["window_squared_error"]) / math.fsum(v["window_energy"]),
            "paired_vs_iq": _paired(totals["iq"], v),
        }
        for key, v in totals.items()
    }


@torch.inference_mode()
def compare(cache, run, output, threads=4):
    if any(
        output.resolve().is_relative_to(p.resolve())
        for p in (cache, run / "traces", run / "model", run / "qat")
    ):
        raise ValueError("Use a separate ablation directory")
    if tr.sha(cache / "sources.json") != tr.SOURCE:
        raise ValueError("Unexpected BF16 cache")
    plan = matched.plan(cache)
    if tr._read(run / "plan.json") != plan:
        raise ValueError("Unexpected IQ plan")
    inventory = tr.budgeter.inventory(cache=cache)
    base = plan["projected_bytes"]
    if (run / "model" / "manifest.json").is_file():
        base = max(base, tr._bytes(run / "model"))
    room = matched.CAP - base
    if room < 0:
        raise ValueError("IQ baseline already exceeds budget")
    output.mkdir(parents=True)
    layers, replacements = [], []
    for i in study.LAYERS:
        layer, recs, room = _layer(cache, inventory, run, i, threads, room)
        layers.append(layer)
        replacements.extend(recs)
        tr.write(output / f"layer{i:02}.json", layer)
        print("Layer", i, layer["paired_vs_iq"]["selected"], flush=True)
    frozen = base + sum(
        (item["rqq1_expert_bytes"] - item["iq_expert_bytes"])
        for item in layers
        for r in item["selector"]
        if r["selected"] != "iq"
    )
    projected = base + sum(r["new_bytes"] - r["old_bytes"] for r in replacements)
    if max(frozen, projected) > matched.CAP:
        raise ValueError("Mixed expert plan exceeds package cap")
    shared = {
        "source": tr.SOURCE,
        "records": plan["records"],
        "budget_bytes": matched.CAP,
        "baseline_bytes_for_planning": base,
        "quality_passed": None,
        "promoted": False,
        "scope": "sampled expert contributions, squared teacher route weights",
    }
    report = {
        **shared,
        "format": "qwen4-matched-iq-ablation-v1",
        "selection_windows": [6, 8],
        "dev_windows": [0, 48],
        "raw_iq_without_gains": True,
        "bootstrap": {"seed": 17, "draws": 5000, "unit": "paired window"},
        "selector_projected_bytes": frozen,
        "layers": layers,
        "summary": _summary(layers),
        "code_sha256": {
            p.name: tr.sha(p)
            for p in map(Path, (__file__, matched.__file__, study.__file__, iq.__file__))
        },
    }
    pin = tr.write(output / "report.json", report)
    return tr.write(
        output / "recipe.json",
        {
            **shared,
            "format": "qwen4-matched-iq-recipe-v1",
            "report_sha256": pin,
            "projected_bytes": projected,
            "artifact_bytes": None,
            "development_filtered": True,
            "requires_independent_validation": True,
            "replacements": replacements,
            "framing_reserve_bytes": plan["fixed_bytes"]["framing_reserve"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "run", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(compare(**vars(args)))
