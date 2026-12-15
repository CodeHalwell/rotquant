"""Join the selected Qwen4 run, post-score controls and calibration coverage offline."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from scripts import qwen4_route_report as report
from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_route_fit import NAMES, RIDGE, read
from scripts.qwen4_route_probe import ROWS
from scripts.qwen4_route_teacher import TRAIN, WIDTH


def coverage(counts, ids, scores):
    """Use the source probabilities, before any quantisation changes assignments."""
    if counts.ndim != 2 or ids.shape != scores.shape or counts.shape[0] != len(ids):
        raise ValueError("Inconsistent calibration coverage")
    seen = counts.gather(1, ids.flatten(1)).view_as(ids)
    mass = scores.double()
    if not torch.allclose(mass.sum(-1), torch.ones_like(mass[..., 0])):
        raise ValueError("Expected normalised source routing")
    return {
        "choices": ids.numel(),
        "unseen_choices": int((seen == 0).sum()),
        "unseen_probability_percent": 100 * mass[seen == 0].sum().item() / mass.sum().item(),
        "under_16_probability_percent": 100 * mass[seen < 16].sum().item() / mass.sum().item(),
    }


def traffic(root, reference):
    meta = read(root / "reference.json")
    stats = read(root / "routing.json", meta["fit_sha256"])
    counts = torch.tensor([row["counts"] for row in stats], dtype=torch.long)
    if counts.shape != (40, 256) or (counts.sum(1) != TRAIN * WIDTH * 8).any():
        raise ValueError("Expected all expert counts from 20 calibration windows")
    summary = {
        "observed_experts": int((counts > 0).sum()),
        "unobserved_experts": int((counts == 0).sum()),
        "calibration_calls": int(counts.sum()),
        "calls_after_cap": int(counts.clamp(max=64).sum()),
    }
    for key, bounds in report.SPLITS.items():
        subset = report._slice(reference, *bounds)
        summary[key] = coverage(counts, subset["ids"], subset["scores"])
    return summary


def recovery(checkpoints, comparison):
    fit = checkpoints / "fit"
    spec = read(fit / "spec.json")
    steps = [read(fit / f"step{i:02}.json") for i in range(40)]
    errors = [s["calibration_sse"] for s in steps]
    sums = {name: math.fsum(e[name] for e in errors) for name in ("routed", *RIDGE, "power")}
    plans = {}
    for name in NAMES:
        folder = checkpoints / name
        lock = read(folder / "lock.json")
        if lock["manifest_sha256"] != comparison["trials"][name]["manifest_sha256"]:
            raise ValueError("Scores are for a different model")
        recipe = read(folder / "recipe.json", lock["recipe_sha256"])
        if [r["sha256"] for r in recipe["layers"]] != [s["layers"][name]["sha256"] for s in steps]:
            raise ValueError("Layer digest mismatch")
        plans[name] = np.array([layer["plan"] for layer in recipe["layers"]], dtype="<i8")
    old, new = plans["baseline"], plans["routed"]
    if any(not np.array_equal(new, plans[name]) for name in RIDGE):
        raise ValueError("Recovery must preserve the precision plan")
    if hashlib.sha256(new.tobytes()).hexdigest() != spec["plan"]:
        raise ValueError("Routing plan changed")
    return {
        **spec,
        "transitions_ternary_w2_w3_w4": np.bincount((old * 5 + new).ravel(), minlength=25)
        .reshape(5, 5)[1:, 1:]
        .tolist(),
        "calibration_weighted_sse": sums,
        "calibration_sse_reduction_percent": {
            name: 100 * (1 - sums[name] / sums["routed"]) for name in RIDGE
        },
    }


def _control(control, normal, teacher):
    loss = torch.tensor(control["nll"], dtype=torch.double)
    if loss.shape != teacher.shape or not loss.isfinite().all() or loss.min() < 0:
        raise ValueError("Invalid control losses")
    delta = loss - teacher
    return {
        "excess_nats": delta.sum().item(),
        "change_from_normal_nats": (loss - normal).sum().item(),
        "confident_spikes": int(((teacher < 0.5) & (delta > 2)).sum()),
    }


def _controls(files, row, index, reference, scores):
    teacher = reference["nll"][index].double()
    normal = scores["nll"][index].double()
    result = {}
    for file in files:
        record = file["rows"][str(row)]
        if (
            record["index"] != index
            or record["target_ids"] != reference["input_ids"][index, 1:].tolist()
        ):
            raise ValueError("Incorrect control document")
        trial = torch.tensor(record["controls"]["normal"]["nll"], dtype=torch.double)
        if not torch.allclose(normal, trial, rtol=1e-5, atol=5e-5):
            raise ValueError("Normal replay mismatch")
        for key, values in record["controls"].items():
            result[key] = _control(values, normal, teacher)
    return result


def interventions(root, reference, comparison, selected):
    results = {}
    for name in comparison["trials"]:
        folder = root / name
        evidence = comparison["trials"][name]
        receipt = read(folder / "report.json", evidence["report_sha256"])
        hashes = selected["trials"][name]
        if any(
            hashes[k] != receipt[k] for k in ("lock_sha256", "validation_sha256", "artifact_bytes")
        ):
            raise ValueError("Validation and test trials differ")
        if sha(folder / "validation.json") != hashes["validation_sha256"]:
            raise ValueError("Validation scores changed")
        trial = report._scores(
            folder / "scores.safetensors", evidence["scores_sha256"], reference["input_ids"]
        )
        files = [read(folder / "probe.json")]
        if name in {"baseline", selected["selected"]}:
            body = read(folder / "body.json")
            if body["scores_sha256"] != receipt["scores_sha256"]:
                raise ValueError("Body control mismatch")
            files.append(body)
        results[name] = {
            **{
                k: receipt[k]
                for k in (
                    "parity",
                    "offloaded_layers",
                    "offloaded_bytes",
                    "device",
                    "torch",
                    "cuda",
                )
            },
            "documents": {
                str(row): _controls(
                    files, row, comparison["old24"]["rows"].index(row), reference, trial
                )
                for row in ROWS
            },
        }
    return results


def _confirm(root, decision, name, key, pin, spec, best):
    folder = root / name
    lock = read(folder / "lock.json", pin)
    meta = read(folder / "model/manifest.json", lock["manifest_sha256"])
    if meta[key] != spec or lock["artifact_bytes"] > report.LIMIT_BYTES:
        raise ValueError("Correction was not deployed as validated")
    val = folder / "validation.json"
    from scripts.qwen4_route_select import _ppl

    ppl = _ppl(read(val)["nll"])
    if not math.isclose(ppl, best["ppl"], rel_tol=1e-5):
        raise ValueError("Recovery validation replay differs")
    decision["final"] = name
    decision["trials"][name] = {
        "ppl": ppl,
        "validation_sha256": sha(val),
        "lock_sha256": pin,
        "artifact_bytes": lock["artifact_bytes"],
    }


def _ple_followup(root, decision, screen, names):
    from scripts.qwen4_ple_screen import FILE, GRID

    data = read(screen)
    parent = decision["selected"]
    spec = data["spec"]
    trials = data["validation"]
    parent_row = decision["trials"][parent]
    if spec["parent"] != parent or spec["parent_lock"] != parent_row["lock_sha256"]:
        raise ValueError("N-gram parent differs from validation selection")
    if [v["method"] for v in trials] != ["unchanged", *GRID]:
        raise ValueError("Incomplete n-gram grid")
    if not math.isclose(parent_row["ppl"], trials[0]["ppl"], rel_tol=1e-5):
        raise ValueError("N-gram validation parent changed")
    incumbent = decision["trials"][decision["final"]]["ppl"]
    if not math.isclose(incumbent, data["incumbent_ppl"], rel_tol=1e-5):
        raise ValueError("Wrong validation incumbent")
    best = min(trials, key=lambda r: r["ppl"])
    use = best["method"] != "unchanged" and best["ppl"] < data["incumbent_ppl"]
    if best["method"] != spec["method"] or use != bool(data["lock_sha256"]):
        raise ValueError("N-gram selection mismatch")
    decision["table_screen"] = data
    if not use:
        return names
    if sha(screen.parent / FILE) != spec["sha256"]:
        raise ValueError("N-gram correction file changed")
    _confirm(root, decision, "recovered_table", "ple_recovery", data["lock_sha256"], spec, best)
    return (*names, "recovered_table")


def _followup(root, decision, screen):
    from scripts.qwen4_route_patch import FILE

    data = read(screen)
    parent = decision["selected"]
    spec = data["spec"]
    pin = data["lock_sha256"]
    trials = data["validation"]
    parent_row = decision["trials"][parent]
    if spec["parent"] != parent or spec["parent_lock"] != parent_row["lock_sha256"]:
        raise ValueError("Correction parent differs from validation winner")
    if sha(screen.parent / FILE) != spec["sha256"] or len(data["layer_sse"]) != 40:
        raise ValueError("Incomplete residual correction")
    if [v["strength"] for v in trials] != [0, 0.5, 1]:
        raise ValueError("Incomplete validation grid")
    best = min(trials, key=lambda r: r["ppl"])
    if not math.isclose(trials[0]["ppl"], parent_row["ppl"], rel_tol=1e-5):
        raise ValueError("Parent replay differed")
    use = bool(best["strength"]) and best["ppl"] < parent_row["ppl"]
    if best["strength"] != spec["strength"] or use != bool(pin):
        raise ValueError("Residual validation selection changed")
    decision["residual"] = data
    decision["final"] = parent
    if not use:
        return NAMES
    _confirm(root, decision, "corrected", "route_residual", pin, spec, best)
    return (*NAMES, "corrected")


def _joint(root, decision, screen, names):
    from scripts.qwen4_ple_screen import FILE

    data = read(screen)
    spec = data["spec"]
    trials = data["validation"]
    if (
        decision["final"] != "corrected"
        or spec["parent_lock"] != decision["trials"]["corrected"]["lock_sha256"]
    ):
        raise ValueError("Wrong rank-nine parent")
    if (
        [v["method"] for v in trials] != ["unchanged", "heads"]
        or spec["bits"] != 7
        or sha(screen.parent / FILE) != spec["sha256"]
    ):
        raise ValueError("Invalid joint calibration data")
    incumbent = decision["trials"]["corrected"]["ppl"]
    if not math.isclose(incumbent, trials[0]["ppl"], rel_tol=1e-5):
        raise ValueError("Incorrect joint replay")
    use = trials[1]["ppl"] < min(incumbent, trials[0]["ppl"])
    if use != bool(data["lock_sha256"]):
        raise ValueError("Wrong joint selection")
    decision["joint_screen"] = data
    if not use:
        return names
    _confirm(root, decision, "joint", "ple_recovery", data["lock_sha256"], spec, trials[1])
    return (*names, "joint")


def assemble(root, checkpoints, selection, screen=None, table_screen=None, joint_screen=None):
    decision = read(selection)
    if (
        set(decision["trials"]) != set(NAMES)
        or min(NAMES, key=lambda k: decision["trials"][k]["ppl"]) != decision["selected"]
    ):
        raise ValueError("Inconsistent validation selection")
    trials = _followup(root, decision, screen) if screen is not None else NAMES
    if table_screen is not None:
        if screen is None:
            raise ValueError("Need the earlier rank-nine screen")
        trials = _ple_followup(root, decision, table_screen, trials)
    if joint_screen is not None:
        trials = _joint(root, decision, joint_screen, trials)
    result = report.compare(root, trials)
    _, tokens = report._windows(root / "records.json", result["reference"]["records_sha256"])
    source = report._scores(
        root / "reference.safetensors", result["reference"]["scores_sha256"], tokens
    )
    result.update(
        selection=decision,
        coverage=traffic(root, source),
        allocation=recovery(checkpoints, result),
        controls=interventions(root, source, result, decision),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "checkpoints", "selection", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--table-screen", type=Path)
    parser.add_argument("--joint-screen", type=Path)
    args = parser.parse_args()
    print(
        write(
            args.output,
            assemble(
                args.root,
                args.checkpoints,
                args.selection,
                args.screen,
                args.table_screen,
                args.joint_screen,
            ),
        )
    )
