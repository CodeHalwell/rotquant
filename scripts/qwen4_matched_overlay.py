"""Attach selected RQQ1 expert pairs to an unchanged, verified Qwen4 IQ package.

The runtime needs only the IQ directory, the overlay directory and their pins.
The overlay duplicates expert storage. No bytes are subtracted for the IQ rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import load as load_tensors
from safetensors.torch import load_file, save_file

from scripts import qwen4_matched as matched
from scripts import qwen4_matched_ablation as comparison
from scripts import qwen4_matched_qat as study
from scripts import qwen4_source_df11 as transport
from scripts import qwen4_source_train as tr

FORMAT = "qwen4-sparse-rqq1-v1"
PAYLOAD = "frames.safetensors"
MAX_COUNT = len(study.LAYERS) * len(study.RANKS)


def _layout(arm, role):
    counts = (917, 1836) if arm == "balanced_fixed" else (864, 2048)
    return (*matched.DIMS[role][1:], 64, counts[tr.ROLES.index(role)])


def _pin(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _read(path, pin):
    if path.is_symlink() or not _pin(pin) or tr.sha(path) != pin:
        raise ValueError(f"Digest mismatch for {path.name}")
    return tr._read(path)


def _key(layer, expert, role):
    return f"{layer:02}.{expert:03}.{role}"


def _projection(frame, arm, role, digest):
    if frame.ndim != 1 or frame.dtype != torch.uint8:
        raise ValueError("Expected a packed uint8 vector")
    raw = frame.numpy().tobytes()
    if hashlib.sha256(raw).hexdigest() != digest or tr.qat._verify(raw) != _layout(arm, role):
        raise ValueError("Wrong projection checksum, shape or precision")
    return raw


def _evidence(run, pin, model):
    """Bind the development vetoes to their IQ and QAT measurements."""
    folder = run / "ablation"
    recipe = _read(folder / "recipe.json", pin)
    report = _read(folder / "report.json", recipe["report_sha256"])
    if (
        recipe["format"] != "qwen4-matched-iq-recipe-v1"
        or recipe["development_filtered"] is not True
        or recipe["requires_independent_validation"] is not True
        or report["format"] != "qwen4-matched-iq-ablation-v1"
        or report["raw_iq_without_gains"] is not True
        or report["selection_windows"] != [6, 8]
        or report["dev_windows"] != [0, 48]
        or any(
            item["source"] != tr.SOURCE
            or item["records"] != matched.stream.RECORDS
            or item["budget_bytes"] != matched.CAP
            for item in (recipe, report)
        )
        or [item["layer"] for item in report["layers"]] != list(study.LAYERS)
    ):
        raise ValueError("Expected a matched development recipe")
    expected, studies = [], {}
    for layer in report["layers"]:
        i = layer["layer"]
        name = f"layer{i:02}"
        row = tr._read(run / (name + ".json"))
        prior = _read(run / "qat" / name / "report.json", layer["qat_report_sha256"])
        ids = prior["expert_ids"]
        if (
            row["layer"] != model["layers"][i]
            or row["trace"] != layer["trace_sha256"]
            or layer["payload_sha256"]["iq"] != row["layer"]["sha256"]
            or layer["iq_expert_bytes"] * tr.EXPERTS != row["layer"]["payload"]
            or prior["format"] != "qwen4-matched-qat-v1"
            or prior["trace"]["sha256"] != row["trace"]
            or prior["trace"]["index"] != i
            or len(set(ids)) != len(study.RANKS)
            or len(ids) != len(study.RANKS)
            or prior["seed"] != [i * tr.EXPERTS + e for e in ids]
            or [r["expert"] for r in layer["selector"]] != ids
            or [r["slot"] for r in layer["selector"]] != list(range(len(ids)))
            or [r["dispatches"] for r in layer["selector"]] != prior["selection_counts"]
        ):
            raise ValueError("Unmatched IQ or QAT layer")
        studies[i] = prior
        for row in layer["selector"]:
            arm, j = row["selected"], row["slot"]
            if arm == "iq":
                continue
            if arm not in comparison.CANDIDATES:
                raise ValueError("Unknown expert candidate")
            score = layer["scores"]["selected"]["experts"][j]
            reference = prior["arms"][arm]["experts"][j]
            if (
                row["dispatches"] <= 0
                or not 0 <= row["nmse"][arm] < row["nmse"]["iq"]
                or score != layer["scores"][arm]["experts"][j]
                or score["id"] != reference["id"]
                or score["dispatches"] != reference["dispatches"]
                or not math.isclose(score["nmse"], reference["nmse"], rel_tol=1e-6)
            ):
                raise ValueError("Unsupported selection or mismatched QAT measurements")
        expected.extend(
            comparison._recommend(
                i,
                layer["selector"],
                layer["scores"],
                layer["rqq1_expert_bytes"],
                layer["iq_expert_bytes"],
                layer["payload_sha256"],
            )
        )
    if recipe["replacements"] != expected:
        raise ValueError("Recipe is inconsistent with the matched development comparison")
    return expected, studies


def _extract(run, item, prior):
    i, expert, j, arm = (item[k] for k in ("layer", "expert", "slot", "arm"))
    folder = run / "qat" / f"layer{i:02}"
    detail = prior["arms"][arm]
    metrics = _read(folder / (arm + "-fit.json"), detail["fit_sha256"])
    path = folder / (arm + ".safetensors")
    if (
        path.is_symlink()
        or detail["exact_reload"] is not True
        or detail["frame_sha256"] != item["frames_sha256"]
        or not math.isfinite(item["iq_dev_nmse"])
        or not 0 <= item["replacement_dev_nmse"] < item["iq_dev_nmse"]
        or len(metrics) != len(prior["expert_ids"])
    ):
        raise ValueError("Inconsistent selected frame receipt")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != item["frames_sha256"]:
        raise ValueError("QAT payload changed")
    frames = load_tensors(raw)
    selected, digests = {}, {}
    for role, label in zip(tr.ROLES, ("gate", "down"), strict=True):
        info = metrics[j][label]
        seed = i * tr.EXPERTS + expert
        if frames[role].shape != (len(metrics), info["bytes"]) or info["seed"] != (
            seed if label == "gate" else seed ^ 0x5EED5EED
        ):
            raise ValueError("Wrong expert identity or projection size")
        frame = frames[role][j]
        digests[role] = info["sha256"]
        _projection(frame, arm, role, digests[role])
        selected[_key(i, expert, role)] = frame.clone()
    if (
        set(frames) != set(tr.ROLES)
        or sum(f.numel() for f in selected.values()) != item["new_bytes"]
    ):
        raise ValueError("RQQ1 pair size changed")
    return selected, {"layer": i, "expert": expert, "arm": arm, "digests": digests}


@torch.no_grad()
def load(
    path: Path, pin: str, base_pin: str
) -> dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Load a pinned overlay for the caller's independently verified IQ manifest."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Unexpected overlay link")
    manifest = _read(path / "manifest.json", pin)
    entries = manifest["entries"]
    expected = {"manifest.json", PAYLOAD} if entries else {"manifest.json"}
    if (
        manifest["format"] != FORMAT
        or not _pin(base_pin)
        or manifest["base_manifest_sha256"] != base_pin
        or not _pin(manifest["recipe_sha256"])
        or type(manifest["base_bytes"]) is not int
        or manifest["base_bytes"] <= 0
        or manifest["base_bytes"] + tr._bytes(path) > matched.CAP
        or not isinstance(entries, list)
        or len(entries) > MAX_COUNT
        or {p.name for p in path.iterdir()} != expected
    ):
        raise ValueError("Unexpected overlay inventory, IQ base or budget")
    if not entries:
        if manifest["payload"] is not None:
            raise ValueError("Unexpected empty overlay payload")
        return {}
    tr._verified(path / PAYLOAD, manifest["payload"])
    data = load_file(path / PAYLOAD)
    weights = {}
    for entry in entries:
        i, expert, arm = (entry[k] for k in ("layer", "expert", "arm"))
        if (
            type(i) is not int
            or i not in study.LAYERS
            or type(expert) is not int
            or not 0 <= expert < tr.EXPERTS
            or arm not in comparison.CANDIDATES
            or expert in weights.get(i, {})
            or len(weights.get(i, {})) >= len(study.RANKS)
        ):
            raise ValueError("Unexpected or duplicate overlay expert")
        pair = []
        for role in tr.ROLES:
            key = _key(i, expert, role)
            if key not in data:
                raise ValueError("Missing overlay projection")
            raw = _projection(data.pop(key), arm, role, entry["digests"][role])
            pair.append(tr.qat.decode(raw, device="cpu"))
        weights.setdefault(i, {})[expert] = (pair[0], pair[1])
    if data:
        raise ValueError("Extra overlay projections")
    return weights


def pack(run: Path, recipe_pin: str, output: Path) -> dict:
    """Validate the entire IQ model and publish only after a successful reload."""
    run, output = Path(run), Path(output)
    if any(
        output.resolve().is_relative_to((run / key).resolve())
        for key in ("model", "qat", "traces", "ablation")
    ):
        raise ValueError("Use a new output directory outside the inputs")
    with transport._stage(output) as stage:
        source = tr._read(run / "model.json")
        base_pin = source["manifest_sha256"]
        model = matched.verify(run / "model", base_pin)
        size = tr._bytes(run / "model")
        if source["artifact_bytes"] != size or source["source"] != tr.SOURCE:
            raise ValueError("IQ base receipt does not match its package")
        replacements, studies = _evidence(run, recipe_pin, model)
        data, entries = {}, []
        for item in replacements:
            pair, entry = _extract(run, item, studies[item["layer"]])
            data.update(pair)
            entries.append(entry)
        payload = None
        if data:
            path = stage / PAYLOAD
            save_file(data, path)
            payload = {"bytes": path.stat().st_size, "sha256": tr.sha(path)}
        pin = tr.write(
            stage / "manifest.json",
            {
                "format": FORMAT,
                "base_manifest_sha256": base_pin,
                "base_bytes": size,
                "recipe_sha256": recipe_pin,
                "entries": entries,
                "payload": payload,
            },
        )
        load(stage, pin, base_pin)
        added = tr._bytes(stage)
    return {
        "format": FORMAT,
        "manifest_sha256": pin,
        "base_manifest_sha256": base_pin,
        "recipe_sha256": recipe_pin,
        "base_bytes": size,
        "overlay_bytes": added,
        "artifact_bytes": size + added,
        "replacements": len(entries),
        "quality_passed": None,
        "promoted": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--recipe-pin", required=True)
    cli.add_argument("--output", type=Path, required=True)
    print(json.dumps(pack(**vars(cli.parse_args())), indent=2))
