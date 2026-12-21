"""Fold a depth-dependent Qwen4 expert gain profile in a single FP16 rounding.

The two inputs are the original direct model directory and its gain-only
recovery run (the parent of model/ and layerNN.json). The latter's proposed
gains must reproduce every recovered frame from the direct model.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rotquant import qwen4_gain as gain
from scripts import qwen4_source_df11 as transport
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

BANDS = (0, 10, 30)


def _profile(values):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 4
        or any(type(x) not in (float, int) or not math.isfinite(x) for x in values)
    ):
        raise ValueError("Expected [strength, early, middle, late] with finite values")
    if values[0] < 0 or min(values[1:]) <= 0:
        raise ValueError("Expected nonnegative strength and positive depth multipliers")
    return [float(x) for x in values]


def _apply(values, strength, multipliers):
    out = multipliers * (1 + strength * (values - 1))
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite Qwen4 coefficients")
    return out.clamp(0.5, 2.0)


def _multipliers(early, middle, late):
    return torch.tensor([early] * 10 + [middle] * 20 + [late] * 10, dtype=torch.float32)


def coefficients(gains, profile):
    """Return the gains to apply to the *original* down projections."""
    strength, early, middle, late = _profile(profile)
    if (
        not isinstance(gains, torch.Tensor)
        or gains.shape != (40, tr.EXPERTS)
        or not gains.is_floating_point()
        or not ((gains >= 0.5) & (gains <= 2)).all()
    ):
        raise ValueError("Invalid Qwen4 gain matrix")
    values = gains.detach().to(device="cpu", dtype=torch.float32)
    return _apply(values, strength, _multipliers(early, middle, late)[:, None])


def _fold(frames, factors):
    if frames.dtype != torch.uint8 or frames.ndim != 2 or len(frames) != tr.EXPERTS:
        raise ValueError("Expected a complete packed down projection")
    return tr._stack(
        [
            gain.fold(row.tobytes(), g)
            for row, g in zip(frames.numpy(), factors.tolist(), strict=True)
        ],
        frames.shape[1],
    )


def _receipts(base, base_pin, recovery, recovery_pin):
    if any(p.is_symlink() for p in (base, recovery, recovery / "model")):
        raise ValueError("Unexpected linked model or recovery")
    original = tr.verify(base, base_pin)
    fitted = tr.verify(recovery / "model", recovery_pin)
    recipe = fitted.get("recovery", {})
    if (
        "recovery" in original
        or "gain_profile" in original
        or recipe.get("format") != "qwen4-source-recovery-v1"
        or recipe.get("manifest_sha256") != base_pin
        or recipe.get("source_sha256") != tr.SOURCE
        or recipe.get("records_sha256") != stream.RECORDS
        or recipe.get("refit") is not False
        or recipe.get("steps") is not None
        or {k: v for k, v in fitted.items() if k not in ("layers", "recovery")}
        != {k: v for k, v in original.items() if k != "layers"}
    ):
        raise ValueError("Expected a matching gain-only recovery of the pinned direct model")
    return original, fitted


def _check_coverage(info, calibration, windows):
    # Older runs contain only the gains. Never infer exposure from a unit gain.
    if "fit_routes_sha256" not in calibration and "gain_route_counts" not in info:
        return
    counts = info.get("gain_route_counts")
    if (
        type(windows) is not int
        or windows not in (6, 22)
        or not isinstance(counts, list)
        or len(counts) != tr.EXPERTS
        or any(type(c) is not int or not 0 <= c <= 128 * windows for c in counts)
        or sum(counts) != 128 * windows * 8
        or type(calibration.get("unseen_experts")) is not int
        or counts.count(0) != calibration["unseen_experts"]
        or tr.budgeter._digest(counts) != calibration.get("fit_routes_sha256")
    ):
        raise ValueError("Invalid fit route counts")


def _validated_layer(base, recovery, fitted, i):
    name = f"layer{i:02}"
    receipt = recovery / (name + ".json")
    if receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size > 1 << 20:
        raise ValueError("Unexpected gain receipt")
    info = tr._read(receipt)
    row = fitted["layers"][i]
    proposed = info.get("proposed_gains")
    calibration = row.get("gain_calibration", {})
    _check_coverage(info, calibration, fitted["recovery"].get("fit_windows"))
    if (
        info.get("config") != fitted["recovery"]
        or {
            k: v
            for k, v in info.items()
            if k not in ("config", "proposed_gains", "gain_route_counts")
        }
        != row
        or row.get("gain_calibration", {}).get("accepted") is not True
        or not isinstance(proposed, list)
        or len(proposed) != tr.EXPERTS
        or any(type(v) not in (float, int) or not 0.5 <= v <= 2 for v in proposed)
    ):
        raise ValueError(f"Invalid or unaccepted proposed gains in {name}")
    values = torch.tensor(proposed, dtype=torch.float32)
    if values.tolist() != proposed:
        raise ValueError("Expected the original FP32 gain values")
    path = name + ".safetensors"
    raw = load_file(base / path)
    corrected = load_file(recovery / "model" / path)
    if set(corrected) != set(raw) or set(raw) != set(tr.PROTECTED + tr.ROLES):
        raise ValueError("Incomplete packed layer")
    for key in (*tr.PROTECTED, "gate_up"):
        a, b = raw[key], corrected[key]
        expected = torch.uint8 if key == "gate_up" else torch.bfloat16
        if (
            a.dtype != expected
            or b.dtype != expected
            or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        ):
            raise ValueError("Changed protected or gate/up weights")
    if corrected["down"].dtype != torch.uint8 or not torch.equal(
        _fold(raw["down"], values), corrected["down"]
    ):
        raise ValueError(f"Gains do not reproduce the recovered down frames in {name}")
    return values, raw


def validated_gains(base, base_pin, recovery, recovery_pin):
    """Authenticate the proposed gains by replaying every original down frame."""
    base, recovery = Path(base), Path(recovery)
    _, fitted = _receipts(base, base_pin, recovery, recovery_pin)
    return torch.stack([_validated_layer(base, recovery, fitted, i)[0] for i in range(40)])


def export(base, base_pin, recovery, recovery_pin, profile, output, *, selection=None):
    """Reconstruct from the pinned direct model and publish only after a complete reload check."""
    base, recovery, output = Path(base), Path(recovery), Path(output)
    profile = _profile(profile)
    if selection is not None:
        from scripts import qwen4_gain_search

        summary, digest = selection
        selected = qwen4_gain_search.read_selection(summary, digest)
        if (
            selected["base"] != base_pin
            or selected["recovery"] != recovery_pin
            or selected["scores"][selected["selected"]]["profile"] != profile
        ):
            raise ValueError("Selection does not match requested inputs and profile")
    if any(output.resolve().is_relative_to(p.resolve()) for p in (base, recovery)):
        raise ValueError("Choose a new output outside both inputs")
    multipliers = _multipliers(*profile[1:])
    with transport._stage(output) as stage:
        original, fitted = _receipts(base, base_pin, recovery, recovery_pin)
        model = stage / "model"
        model.mkdir()
        layers, proposed, applied = [], [], []
        for i, source in enumerate(original["layers"]):
            values, raw = _validated_layer(base, recovery, fitted, i)
            factors = _apply(values, profile[0], multipliers[i])
            proposed.append(values.tolist())
            applied.append(factors.tolist())
            down = _fold(raw["down"], factors)
            path = model / f"layer{i:02}.safetensors"
            save_file({**raw, "down": down}, path)
            if path.stat().st_size != source["bytes"]:
                raise ValueError("Updated layer has a different byte count")
            # The original pair-selection and gain-calibration scores belong
            # to earlier weights. Carry only invariant architecture facts.
            layers.append(
                {
                    "index": i,
                    "experts": tr.EXPERTS,
                    "nonzero_rotations": source["nonzero_rotations"],
                    "gain_applied": not torch.equal(down, raw["down"]),
                    "sha256": tr.sha(path),
                    "bytes": source["bytes"],
                }
            )
            del raw, down
        for name in ("body", "ple"):
            shutil.copytree(base / name, model / name)
        shutil.copyfile(base / "tokenizer.json", model / "tokenizer.json")
        provenance = {
            "format": "qwen4-gain-profile-v1",
            "parent": base_pin,
            "recovery_manifest_sha256": recovery_pin,
            "profile": profile,
            "band_starts": list(BANDS),
            "proposed_sha256": tr.budgeter._digest(proposed),
            "coefficients_sha256": tr.budgeter._digest(applied),
            "applied": any(row["gain_applied"] for row in layers),
        }
        if selection is not None:
            provenance["search_sha256"] = digest
            provenance["selected"] = selected["selected"]
        manifest = {**original, "gain_profile": provenance, "layers": layers}
        pin = tr.write(model / "manifest.json", manifest)
        tr.verify(model, pin)
        result = {
            **provenance,
            "format": "qwen4-gain-export-v1",
            "model": "model",
            "manifest_sha256": pin,
            "artifact_bytes": tr._bytes(model),
            "budget": original["budget"],
            "quality_passed": None,
            "promoted": False,
        }
        tr.write(stage / "export.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "recovery", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("base-pin", "recovery-pin"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--profile", type=float, nargs=4, required=True)
    print(json.dumps(export(**vars(parser.parse_args()))))
