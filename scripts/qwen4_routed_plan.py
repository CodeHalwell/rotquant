"""Reallocate the balanced 18 GB Qwen4 expert payload using teacher calibration only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.qwen4_small_allocate import COST, LAYERS, expected_error, read_banks

# The W6 body and mixed PLE table replaced only the auxiliary payloads.
# The balanced checkpoint's 40 expert plans came unchanged from under18.
_RECIPE = "936d55c374f3e167c6d5eebcef8c015d77bebd61c6828ccf7e08f56b5cf09c1b"
_BANKS = "cd7c3fa97bb76980b30c9e81b6cb767a90e23bbdda3a224c5084369fabb795f4"
_STEP = COST[3] - COST[2]
_EXPERTS = 256


def _baseline(receipts):
    raw = (receipts / "under18" / "recipe.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _RECIPE:
        raise ValueError("Unexpected balanced expert recipe")
    recipe = json.loads(raw)
    folder = receipts / "banks"
    # The bank's safetensors hash alone does not cover its JSON loss array.
    digest = hashlib.sha256()
    for layer in range(LAYERS):
        digest.update((folder / f"bank{layer:02}.json").read_bytes())
    if digest.hexdigest() != _BANKS:
        raise ValueError("Unexpected calibration bank statistics")
    records, losses = read_banks(folder, recipe["source_sha256"])
    if [r["sha256"] for r in records] != [r["bank"] for r in recipe["layers"]]:
        raise ValueError("Mixed calibration sources")
    bits = np.asarray([r["plan"] for r in recipe["layers"]], dtype=np.int64)
    return bits, expected_error(losses, recipe["spec"]["prior"])


def _values(stats, key):
    rows = []
    for record in stats:
        row = record.get(key)
        if hasattr(row, "detach"):
            row = row.detach().cpu().double().numpy()
        rows.append(row)
    array = np.asarray(rows, dtype=np.float64)
    if array.shape != (LAYERS, _EXPERTS) or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f"Invalid calibration {key}")
    if not np.isfinite(array.sum(axis=1)).all():
        raise ValueError(f"Non-finite layer total for {key}")
    return array


def _share(values):
    total = values.sum(axis=1, keepdims=True)
    return np.divide(values, total, out=np.zeros_like(values), where=total > 0)


def _routing(stats):
    """Bound the change in priority and shrink rare or low-probability routes."""
    if len(stats) != LAYERS or any(
        row.get("layer") != i or row.get("split", "calibration") != "calibration"
        for i, row in enumerate(stats)
    ):
        raise ValueError("Expected 40 ordered calibration layers")
    counts = _values(stats, "counts")
    mass = _values(stats, "mass")
    effect = _values(stats, "sensitivity")
    if (
        (counts != np.floor(counts)).any()
        or (mass > counts).any()
        or ((mass == 0) & (effect > 0)).any()
    ):
        raise ValueError("Inconsistent raw routing counts, mass or sensitivity")

    # The bank already weights projection errors by p². Compare each expert's
    # share of downstream logit perturbation to its share of p², avoiding a
    # second traffic factor. Zero downstream signal leaves a layer neutral.
    expected, observed = _share(mass), _share(effect)
    denominator = expected + observed
    contrast = np.divide(
        observed - expected, denominator, out=np.zeros_like(mass), where=denominator > 0
    )
    contrast[~effect.any(axis=1)] = 0
    # Sixteen average-weight calls give half confidence. One large call cannot
    # masquerade as many observations, nor can many negligible scores.
    calls = np.minimum(counts, expected * counts.sum(axis=1, keepdims=True))
    return contrast * (calls / (calls + 16))


def _quota(scores, original, slots):
    """Maximise benefit for equal-cost upgrades within layer/role guardrails."""
    total = int(original.sum())
    # Each group retains 80–120% of its proportional share, rounded outwards.
    denominator = 5 * total
    lower = 4 * slots * original // denominator
    upper = (6 * slots * original + denominator - 1) // denominator
    order = np.argsort(-scores, axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1)
    keep = rank < lower[..., None]
    movable = (rank >= lower[..., None]) & (rank < upper[..., None]) & (scores >= 0)
    candidates = np.flatnonzero(movable)
    priority = np.argsort(-scores.ravel()[candidates], kind="stable")
    remaining = slots - int(keep.sum())
    if not 0 <= remaining <= len(candidates):
        raise ValueError("Insufficient upgrades for the guarded allocation")
    keep.flat[candidates[priority[:remaining]]] = True
    return keep


def _assign(base, errors, routing, reserve_bytes, strength):
    # Preserve the original ternary location and the W2 floor elsewhere. The
    # remaining two precision increments cost the same number of bytes.
    original = np.maximum(base - 2, 0).sum(axis=1)
    slots = int(original.sum()) - (reserve_bytes + _STEP - 1) // _STEP
    if slots < 0:
        raise ValueError("Reserve exceeds the balanced W2 floor")
    if not reserve_bytes and (strength == 0 or not routing.any()):
        return base.copy()
    gain = -np.diff(errors[..., 1:], axis=-1) * (1 + strength * routing[..., None, None])
    # Fixed-point priorities and stable index tie-breaks make the same exported
    # statistics reproducible across CPU hosts. W3 must precede W4 for each row.
    score = np.rint(gain * 1e9).astype(np.int64)
    if (score[..., 0] < score[..., 1]).any() or (score < 0).any():
        raise ValueError("Expected diminishing W3 and W4 calibration gains")
    score[base == 1] = -1
    by_role = score.transpose(0, 2, 1, 3).reshape(LAYERS, 3, -1)
    keep = _quota(by_role, original, slots)
    upgrades = keep.reshape(LAYERS, 3, _EXPERTS, 2).sum(axis=-1)
    return np.minimum(base, 2) + upgrades.transpose(0, 2, 1)


def make_plan(
    receipts: Path, stats: list[dict], *, reserve_bytes: int = 0, strength: float = 0.6
) -> np.ndarray:
    """Return int64 [layer, expert, gate/up/down] codes for the W6 balanced model.

    Supply raw calibration totals per layer: counts, mass (sum of squared top-8
    probabilities), and sensitivity (weighted squared downstream router-logit
    effects). Any reserve is deducted from the original 10,597,122,048 expert
    payload bytes, rounding up to a whole W2–W3 or W3–W4 increment.
    """
    if type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ValueError("Expected a nonnegative integer reserve_bytes")
    if type(strength) not in (int, float) or not 0 <= strength <= 1:
        raise ValueError("Expected routing strength in [0, 1]")
    routing = _routing(stats)
    base, errors = _baseline(Path(receipts))
    return _assign(base, errors, routing, reserve_bytes, strength)
