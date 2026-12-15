"""CPU tests for calibration-only Qwen4 routing reallocation."""

import hashlib
import json

import numpy as np
import pytest

from scripts import qwen4_routed_plan as rp
from scripts.qwen4_small_fit import FORMAT


def _stats():
    return [
        {"layer": i, "counts": [32] * 256, "mass": [0.5] * 256, "sensitivity": [0.5] * 256}
        for i in range(40)
    ]


@pytest.fixture
def receipts(tmp_path, monkeypatch):
    banks = tmp_path / "banks"
    banks.mkdir()
    bits = np.full((40, 256, 3), 2, dtype=np.int64)
    bits[:, :64] = 3
    bits[2, 100, 1] = 1
    layers, digest = [], hashlib.sha256()
    errors = np.tile([5, 3, 1, 0], (256, 3, 1)).tolist()
    for i, plan in enumerate(bits):
        record = {
            "layer": i,
            "sha256": str(i),
            "source_sha256": "source",
            "format": FORMAT,
            "losses": errors,
        }
        raw = json.dumps(record).encode()
        (banks / f"bank{i:02}.json").write_bytes(raw)
        digest.update(raw)
        layers.append({"plan": plan.tolist(), "bank": str(i)})
    recipe = {"layers": layers, "spec": {"prior": 0.36}, "source_sha256": "source"}
    raw = json.dumps(recipe).encode()
    (tmp_path / "under18").mkdir()
    (tmp_path / "under18/recipe.json").write_bytes(raw)
    monkeypatch.setattr(rp, "_RECIPE", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(rp, "_BANKS", digest.hexdigest())
    return tmp_path, bits


def _bytes(bits):
    return sum(int((bits == b).sum()) * cost for b, cost in rp.COST.items())


def test_routing_reallocates_without_labels_or_extra_bytes(receipts):
    root, base = receipts
    stats = _stats()
    stats[4]["sensitivity"][-1] *= 32
    plan = rp.make_plan(root, stats)
    assert plan.shape == base.shape and plan.dtype == np.int64 and plan.flags.c_contiguous
    assert np.all(plan[4, -1] > base[4, -1])
    assert np.array_equal(plan == 1, base == 1)
    assert _bytes(plan) == _bytes(base)
    assert np.array_equal(rp.make_plan(root, stats), plan)
    assert np.array_equal(rp.make_plan(root, stats, strength=0), base)


def test_raw_mass_is_not_counted_twice_and_sparse_effect_is_shrunk():
    stats = _stats()
    stats[0]["sensitivity"] = [0.0] * 256
    for key in ("mass", "counts", "sensitivity"):
        stats[1][key] = [0] * 256
    stats[2]["mass"][0] = stats[2]["sensitivity"][0] = 24
    stats[3]["sensitivity"][:2] = [3, 3]
    stats[3]["counts"][0] = 1
    routing = rp._routing(stats)
    assert np.all(routing[:3] == 0)
    assert 0 < routing[3, 0] < routing[3, 1] < 1


@pytest.mark.parametrize("reserve", [1, 131072, 60_000_000, 64 * 40 * 3 * 131072])
def test_reserves_round_up_with_proportional_layer_role_floors(receipts, reserve):
    root, base = receipts
    stats = _stats()
    stats[0]["sensitivity"][:128] = [50] * 128
    plan = rp.make_plan(root, stats, reserve_bytes=reserve)
    assert reserve <= _bytes(base) - _bytes(plan) < reserve + 131072
    assert np.array_equal(base == 1, plan == 1)
    per_group = np.maximum(plan - 2, 0).sum(axis=1)
    share = per_group.mean()
    assert per_group.min() >= np.floor(0.8 * share)
    assert per_group.max() <= np.ceil(1.2 * share)


def test_wrong_split_malformed_stats_and_impossible_budget(receipts):
    root, _ = receipts
    for key, invalid in (
        ("layer", 5),
        ("split", "test"),
        ("mass", [np.nan] * 256),
        ("counts", [1.2] * 256),
        ("sensitivity", [np.inf] * 256),
        ("sensitivity", [0] * 255),
    ):
        stats = _stats()
        stats[0][key] = invalid
        with pytest.raises(ValueError):
            rp.make_plan(root, stats)
    for opts in ({"reserve_bytes": -1}, {"reserve_bytes": 10**10}, {"strength": np.nan}):
        with pytest.raises(ValueError):
            rp.make_plan(root, _stats(), **opts)


def test_rejects_calibration_loss_tampering(receipts):
    root, _ = receipts
    (root / "banks/bank21.json").write_text("{}")
    with pytest.raises(ValueError, match="calibration bank"):
        rp.make_plan(root, _stats())
