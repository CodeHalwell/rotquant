"""Projection budgets, calibration isolation and the mixed-Qwen4 checkpoint."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import optimise_qwen4_small as small
from scripts import qwen4_hillclimb as sweep
from scripts import qwen4_small_allocate as alloc
from scripts.qwen4_small_aux import table_plan
from scripts.qwen4_small_fit import COST, calibration_rows, linear, sensitivity


def test_three_targets_share_one_fit_and_frozen_confirmation(tmp_path):
    steps = list(
        sweep.steps(tmp_path / "cache", tmp_path, tmp_path / "baseline", tmp_path / "extra.json")
    )
    modules = [cmd[0] for cmd in steps]
    assert modules.count("scripts.qwen4_small_fit") == 1
    assert modules.index("scripts.qwen4_small_allocate") < modules.index("scripts.qwen4_confirm")
    assert sorted(p["target"] for p in sweep.PLANS) == [
        15_000_000_000,
        18_000_000_000,
        20_750_000_000,
    ]
    for cmd, name, spec in zip(steps[-3:], sweep.NAMES, sweep.PLANS, strict=True):
        assert cmd[cmd.index("--output") + 1] == tmp_path / name
        assert cmd[cmd.index("--trial") + 1] == tmp_path / spec["name"]
        assert cmd[-1] == tmp_path / "extra.safetensors"


def cost(bits):
    return sum(int((bits == b).sum()) * n for b, n in COST.items())


def test_budget_enforced_including_ternary_floor_and_high_error():
    losses = np.broadcast_to(np.array([100.0, 20.0, 3.0, 1.0]), (40, 256, 3, 4)).copy()
    losses[3, 47, 2] *= 200
    floor = 40 * 256 * 3 * COST[1]
    assert (alloc.allocate(losses, floor) == 1).all()
    with pytest.raises(ValueError, match="floor"):
        alloc.allocate(losses, floor - 1)
    budget = 40 * 256 * 3 * COST[2] + 10_001
    plan = alloc.allocate(losses, budget)
    assert cost(plan) <= budget and plan[3, 47, 2] == 4
    assert np.array_equal(alloc.allocate(losses, budget), plan)
    assert alloc.allocate(losses, 40 * 256 * 3 * COST[4]).min() == 4
    losses[0, 3, 0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        alloc.allocate(losses, budget)


def test_role_independent_pages_are_emitted_in_expert_order():
    state = {
        k: torch.zeros(2)
        for k in ("router", "shared", "signs", "down_signs", "book1", "book2", "book3", "book4")
    }
    state.update({str(b): torch.arange(6).view(2, 3, 1) + 10 * b for b in COST})
    plan = np.array([[3, 2, 1], [2, 4, 3]])
    payload = alloc._select(state, plan)
    assert payload["codes"].tolist() == [30, 21, 12, 23, 44, 35]
    assert np.array_equal(payload["bits"], plan)


def test_weighted_selection_preserves_mass_and_unrouted_experts():
    x = torch.arange(20, dtype=torch.float).view(5, 4)
    ids = torch.tensor([[0, 1]] * 5)
    weights = torch.tensor([[0.1, 0.9], [0.2, 0.8], [0.4, 0.6], [0.7, 0.3], [0.6, 0.4]])
    rows, weight, mass = calibration_rows(x, ids, weights, 3, limit=2)
    torch.testing.assert_close(rows[0], x[[3, 4]])
    torch.testing.assert_close(rows[1], x[[0, 1]])
    torch.testing.assert_close(weight.sum(1), mass)
    torch.testing.assert_close(mass[:2], weights.square().sum(0))
    assert mass[2] == 0


def test_sensitivities_compare_one_projection_at_a_time():
    torch.manual_seed(8)
    x = torch.randn(3, 7, 10)
    mats = [torch.randn(3, 4, 10), torch.randn(3, 4, 10), torch.randn(3, 10, 4)]
    g = torch.nn.functional.silu(linear(x, mats[0]))
    u = linear(x, mats[1])
    ref = linear(g * u, mats[2])
    hidden = x, g, u, g * u, ref
    for i, w in enumerate(mats):
        assert sensitivity(mats, hidden, i, w).count_nonzero() == 0
        assert torch.allclose(sensitivity(mats, hidden, i, w * 0), ref.square().sum(-1))


def test_shard_choices_protect_largest_losses():
    probe = {
        "by_part": [
            {"part": i, "1": {"mse": 2 * i}, "2": {"mse": i}, "3": {"mse": 0.0}} for i in range(128)
        ]
    }
    assert table_plan(probe, 24, 4) == [1] * 24 + [2] * 100 + [3] * 4
    with pytest.raises(ValueError):
        table_plan(probe, 119, 11)


def test_replay_rejects_bad_manifest_and_preserves_staging_space(tmp_path: Path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        small.load_model(tmp_path, "0" * 64)
    layers = [{"bytes": 300_000_000}] * 40
    assert small.placement(layers, 15_400_000_000) == 10
    assert small.placement(layers, 40_000_000_000) == 40
    assert small.placement(layers, 11_000_000_000) == 0
