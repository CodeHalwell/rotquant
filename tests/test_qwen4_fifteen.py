"""CPU regressions for the budget, calibration, fit ordering and resume boundary."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import qwen4_fifteen as f


def _stats():
    return [
        {
            "split": "calibration",
            "layer": i,
            "mass": [5.0] * 256,
            "counts": [80] * 256,
            "sensitivity": [5.0] * 256,
        }
        for i in range(40)
    ]


def _errors():
    return np.tile([5.0, 3.8, 2.0, 1.0], (40, 256, 3, 1))


def test_traffic_adjustment_compares_shares_and_accounts_for_router_sensitivity():
    rows = _stats()
    before = np.full((40, 256), 2.0)
    losses = _errors()
    np.testing.assert_allclose(f._weighted(losses, before, rows), losses)
    rows[1]["mass"][0] = rows[1]["sensitivity"][0] = 40.0
    rows[2]["sensitivity"][1] = 80.0
    trial = f._weighted(losses, before, rows)
    assert np.all(trial[1, 0] > trial[1, 1])
    assert np.all(trial[2, 1] > trial[2, 0])
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="calibration"):
        f._weighted(losses, before, rows)


def test_plan_charges_every_component_and_each_precision():
    meta = {
        "body": {"artifact_bytes": 2_062_201_276},
        "table": {"artifact_bytes": 4_525_190_400},
        "route_residual": {"bytes": 1_659_048},
    }
    losses = _errors() * np.random.default_rng(1).lognormal(size=(40, 256, 1, 1))
    plan, counts, budget = f._plan(losses, meta, 13_305_274)
    assert plan.shape == (40, 256, 3)
    assert set(np.unique(plan)) == {1, 2, 3, 4}
    assert all(sum(row) == 10_240 for row in counts.values())
    assert budget == 8_077_368_898
    assert 0 <= budget - f.COST[plan].sum() < 49_152
    meta["body"]["artifact_bytes"] += 3_000_000_000
    with pytest.raises(ValueError, match="floor"):
        f._plan(losses, meta, 13_305_274)


def test_reference_requires_20_training_windows_and_verified_routing(tmp_path, monkeypatch):
    folder = tmp_path
    training = f.write(folder / "training.json", [{"split": "calibration"}] * 20)
    monkeypatch.setattr(f, "TRAINING", training)
    stats = _stats()
    info = {
        "training_sha256": training,
        "source_sha256": f.SOURCE,
        "fit_sha256": f.write(folder / "routing.json", stats),
    }
    pin = f.write(folder / "reference.json", info)
    assert f._reference(folder, pin) == stats
    with pytest.raises(ValueError, match="Checksum"):
        f._reference(folder, "f" * 64)
    (folder / "routing.json").write_text("[]")
    with pytest.raises(ValueError, match="Checksum"):
        f._reference(folder, pin)


def test_down_recovery_uses_fitted_gate_up_and_original_target(monkeypatch):
    x = torch.ones(2, 1, 1)
    matrices = [x * n for n in (2.0, 3.0, 4.0)]
    bits = np.array([[1, 2, 3], [4, 1, 2]])
    seen = []

    def project(w, signs, books, old, new):
        np.testing.assert_array_equal(old, new)
        return None, [torch.tensor([b]) for b in new], w

    def recover(pages, dense, inputs, target, weight, ridge):
        assert ridge == 3.0
        seen.append((inputs, target))
        return pages, dense + 1

    monkeypatch.setattr(f.route, "_project", project)
    monkeypatch.setattr(f.route, "recover", recover)
    packed = f._batch(matrices, [None, None], {}, bits, x, None)
    assert packed.tolist() == [1, 2, 3, 4, 1, 2]
    torch.testing.assert_close(seen[2][0], f.silu(x * 3) * 4)
    torch.testing.assert_close(seen[2][1], f.silu(x * 2) * 3 * 4)


def test_interrupted_commit_is_repeatable_and_detects_corruption(tmp_path, monkeypatch):
    fit, model = tmp_path / "fit", tmp_path / "model"
    fit.mkdir()
    model.mkdir()
    bits = np.array([[2, 3, 1]])
    path = model / "layer02.safetensors"
    data = {"x": torch.arange(4)}
    layer = f._atomic(path, data)
    assert layer == f._atomic(path, data)
    with pytest.raises(ValueError, match="Conflicting"):
        f._atomic(path, {"x": torch.arange(5)})
    monkeypatch.setattr(f, "OVERHEAD", layer["bytes"] - int(f.COST[bits].sum()))
    response = fit / "response02.safetensors"
    record = {"layer": layer, "residual": f._atomic(response, data), "spec_sha256": "p"}
    f._atomic(fit / "step02.json", record)
    assert f._resume(tmp_path, 2, "p", bits) == record
    with pytest.raises(ValueError, match="step"):
        f._resume(tmp_path, 2, "q", bits)
    response.write_bytes(b"!" * response.stat().st_size)
    with pytest.raises(ValueError, match="residual"):
        f._resume(tmp_path, 2, "p", bits)


def test_seal_checks_actual_total_and_installs_rank_nine(tmp_path, monkeypatch):
    prior, table, trial = tmp_path / "prior", tmp_path / "table", tmp_path / "trial"
    for folder in (prior / "body", table, trial / "model", trial / "fit"):
        folder.mkdir(parents=True)
    (prior / "tokenizer.json").write_bytes(b"tokenizer")
    (prior / "body/body.safetensors").write_bytes(b"body")
    (table / "rows").write_bytes(b"table")
    monkeypatch.setattr(f.small.prep, "TOKENIZER", f.sha(prior / "tokenizer.json"))
    steps = []
    factors = {
        "coefficients": torch.ones(256, 9, dtype=torch.float16),
        "basis": torch.ones(9, 2048, dtype=torch.float16),
    }
    for i in range(40):
        layer = trial / "model" / f"layer{i:02}.safetensors"
        response = trial / "fit" / f"response{i:02}.safetensors"
        steps.append(
            {
                "layer": f._atomic(layer, {"x": torch.tensor(i)}),
                "residual": f._atomic(response, factors),
            }
        )
    meta = {
        "model": f.small.MODEL,
        "revision": f.small.REVISION,
        "format": f.small.RESIDUAL_FORMAT,
        "source_sha256": f.SOURCE,
        "body": {"artifact_bytes": 4},
        "table": {"artifact_bytes": 5},
        "spec": {"target": f.LIMIT},
        "counts": {},
        "route_residual": {"bytes": 1_659_048},
    }
    plan = np.zeros((40, 1, 3), dtype=int)
    args = (trial, prior, table, meta, plan, steps, {"strength": 1.0}, "p")
    lock = f._seal(*args)
    assert lock == f._seal(*args)
    root = trial / "model"
    assert (root / "body/body.safetensors").samefile(prior / "body/body.safetensors")
    assert lock["artifact_bytes"] == sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    assert f.read(trial / "recipe.json", lock["recipe_sha256"])["layers"][1]["plan"] == [[0, 0, 0]]
    exported = f.small._check_model(root, lock["manifest_sha256"])
    branches = [SimpleNamespace(device="cpu", experts=None) for _ in range(40)]
    f.patch.install(root, branches, exported["route_residual"])
    assert all(b.experts.basis.shape == (9, 2048) for b in branches)
    monkeypatch.setattr(f, "LIMIT", lock["artifact_bytes"] - 1)
    with pytest.raises(ValueError, match="budget"):
        f._seal(*args)
