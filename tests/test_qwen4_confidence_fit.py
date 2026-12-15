"""Regression checks for the training-only confidence calibration."""

import hashlib
import io
import json

import numpy as np
import pytest
import torch
from safetensors.numpy import save

from scripts import qwen4_confidence_fit as fit


def test_fit_preserves_input_directories(tmp_path):
    for args in ({"capture": tmp_path}, {"model": tmp_path, "bridge": tmp_path / "bridge"}):
        with pytest.raises(ValueError, match="separate"):
            fit.fit(None, None, tmp_path / "out", **args)
    assert not (tmp_path / "out").exists()


def test_training_selection_excludes_whole_documents():
    rows = [np.arange(start, start + 512, dtype="<u4") for start in (0, 1000, 115, 2000)]
    rows.append(np.full(511, 9999, dtype="<u4"))
    selected, kept = fit._select(rows, ["a", "a", "b", "c", "d"], 2)
    # Second row repeats a URL. Third repeats exactly 13 tokens from the first.
    np.testing.assert_array_equal(selected, [rows[0][:128], rows[3][:128]])
    np.testing.assert_array_equal(kept, np.concatenate([rows[i] for i in (1, 2, 4)]))
    with pytest.raises(ValueError, match="Insufficient"):
        fit._select(rows, ["a", "a", "b", "c", "d"], 3)


def test_stratified_draws_skip_pilot_rng_without_reading_pilot_logits(monkeypatch):
    monkeypatch.setattr(fit, "WIDTH", 4)
    seed, draws, vocab = 112, 8, 19
    rows = np.array([[1, 2, 3, 4]], dtype="<i8")
    logits = torch.arange(3 * vocab).view(3, -1).float() * 0.12
    stream = io.BytesIO(logits.numpy().tobytes())
    ((ids, lp),) = fit._draws(stream, rows, vocab, seed, draws)
    rng = np.random.default_rng(seed)
    rng.random((64, 3, draws))
    q = (np.arange(draws) + rng.random((3, draws))) / draws
    logp = logits.log_softmax(1)
    expected = torch.searchsorted(logp.exp().cumsum(1, dtype=torch.float64), torch.from_numpy(q))
    np.testing.assert_array_equal(ids[:, 0], rows[0, 1:])
    np.testing.assert_array_equal(ids[:, 1:], expected.numpy())
    np.testing.assert_array_equal(lp, logp.numpy()[np.arange(3)[:, None], ids])
    with pytest.raises(ValueError, match="Incomplete"):
        list(fit._draws(io.BytesIO(), rows, vocab, seed, draws))
    with pytest.raises(ValueError, match="Extra"):
        list(fit._draws(io.BytesIO(logits.numpy().tobytes() + b"x"), rows, vocab, seed, draws))


def test_replay_pins_training_draws_and_parent(tmp_path, monkeypatch):
    info = {"manifest_sha256": "parent", "tokenizer_sha256": fit.freq.TOKENIZER_SHA}
    (tmp_path / "identity.json").write_text(json.dumps(info))
    rows = np.array([[1, 2, 3, 4]], dtype="<i8")
    ids = np.array([[2, 3], [3, 4], [4, 5]], dtype=np.int32)
    lp = np.full_like(ids, -2, dtype=np.float32)
    raw = save({"tokens": rows, "ids": ids, "lp": lp})
    (tmp_path / "02.safetensors").write_bytes(raw)
    monkeypatch.setattr(fit, "CAPTURE_SHA", hashlib.sha256(raw).hexdigest())
    ((actual, _),) = fit._cached(tmp_path, rows, "parent")
    np.testing.assert_array_equal(actual, ids)
    with pytest.raises(ValueError, match="parent"):
        list(fit._cached(tmp_path, rows, "other"))
    with pytest.raises(ValueError, match="labels"):
        list(fit._cached(tmp_path, rows + 1, "parent"))
    monkeypatch.setattr(fit, "CAPTURE_SHA", "0" * 64)
    with pytest.raises(ValueError, match="training draws"):
        list(fit._cached(tmp_path, rows, "parent"))


def test_design_uses_complement_for_concentration_and_newline_mass():
    ids = np.arange(9, dtype=np.int32)[None, :]
    lp = np.linspace(-14, -1, 9, dtype=np.float32)[None, :]
    columns = {
        "bias": np.arange(9, dtype=np.float32) / 20,
        "upper": np.arange(9, dtype=np.float32),
        "newline": np.array([0, 0, 1, 1, 1, 0, 1, 1, 1], dtype=np.float32),
    }
    names = ["t", "upper", "L_upper", "P_upper", "C_upper", "newline_upper"]
    delta, offset = fit._design(ids, lp, columns, names, 2, 2)
    take = np.arange(1, 9, 2) + np.random.default_rng(642).integers(2)
    rest = np.setdiff1d(np.arange(1, 9), take)
    np.testing.assert_allclose(offset[0], -columns["bias"][take])
    expected = [
        lp[0, take] - lp[0, 0] + offset[0],
        take,
        take * np.maximum(lp[0, take], -10) * 0.1,
        take * np.exp(lp[0, take]),
        take * np.exp(lp[0, rest]).mean(),
        take * columns["newline"][rest].mean(),
    ]
    np.testing.assert_allclose(delta[0].T, expected, rtol=1e-6)


def test_sampled_gradient_includes_l2_penalty():
    rng = np.random.default_rng(5)
    delta = rng.normal(size=(32, 8, 4)).astype(np.float32)
    offset = rng.normal(size=(32, 8)).astype(np.float32)
    theta = rng.normal(size=4)
    args = delta, offset, 0.03
    _, gradient = fit._objective(theta, *args)
    step = 0.002
    numerical = [
        (fit._objective(theta + d, *args)[0] - fit._objective(theta - d, *args)[0]) / (2 * step)
        for d in np.eye(len(theta)) * step
    ]
    np.testing.assert_allclose(gradient, numerical, atol=4e-5)


def test_estimate_rejects_missing_or_invalid_batches(monkeypatch):
    monkeypatch.setattr(fit, "BATCH", 1)
    monkeypatch.setattr(fit, "WIDTH", 3)
    recipe = {
        "coefficient_names": ["upper"],
        "calibration_targets": 2,
        "draws_per_target": 2,
        "stratified_draws": 4,
        "l2": 0.00035,
        "iterations": 45,
    }
    columns = {
        "upper": np.array([0, 1], dtype=np.float32),
        "bias": np.zeros(2),
        "newline": np.zeros(2),
    }
    ids = np.array([[1, 0, 0, 0, 0]] * 2)
    lp = np.full_like(ids, -1, dtype=np.float32)
    beta = fit.estimate([(ids, lp)], columns, recipe)
    assert beta[0] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="Incomplete"):
        fit.estimate([], columns, recipe)
    for bad in ([(ids + 1, lp)], [(ids, lp * np.nan)], [(ids, lp)] * 2):
        with pytest.raises(ValueError, match="Invalid"):
            fit.estimate(bad, columns, recipe)
