"""Check the fitted profile, including what the packed output rows mean."""

import hashlib
import json

import numpy as np
import pytest
import torch

from scripts import qwen4_confidence as confidence
from scripts import qwen4_hybrid_teacher as replay


def test_pinned_profile():
    raw = confidence.FIT.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == confidence.FIT_SHA
    fit = json.loads(raw)
    assert fit["calibration_targets"] == 640 * 127
    assert len(set(fit["coefficient_names"])) == len(fit["coefficients"])
    assert np.isfinite(fit["coefficients"]).all()
    assert fit["ple_gain"] == 0.94


def test_features_and_projection(monkeypatch):
    monkeypatch.setattr(confidence.rec, "VOCAB", 5)
    monkeypatch.setattr(confidence.rec, "FIRST_SPECIAL", 4)
    counts = np.array([2, 1, 100, 0, 0])
    tokens = ["ĠHello", "there", "Ċ", "7", "Ċ"]
    coeff = {
        "t": 0.02,
        "spaceupper": 0.5,
        "L_unseen": 1.0,
        "P_digit": 0.75,
        "C_rare": -0.25,
        "newline_upper": 0.1,
    }
    head = confidence.project(counts, tokens, coeff)
    assert head.shape == (8, 5) and head.dtype == np.float32
    np.testing.assert_array_equal(head[0], confidence.rec.english_bias(counts))
    np.testing.assert_allclose(head[1], [1.02, 1.02, 1.02, 1.02, 1.0])
    np.testing.assert_allclose(
        head[2:],
        [
            [0.5, 0, 0, 0, 0],
            [0, 0, 0, 0.1, 0],
            [0, 0, 0, 0.75, 0],
            [-0.25, -0.25, 0, -0.25, 0],
            [0, 0, 1, 0, 0],
            # The tokenizer's newline marker Ċ is itself uppercase.
            [0.1, 0, 0.1, 0, 0],
        ],
    )
    for problem in ({"L_missing": 1}, {"unknown_lf": 1}, {"upper": np.nan}):
        with pytest.raises(ValueError):
            confidence.project(counts, tokens, problem)
    with pytest.raises(ValueError, match="frequency"):
        confidence.project(-counts, tokens, coeff)


def test_causal_and_independent_of_batch():
    generator = torch.Generator().manual_seed(125)
    logits = 12 * torch.randn(2, 3, 17, generator=generator)
    head = torch.randn(8, 17, generator=generator)
    actual = confidence.apply(logits, head)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, replay.output_logits(logits, head, "confidence-v1"))
    torch.testing.assert_close(actual[0, 1], confidence.apply(logits[0, 1], head))
    with pytest.raises(ValueError, match="shape"):
        confidence.apply(logits, head[:7])


def test_invalid_matrix_does_not_touch_existing_files(tmp_path):
    path = tmp_path / "checkpoint"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        confidence._rewrite(path, path, np.zeros((0, 0)), 1)
    with pytest.raises(ValueError, match="matrix"):
        confidence._rewrite(path, tmp_path / "new", np.zeros((1, 2)), 1)
    assert path.read_bytes() == b"original"
    assert not (tmp_path / "new").exists()
