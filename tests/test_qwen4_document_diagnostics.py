"""Local checks for predictor alignment, support matching and loss accounting."""

import numpy as np
import pytest

from scripts import qwen4_document_diagnostics as d


def test_history_counts_exact_prefixes_including_overlapping_matches():
    lengths, distances = d._history(np.array([3, 1, 3, 1, 3, 3, 3, 5]))
    assert lengths.tolist() == [0, 1, 2, 3, 1, 2, 0]
    assert distances.tolist() == [0, 2, 2, 2, 1, 1, 0]
    assert d._history(np.array([3, 1]))[0].tolist() == [0]


def test_router_alignment_skips_last_decision_of_each_document():
    ids = np.arange(8, dtype=np.int64) + np.arange(6)[None, :, None] * 8
    data = {
        "input_ids": np.zeros((2, 3)),
        "ids": np.tile(ids, (40, 1, 1)),
        "scores": np.full((40, 6, 8), 0.125, dtype=np.float32),
    }
    routed, scores = d._route_inputs(data)
    assert routed.shape == scores.shape == (40, 2, 2, 8)
    assert routed[0, :, :, 0].tolist() == [[0, 8], [24, 32]]
    data["ids"][0, 0, 1] = 0
    with pytest.raises(ValueError, match="router trace"):
        d._route_inputs(data)


def test_support_matching_uses_weights_and_preserves_top1():
    ids = np.array([[4, 5, 6], [1, 2, 3]])
    p = np.array([[0.5, 0.3, 0.2], [0.7, 0.2, 0.1]])
    choices = np.array([[5, 4, 6], [1, 7, 2]])
    q = np.array([[0.5, 0.3, 0.2], [0.5, 0.4, 0.1]])
    result = d._routing((ids, p), (choices, q))
    assert result["top1"].tolist() == [False, True]
    np.testing.assert_allclose(result["overlap"], [1, 2 / 3])
    np.testing.assert_allclose(result["retained_mass"], [1, 0.9])
    np.testing.assert_allclose(result["tv"], [0.2, 0.4])
    np.testing.assert_allclose(result["trial_peak"], [0.5, 0.5])


def test_lag_sign_and_document_centering_exclude_boundary_tokens():
    tv = np.array([[1.0, 3.0, 2.0, -1000.0], [20.0, 19.0, 30.0, 55.0]])
    losses = np.array([[-40.0, 101.0, 103.0, 102.0], [130.0, -80.0, -81.0, -70.0]])
    assert d._lag(tv, losses, -1) == 1
    assert d._lag(losses, tv, 1) == 1
    assert d._lag(tv, losses, 1) != 1
    assert d._lag(tv, np.ones_like(losses), 0) is None


def test_signed_and_positive_burdens_are_different():
    delta = np.array([[3.0, 1.0], [-4.0, 2.0]])
    subset = np.array([True, False])
    shares = d._contribution(delta, subset)
    assert shares["net_share"] == 2
    assert shares["positive_share"] == pytest.approx(2 / 3, abs=1e-6)
    assert d._contribution(np.zeros_like(delta), subset)["net_share"] is None
    result = d._loss(delta, np.array([[0.01, 0.45], [5.0, 0.01]]), np.array([[1, 0], [0, 2]]))
    assert result["net_nats"] == 2
    assert result["first_seen_nats"] == -3
    assert result["repeated_bigram_nats"] == 2
    assert result["confident_spikes"] == 1


def test_calibration_exposure_is_teacher_weighted_by_role():
    bank = [{"sha256": "fixed", "mass": [0.0, 1.0] + [0.1] * 254} for _ in range(40)]
    plan = [[2, 3, 4], [4, 4, 4]] + [[3, 3, 3]] * 254
    recipe = {"layers": [{"plan": plan, "bank": "fixed"} for _ in range(40)]}
    ref = (np.tile([0, 1], (40, 1, 1, 1)), np.tile([0.75, 0.25], (40, 1, 1, 1)))
    result = d._exposure(ref, recipe, bank)
    np.testing.assert_allclose(result["uncalibrated_mass"], 0.75)
    np.testing.assert_allclose(result["at_most_w2"], 0.25)
    np.testing.assert_allclose(result["w4"], 0.5)
    bank[0]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="banks"):
        d._exposure(ref, recipe, bank)


def test_landmarks_use_target_and_hold_out_entire_window():
    ids = np.array([[7, 1, 7, 7, 1], [8, 7, 2, 2, 2]])
    losses = np.array([[0.0, 3.0, 1.0, 2.0], [0.125, 1.0, 2.0, 3.0]])
    hits = d._landmarks(ids, np.zeros_like(losses), {"e20": losses}, [883, 845])
    assert hits[0]["target"] == 2 and hits[0]["id"] == 7
    assert hits[0]["other_window_targets"] == 1
    assert hits[0]["other_window_net_nats"]["e20"] == 0.125
    assert hits[1]["other_window_net_nats"] is None


def test_refuse_misaligned_or_nonfinite_nll():
    source = {"input_ids": np.array([[1, 2, 3]]), "nll": np.array([[1, 2]], dtype=np.float32)}
    quality = {"document_nll": [1.5], "teacher_document_nll": [1.5]}
    d._check_pair(source, source, quality, False)
    with pytest.raises(ValueError, match="Window mismatch"):
        d._check_pair({**source, "input_ids": np.array([[1, 3, 2]])}, source, quality, False)
    with pytest.raises(ValueError, match="Invalid NLL"):
        d._check_pair({**source, "nll": source["nll"] * np.nan}, source, quality, False)
