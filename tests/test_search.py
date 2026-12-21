"""Budget and development-data boundaries shared across architecture-specific studies."""

import json

import numpy as np
import pytest

from rotquant import search

POINTS = {k: [i, i % 2] for i, k in enumerate("abcdefg")}
ESTIMATES = dict.fromkeys(POINTS, 90)


def row(size=80, loss=3.2):
    return {
        "split": "development",
        "source_sha256": "a" * 64,
        "dev_sha256": "b" * 64,
        "scored_tokens": 2032,
        "nll": loss,
        "artifact_bytes": size,
    }


def propose(history, **options):
    args = {"points": POINTS, "projected_bytes": ESTIMATES, "max_bytes": 100}
    return search.propose_search(observations=history, **{**args, **options})


@pytest.mark.parametrize("method", ["bayes", "random"])
def test_only_measured_candidates_can_lead_and_nothing_is_repeated(method):
    history = {}
    for i in range(len(POINTS)):
        result = propose(history, method=method, seed=71, initial=3)
        assert result["leader"] == (result["frontier"][-1] if i else None)
        assert result["measured"] == history
        assert result["quality_passed"] is None and not result["promoted"]
        assert result["status"] == "development_only"
        key = result["next_id"]
        assert key in POINTS and key not in history and result["next_projected_bytes"] == 90
        assert json.loads(json.dumps(result, allow_nan=False)) == result
        history[key] = row(80 + i, 3.2 - i / 10)
    complete = propose(history, method=method)
    assert complete["next_id"] is None and complete["next_projected_bytes"] is None
    assert complete["frontier"] == list(history)


def test_measured_cap_supersedes_projections_and_surrogate_uses_only_feasible_trials(monkeypatch):
    history = {
        "a": row(101, 0.01),
        "b": row(95, 1.5),
        "c": row(70, 1.9),
        "d": row(94, 2.0),
    }
    estimates = {**ESTIMATES, "b": 110, "e": 113, "f": 110, "g": 100}

    def check(points, observed, *, seed, initial):
        assert set(points) == {"b", "c", "d", "g"}
        assert observed == {"b": 1.5, "c": 1.9, "d": 2.0}
        assert (seed, initial) == (7, 2)
        return "g"

    monkeypatch.setattr(search.bayes, "suggest", check)
    result = propose(history, projected_bytes=estimates, seed=7, initial=2)
    assert result["leader"] == "b" and result["frontier"] == ["c", "b"]
    assert result["next_id"] == "g" and result["next_projected_bytes"] == 100
    assert result["measured"]["a"]["artifact_bytes"] == 101


def test_infeasible_pool_does_not_imply_a_qualified_or_measured_candidate():
    result = propose({"a": row(105)}, max_bytes=77)
    assert result["leader"] is None and result["next_id"] is None and not result["frontier"]
    assert result["quality_passed"] is None and not result["promoted"]


def test_frontier_breaks_equal_scores_by_size_then_id_and_preserves_diagnostics():
    history = {
        "a": row(95, 1.5),
        "d": row(85, 1.5),
        "c": row(85, 1.6),
        "b": {**row(85, 1.5), "teacher_kl": 0.4, "top1_agreement": 0.6, "top8_overlap": 1},
    }
    result = propose(history)
    assert result["frontier"] == ["b"] and result["leader"] == "b"
    assert result["measured"]["b"] == history["b"]


@pytest.mark.parametrize(
    "change",
    [
        {"split": "test"},
        {"split": "long_test"},
        {"split": "confirmation"},
        {"split": np.ma.array("test", mask=True)},
        {"split": np.array(["development"])},
        {"confirmation": {"nll": 3.2}},
        {"holdout": None},
        {"source_sha256": "x"},
        {"source_sha256": "c" * 64},
        {"dev_sha256": "d" * 64},
        {"scored_tokens": 127},
        {"scored_tokens": 2032.0},
        {"artifact_bytes": False},
        {"artifact_bytes": 0},
        {"nll": -0.1},
        {"nll": 10**400},
        {"nll": float("nan")},
        {"teacher_kl": float("inf")},
        {"teacher_kl": -0.01},
        {"top1_agreement": True},
        {"top8_overlap": 1.1},
    ],
)
def test_reject_unusable_evidence_even_outside_budget(change):
    with pytest.raises(ValueError):
        propose({"a": row(), "b": {**row(101), **change}})


@pytest.mark.parametrize(
    "options",
    [
        {"projected_bytes": {"a": 100}},
        {"projected_bytes": {**ESTIMATES, "b": None}},
        {"points": {**POINTS, "b": [0, 0]}},
        {"max_bytes": True},
        {"method": "unchecked"},
        {"method": np.array("bayes")},
        {"seed": -1},
        {"initial": False},
    ],
)
def test_input_validation_survives_exhaustion(options):
    with pytest.raises(ValueError):
        propose(dict.fromkeys(POINTS, row()), **options)


def test_unknown_candidate_and_missing_split_are_rejected():
    with pytest.raises(ValueError):
        propose({"unknown": row()})
    with pytest.raises(ValueError):
        propose({"a": {k: v for k, v in row().items() if k != "split"}})
