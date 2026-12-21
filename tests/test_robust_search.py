"""Small synthetic development panels. No saved model or holdout access."""

import json

import numpy as np
import pytest

from rotquant import robust_search as search

OPTS = {"baseline": "base", "split": "development", "group_size": 16, "window_tokens": 127}
POINTS = {"base": [0], **{str(i): [i] for i in range(1, 20)}}
HISTORY = {"base": [3.2] * 48, **{str(i): [3.2 - i / 50] * 48 for i in range(3, 17, 4)}}


def test_stable_gain_beats_better_average_driven_by_one_group():
    history = {
        "base": [3.2] * 48,
        "stable": [3.1] * 48,
        "unstable": [2.2] * 16 + [3.3] * 32,
        "worse": [3.4] * 48,
    }
    result = search.review(history, **OPTS)
    scores = result["scores"]
    assert result["selected"] == "stable"
    assert scores["stable"]["robust_delta"] == pytest.approx(-0.1)
    assert scores["unstable"]["nll"] < scores["stable"]["nll"]
    assert scores["unstable"]["group_deltas"] == pytest.approx([-1, 0.1, 0.1])
    assert scores["unstable"]["robust_delta"] == 0
    assert scores["worse"]["robust_delta"] == pytest.approx(0.2)
    assert result["scored_tokens"] == 48 * 127
    assert result["quality_passed"] is None and not result["promoted"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_paired_document_and_group_uncertainty_both_shrink_gains():
    baseline = np.tile([4.0, 9.0], 24)
    losses = {
        "base": baseline,
        "consistent": baseline - 0.1,
        "docs": baseline - np.tile([0.2, 0.0], 24),
        "groups": baseline - np.repeat([0.2, 0.1, 0.0], 16),
    }
    result = search.review(losses, **OPTS)
    scores = result["scores"]
    assert result["selected"] == "consistent"
    assert scores["consistent"]["document_se"] == pytest.approx(0)
    assert scores["docs"]["robust_delta"] == pytest.approx(-0.1 + 0.1 / np.sqrt(47))
    assert scores["groups"]["robust_delta"] == pytest.approx(-0.1 + 0.1 / np.sqrt(3))


def test_ties_and_roundoff_from_a_single_improving_group_keep_the_baseline():
    losses = {"base": [2.0] * 48, "a": [1.68] * 16 + [2.0] * 32, "b": [2.0] * 48}
    assert search.review(losses, **OPTS)["selected"] == "base"


def test_batches_are_reproducible_equal_cost_and_receive_only_their_own_results():
    before = json.dumps(HISTORY)
    groups = search.propose_batch(POINTS, HISTORY, count=4, **OPTS)
    assert groups == search.propose_batch(
        dict(reversed(POINTS.items())), dict(reversed(HISTORY.items())), count=4, **OPTS
    )
    assert json.dumps(HISTORY) == before
    for batch in groups.values():
        assert len(set(batch)) == len(batch) == 4
        assert set(batch).isdisjoint(HISTORY)
    guided = set(groups["bayes"])
    random = set(groups["random"])
    winner = min(guided - random)
    measured = {k: [2.0 if k == winner else 3.1] * 48 for k in guided | random}
    output = search.review({**HISTORY, **measured}, groups=groups, **OPTS)
    assert output["shared"] == sorted(HISTORY)
    assert output["leaders"] == {"bayes": winner, "random": "15"}
    assert output["selected"] == winner


def test_initial_batch_uses_shared_random_queries_until_enough_real_results():
    history = {"base": HISTORY["base"]}
    groups = search.propose_batch(POINTS, history, count=4, initial=2, **OPTS)
    assert groups["bayes"] == groups["random"]
    measured = {k: [3.0] * 48 for k in groups["bayes"]}
    out = search.review({**history, **measured}, groups=groups, **OPTS)
    assert out["leaders"]["bayes"] == out["leaders"]["random"]


def test_gp_uses_adjusted_scores_and_its_pending_trials_never_reach_random(monkeypatch):
    history = {**HISTORY, "3": [2.2] * 16 + [3.3] * 32}
    expected = search.propose_batch(POINTS, history, count=2, **OPTS)["random"]
    seen = []

    def capture(points, pending, *, seed, initial):
        seen.append(pending.copy())
        return expected[len(seen) - 1]

    monkeypatch.setattr(search.bayes, "suggest", capture)
    groups = search.propose_batch(POINTS, history, count=2, **OPTS)
    assert seen[0]["3"] == 0 and seen[0]["15"] == pytest.approx(-0.3)
    assert seen[1] == {**seen[0], expected[0]: min(seen[0].values())}
    assert groups["random"] == expected


@pytest.mark.parametrize(
    "changes",
    [
        {"split": "verification"},
        {"split": "test"},
        {"split": "confirmation"},
        {"split": np.ma.array("test", mask=True)},
        {"group_size": 17},
        {"group_size": 48},
        {"group_size": False},
        {"window_tokens": 0},
        {"baseline": "missing"},
    ],
)
def test_reject_invalid_panels_before_proposal_or_review(changes):
    opts = {**OPTS, **changes}
    with pytest.raises(ValueError):
        search.review(HISTORY, **opts)
    with pytest.raises(ValueError):
        search.propose_batch(POINTS, HISTORY, **opts)


@pytest.mark.parametrize(
    "row",
    [
        [1] * 47,
        [True] * 48,
        ["3.2"] * 48,
        [float("nan")] * 48,
        [float("inf")] * 48,
        [-1e-8] * 48,
        [1e308] * 48,
        np.ma.array([0.8] * 48, mask=True),
        {"split": "verification", "per_document_nll": [0.2] * 48},
    ],
)
def test_reject_invalid_document_losses(row):
    with pytest.raises(ValueError):
        search.propose_batch(POINTS, {**HISTORY, "2": row}, **OPTS)


@pytest.mark.parametrize(
    "groups",
    [
        {},
        {"bayes": ["3"], "random": ["other"]},
        {"bayes": ["base"], "random": ["3"]},
        {"bayes": ["3", "3"], "random": ["7", "11"]},
        {"bayes": ["3"], "random": ["7", "11"]},
    ],
)
def test_reject_unfair_or_incomplete_comparisons(groups):
    with pytest.raises(ValueError):
        search.review(HISTORY, groups=groups, **OPTS)


@pytest.mark.parametrize("bad", [{"count": True}, {"count": 16}, {"seed": -1}, {"initial": 0}])
def test_reject_invalid_or_unavailable_query_budgets(bad):
    with pytest.raises(ValueError):
        search.propose_batch(POINTS, HISTORY, **OPTS, **bad)
