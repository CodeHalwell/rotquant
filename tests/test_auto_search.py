"""Exercise the allocator with small tables and measured, nonmonotone quality."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from itertools import product

import pytest

from rotquant import auto_search as search
from rotquant.auto_bank import Variant


def _table():
    return {
        name: [Variant(name, 3, 10, score, name + "3"), Variant(name, 4, 11, 0.01, name + "4")]
        for name, score in (("q", 0.3), ("k", 0.2))
    }


def _metrics(ppl):
    return {"ppl": ppl, "tokens": 23}


def _search(measure, *, table=None, **overrides):
    settings = {"fixed": 7, "cap": 28, "baseline": _metrics(10), "tolerance": 0.01, "max_trials": 5}
    return search.search(
        _table() if table is None else table, measure=measure, **{**settings, **overrides}
    )


def test_shortlist_preserves_projection_and_best_seed():
    cheap, expensive = _table()["q"]
    seed = replace(cheap, score=0.15, key="seed")
    same = replace(seed, key="zzz")
    dominated = replace(expensive, score=0.2)
    table = {"q": [expensive, same, cheap, dominated, seed]}
    assert search.shortlist(table) == {"q": [seed, expensive]}
    assert search.recipe_id({"q": cheap}) != search.recipe_id({"q": seed})
    for invalid in (
        replace(cheap, name="k"),
        replace(cheap, nbytes=0),
        replace(cheap, score=-1),
        replace(cheap, score=math.nan),
    ):
        with pytest.raises(ValueError):
            search.shortlist({"q": [seed, invalid]})
    with pytest.raises(ValueError):
        search.shortlist({"q": []})


def test_milp_minimizes_proxy_with_fixed_cost_and_integer_cap():
    # The q upgrade has the largest single gain, but k and v together are better.
    table = {
        name: [
            Variant(name, 3, 10, score, name + "3"),
            Variant(name, 4, 10 + step, 0.02, name + "4"),
        ]
        for name, score, step in (("q", 0.31, 6), ("k", 0.24, 4), ("v", 0.18, 2))
    }
    fixed, cap = 101, 138
    candidates = [
        row for row in product(*table.values()) if fixed + sum(v.nbytes for v in row) <= cap
    ]
    best = min(candidates, key=lambda row: sum(v.score for v in row))
    logged = []
    trials = _search(
        lambda plan: _metrics(10 if search.size(plan) > 30 else 12),
        table=table,
        fixed=fixed,
        cap=cap,
        max_trials=2,
        record=logged.append,
    )
    assert logged == trials
    assert [t.stage for t in trials] == ["minimum", "quality"]
    assert trials[1].plan == dict(zip(table, best))
    assert [t.total_bytes for t in trials] == [131, 137]
    assert trials[1].record()["widths"] == {3: 1, 4: 2}
    assert search.rank_trials(trials) == [trials[1]]
    assert _search(lambda _: pytest.fail("infeasible"), table=table, fixed=fixed, cap=130) == []


def test_exchange_rescues_failed_additive_optimum_under_cap():
    def measure(plan):
        pair = plan["q"].bits, plan["k"].bits
        return _metrics({(3, 3): 13, (4, 3): 11, (3, 4): 10}[pair])

    trials = _search(measure)
    assert [t.stage for t in trials] == ["minimum", "quality", "exchange"]
    assert trials[1].total_bytes == trials[2].total_bytes == 28
    assert search.rank_trials(trials) == [trials[2]]
    assert len({t.key for t in trials}) == len(trials)
    assert len(_search(measure, max_trials=2)) == 2


def test_rank_prefers_smallest_pass_then_quality_and_recipe_key():
    first, second = _table()["q"]

    def trial(variant, delta, passes=True):
        return search.Trial({"q": variant}, _metrics(10), variant.nbytes, delta, passes, "test")

    tied = [trial(first, 0.002), trial(replace(first, key="other-seed"), 0.002)]
    larger, worse = trial(second, -0.1), trial(first, 0.006)
    failed = trial(first, 0.01, False)
    expected = [*sorted(tied, key=lambda t: t.key), worse, larger]
    assert search.rank_trials([larger, worse, failed, *tied]) == expected


def test_subdivision_finds_smaller_pass_despite_failed_endpoints():
    def measure(plan):
        return _metrics(10 if search.size(plan) == 21 else 12)

    trials = _search(measure, cap=None, max_trials=3)
    assert [t.stage for t in trials] == ["minimum", "quality", "allocation"]
    assert [t.total_bytes for t in trials] == [27, 29, 28]
    assert search.rank_trials(trials) == [trials[-1]]


def test_passing_minimum_uses_no_solver_or_further_trials(monkeypatch):
    def unnecessary(*args, **kwargs):
        pytest.fail("minimum already meets the quality budget")

    monkeypatch.setattr(search, "_repair_exact_byte_selection", unnecessary)
    trials = _search(lambda _: _metrics(10))
    assert [t.stage for t in trials] == ["minimum"]
    assert trials[0].passes


@pytest.mark.parametrize("allowed", [0, 1, 2])
def test_time_budget_checked_before_each_measurement(allowed):
    measured = []

    def measure(plan):
        measured.append(plan)
        return _metrics(12)

    with pytest.raises(TimeoutError):
        _search(measure, time_left=lambda: 1 if len(measured) < allowed else 0)
    assert len(measured) == allowed


def test_solver_obeys_small_remaining_budget(monkeypatch):
    def allocate(pool, **kwargs):
        assert kwargs["time_limit"] == 0.0002
        return {"q": pool["q"][1], "k": pool["k"][0]}, {}

    monkeypatch.setattr(search, "_repair_exact_byte_selection", allocate)
    trials = _search(lambda _: _metrics(12), time_left=lambda: 0.0002, max_trials=2)
    assert len(trials) == 2


def test_deadline_expiring_during_solver_propagates_callers_exception(monkeypatch):
    expired = False

    class Deadline(Exception):
        pass

    def remaining():
        if expired:
            raise Deadline
        return 1.0

    def allocate(pool, **kwargs):
        nonlocal expired
        expired = True
        return None, {"status": 1}

    monkeypatch.setattr(search, "_repair_exact_byte_selection", allocate)
    with pytest.raises(Deadline):
        _search(lambda _: _metrics(12), time_left=remaining)


def test_unresolved_solver_is_not_infeasibility(monkeypatch):
    calls = []

    def unavailable(pool, **kwargs):
        calls.append(kwargs)
        return None, {"status": 1, "proven_infeasible": False}

    monkeypatch.setattr(search, "_repair_exact_byte_selection", unavailable)
    with pytest.raises(RuntimeError, match="unresolved"):
        _search(lambda _: _metrics(12), time_left=lambda: 2.5)
    assert len(calls) == 1
    assert calls[0]["time_limit"] == 2.5


@pytest.mark.parametrize(
    "value, passes",
    [
        (10.0, False),
        (math.nextafter(10.0, 0.0), True),
        (math.nextafter(10.0, math.inf), False),
    ],
)
def test_quality_gate_is_strict(value, passes):
    (trial,) = _search(
        lambda _: _metrics(value), baseline=_metrics(8), tolerance=0.25, max_trials=1
    )
    assert trial.passes is passes
    assert trial.record()["passes_selection"] is passes
    assert trial.delta == pytest.approx(value / 8 - 1)


def test_decimal_boundary_is_not_rounded_up():
    assert not search.below_limit(1.111, 1.1, 0.01)
    assert search.below_limit(math.nextafter(1.111, 0), 1.1, 0.01)
    (trial,) = _search(lambda _: _metrics(1.111), baseline=_metrics(1.1), max_trials=1)
    assert not trial.passes


@pytest.mark.parametrize(
    "baseline, measured",
    [
        (_metrics(10), _metrics(float("nan"))),
        (_metrics(10), _metrics(0.9)),
        (_metrics(10), {"ppl": 10.0, "tokens": 22}),
        (_metrics(math.inf), _metrics(10)),
        ({"ppl": 10.0, "tokens": 0}, {"ppl": 10.0, "tokens": 0}),
    ],
)
def test_invalid_metrics_cannot_qualify(baseline, measured):
    with pytest.raises(ValueError):
        _search(lambda _: measured, baseline=baseline)


def test_prior_uses_only_other_models_in_same_family_once(tmp_path):
    def profile(model, scores, family="a"):
        data = {"architecture": family, "model": model, "scores": scores}
        path = tmp_path / (search.fingerprint(data) + ".json")
        path.write_text(json.dumps(data))
        return path

    profile("current", {"q:4": 0.8})
    profile("other-family", {"k:4": 10}, family="b")
    profile("first", {"q:4": 0.1, "v:3": 0.7})
    profile("first", {"q:4": 0.3, "q:3": 0.3})
    path = profile("second", {"q:4": 0.8})
    prior, count = search.prior_profile(tmp_path, "a", "current")
    assert count == 2
    # Per-model medians for q:4 are .2 and .8. Pooling all three reports
    # directly would give .3 and keeping one by filename would drop a role.
    assert prior == pytest.approx({"q:4": 0.5, "q:3": 0.3, "v:3": 0.7})
    path.write_text(json.dumps({"architecture": "a", "model": "second", "scores": {}}))
    with pytest.raises(ValueError, match="checksum"):
        search.prior_profile(tmp_path, "a", "current")


def test_role_prior_only_changes_refinement_priority():
    table = {
        "layer.0.q": [
            Variant("layer.0.q", 4, 11, 0.12, "q0"),
            Variant("layer.0.q", 3, 10, 0.8, "q0-low"),
        ],
        "layer.1.q": [Variant("layer.1.q", 4, 11, 0.08, "q1")],
        "layer.1.k": [Variant("layer.1.k", 4, 11, 0.1, "k1")],
    }
    before = search.sensitivity_profile(table)
    assert before == {"q:4": 0.1, "q:3": 0.8, "k:4": 0.1}
    assert search.refinement_sites(table, {}, 1) == ["layer.0.q"]
    assert search.refinement_sites(table, {"k:4": 0.5}, 1) == ["layer.1.k"]
    assert search.sensitivity_profile(table) == before


def test_joint_reconstruction_proposal_is_verified_and_budgeted():
    table = _table()
    proposed = {"q": table["q"][0], "k": table["k"][1]}
    too_large = {"q": table["q"][1], "k": table["k"][1]}

    def measure(plan):
        assert search.size(plan) <= 21
        return _metrics(10 if plan == proposed else 12)

    trials = _search(measure, table=table, block_plans=[too_large, proposed])
    assert [t.stage for t in trials] == ["minimum", "quality", "block"]
    assert search.rank_trials(trials)[0].plan == proposed


def test_joint_search_keeps_competing_trit_rotations_and_separate_scalar_costs():
    from rotquant.auto_block import _joint_options, _rotations

    sites = ["q", "k", "v", "out"]
    pool = _rotations(
        {
            name: [
                Variant(name, 2, 28, 0.1, name + "t128", "ptq1_0", 128),
                Variant(name, 2, 28, 0.2, name + "t1024", "ptq1_0", 1024),
                Variant(name, 2, 34, 0.08, name + "two"),
                Variant(name, 4, 65, 0.01, name + "four"),
            ]
            for name in sites
        }
    )
    seen = set()

    def measure(plan):
        labels = tuple(plan[n].key for n in sites)
        if labels not in seen and len(seen) == 24:
            return None
        seen.add(labels)
        return sum(v.score for v in plan.values())

    _joint_options(pool, sites, 24, measure, lambda: None)
    assert 13 <= len(seen) <= 24
    assert {"qt128", "qt1024", "qtwo", "qfour"} <= {p[0] for p in seen}
    trial = search.Trial(
        dict(zip(sites, (pool[n][i] for i, n in enumerate(sites)))), {}, 0, 0.0, True, "block"
    )
    assert trial.record()["widths"] == {"ternary": 2, 2: 1, 4: 1}
