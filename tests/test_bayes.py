"""Offline checks for finite recipe selection. No model or dataset access."""

import numpy as np
import pytest

from rotquant import bayes


def test_seeded_initial_design_matches_random_and_never_repeats():
    points = {f"r{i}": [i / 20, i % 4] for i in range(21)}
    random, guided = {}, {}
    for _ in points:
        for history, ask in ((random, bayes.random_suggest), (guided, bayes.suggest)):
            key = ask(points, history, seed=42)
            assert key not in history
            history[key] = (points[key][0] - 0.37) ** 2
    assert list(guided)[:5] == list(random)[:5]
    assert list(guided)[5:] != list(random)[5:]
    assert guided == random
    bayes.validate(points, guided)
    for ask in (bayes.random_suggest, bayes.suggest):
        with pytest.raises(ValueError, match="exhausted"):
            ask(points, guided)


def test_observed_losses_drive_minimisation_and_not_just_a_fixed_permutation():
    points = {str(i): [i / 20] for i in range(21)}
    lower_on_right = {"0": 1.0, "10": 0.8, "20": 0.0}
    lower_on_left = {"0": 0.0, "10": 0.8, "20": 1.0}
    assert int(bayes.suggest(points, lower_on_right, initial=3)) > 10
    assert int(bayes.suggest(points, lower_on_left, initial=3)) < 10
    assert bayes.random_suggest(points, lower_on_right) == bayes.random_suggest(
        points, lower_on_left
    )


def test_resuming_is_independent_of_mapping_order_and_measurement_units():
    points = {str(i): [i, i % 3] for i in range(17)}
    seen = {"1": 100, "7": 60, "10": 8, "13": 5, "14": 12, "16": 30}
    swapped = {k: [3 * x + 2, 5 * y, 8] for k, (x, y) in reversed(points.items())}
    losses = {k: np.float64(7 * y + 21) for k, y in reversed(seen.items())}
    for ask in (bayes.suggest, bayes.random_suggest):
        assert ask(points, seen, seed=44) == ask(swapped, losses, seed=44)
    assert list(seen) == ["1", "7", "10", "13", "14", "16"]


def test_constant_losses_use_the_shared_seeded_baseline_even_after_initial_design():
    points = {str(i): np.array([i]) for i in range(32)}
    seen = {str(i): 1.0 for i in range(16)}
    for seed in range(3):
        assert bayes.suggest(points, seen, seed=seed) == bayes.random_suggest(
            points, seen, seed=seed
        )


def test_extreme_scales_and_nearly_coincident_points():
    positions = [-1e308, -1.0, 0.0, 1.0, 2.0, 1e307, 1e308]
    points = {str(i): [x, 42] for i, x in enumerate(positions)}
    seen = {"0": -1e308, "1": 0.0, "2": 1.0, "3": -1.0, "6": 1e308}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert bayes.suggest(points, seen) in {"4", "5"}


def test_a_flat_subsample_also_falls_back_to_random(monkeypatch):
    points = {str(i): [i] for i in range(40)}
    seen = {str(i): float(i == 29) for i in range(30)}
    monkeypatch.setattr(bayes, "_MAX_FIT", 3)
    with np.errstate(invalid="raise", divide="raise"):
        assert bayes.suggest(points, seen) == bayes.random_suggest(points, seen)


def test_long_study_bounds_the_gp_and_scores_all_candidates_in_batches(monkeypatch):
    monkeypatch.setattr(bayes, "_MAX_FIT", 8)
    monkeypatch.setattr(bayes, "_BATCH", 13)
    points = {str(i): [i] for i in range(80)}
    seen = {str(i): float(i) for i in range(40)}
    seen["39"] = -100.0
    shapes = []
    distances = bayes.cdist

    def inspect(x, y):
        shapes.append((len(x), len(y)))
        assert np.isclose(x[:, 0], 39 / 79).any()
        return distances(x, y)

    monkeypatch.setattr(bayes, "cdist", inspect)
    assert bayes.suggest(points, seen) not in seen
    assert shapes == [(8, 8), (8, 13), (8, 13), (8, 13), (8, 1)]


@pytest.mark.parametrize(
    ("points", "losses"),
    [
        ({}, {}),
        ({" ": [0]}, {}),
        ({1: [0]}, {}),
        ({"x": [0], "y": [0.0]}, {}),
        ({"x": [0], "y": [1, 2]}, {}),
        ({"x": []}, {}),
        ({"x": [1, True]}, {}),
        ({"x": ["0"]}, {}),
        ({"x": [1, np.nan]}, {}),
        ({"x": np.ma.array([1, 2], mask=[True, False])}, {}),
        ({"x": np.array(["2000-01-01"], dtype="datetime64[ns]")}, {}),
        ({"x": [np.inf]}, {}),
        ({"x": [10**400]}, {}),
        ({"x": [1]}, {"unknown": 1.0}),
        ({"x": [1]}, {"x": False}),
        ({"x": [1]}, {"x": [1.0]}),
        ({"x": [1]}, {"x": -np.inf}),
        ({"x": [1]}, {"x": np.nan}),
        ({"x": [1]}, {"x": np.timedelta64("NaT", "ns")}),
    ],
)
def test_reject_invalid_candidates_and_losses_even_during_random_initialisation(points, losses):
    for operation in (bayes.validate, bayes.suggest, bayes.random_suggest):
        with pytest.raises(ValueError):
            operation(points, losses)


@pytest.mark.parametrize("bad", [True, -1, 1.5, "1", np.timedelta64(10, "ns")])
def test_reject_invalid_seed_and_initial_count(bad):
    for ask in (bayes.suggest, bayes.random_suggest):
        with pytest.raises(ValueError, match="seed"):
            ask({"a": [1]}, {}, seed=bad)
    with pytest.raises(ValueError, match="initial"):
        bayes.suggest({"a": [1]}, {}, initial=bad)


def test_require_at_least_one_initial_trial():
    with pytest.raises(ValueError, match="initial"):
        bayes.suggest({"a": [1]}, {}, initial=0)
