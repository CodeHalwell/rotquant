"""Byte-constrained quality search and frozen split integrity."""

from dataclasses import replace

import pytest
import torch

from rotquant.auto import CompressionConfig
from rotquant.auto_bank import Variant
from rotquant.auto_eval import token_splits
from rotquant.auto_search import initial_plan, rank_trials, search


def test_quality_ranks_by_selection_and_never_exceeds_total_cap():
    pool = {n: [Variant(n, 3, 10, 0.3, n), Variant(n, 4, 20, 0.01, n + "4")] for n in "abc"}
    prior = {name: choices[0] for name, choices in pool.items()}
    trials = search(
        pool,
        fixed=51,
        cap=101,
        baseline={"tokens": 3, "ppl": 10.0},
        tolerance=0.02,
        max_trials=4,
        objective="quality",
        initial=prior,
        measure=lambda plan: {
            "tokens": 3,
            "ppl": 10.1 - sum(x.bits == 4 for x in plan.values()) / 10,
        },
    )
    assert trials[0].stage == "prior"
    assert max(t.total_bytes for t in trials) == 101
    assert rank_trials(trials)[0].total_bytes == 81
    assert rank_trials(trials, "quality")[0].total_bytes == 101
    assert len({t.key for t in trials}) == len(trials) <= 4


def test_prior_prefers_its_own_lossless_encoding_even_when_dominated():
    raw = Variant("q", 4, 120, 0.05, "prior")
    coded = replace(raw, key="huff", format="huffman_scalar", nbytes=117)
    other = replace(coded, key="other", nbytes=111, score=0.01)
    stats = {
        "initial": {"q": "prior"},
        "joint": {
            "encodings": {
                "huff": {"request": {"parent": "prior"}},
                "other": {"request": {"parent": "external"}},
            }
        },
    }
    assert initial_plan({"q": [raw, coded, other]}, stats) == {"q": coded}


def test_frozen_splits_reject_cross_contamination():
    rows = {
        name: [torch.tensor([[i, 2, 1]])]
        for i, name in enumerate(("calibration", "selection", "test", "long_test"))
    }
    assert token_splits(rows, 3, 4) is rows
    with pytest.raises(ValueError, match="duplicate"):
        token_splits(dict(rows, test=rows["selection"]), 3, 4)
    with pytest.raises(ValueError):
        token_splits(rows, 3, 3)
    with pytest.raises(ValueError):
        token_splits(rows, 2, 4)
    with pytest.raises(ValueError):
        token_splits(dict(rows, long_test=[]), 3, 4)


@pytest.mark.parametrize(
    "options",
    [
        {"objective": "quality"},
        {"vision_bits": 6},
        {"joint": True, "vision_bits": 7},
        {"joint": True, "prior_checkpoint": "prior"},
        {"prior_sha256": "a" * 64},
        {"joint": True, "prior_checkpoint": "prior", "prior_sha256": "1" * 63},
    ],
)
def test_invalid_budget_and_prior_configuration(options):
    with pytest.raises(ValueError):
        CompressionConfig(**options)
