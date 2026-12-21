"""Regression checks for learned proposals, policy calibration and exact verification."""

import copy
import time
from pathlib import Path

import pytest
import torch

from scripts import glimmer_chat as chat
from scripts import glimmer_draft as draft
from scripts import glimmer_draft_fit as fit
from scripts import glimmer_draft_kernels as kernels
from scripts import glimmer_draft_report as report
from scripts import glimmer_spec as spec

RESULTS = Path("research/results/glimmer_draft_2026_12_20")


def test_cpu_readout_checks_every_position_and_breaks_ties_like_torch():
    scores = torch.tensor([[2.0, 2.0, -1.0], [-4.0, 3.0, 3.0]])
    assert spec.greedy(scores) == scores.argmax(-1).tolist() == [0, 1]
    assert spec.greedy(scores[0]) == [0]
    scores[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="Invalid logits"):
        spec.greedy(scores)


@pytest.fixture(scope="module")
def trained():
    rows = [
        {
            "ids": [0, 1],
            "trace": [[t, [t, (t + 1) % 6], [0, -120]] for t in (1, 2, 3, 0, i % 6, 2, 3, 4, 1)],
        }
        for i in range(10)
    ]
    vocab = list("abcdef")
    table, weights, stats = fit.fit(rows[:8], rows[8:], vocab)
    assert stats["dev_positions"] == 16 and stats["train_positions"] == 64
    return {
        "format": draft.FORMAT,
        "kv_bits": 8,
        "sha256": "model",
        "table": table,
        "weights": weights,
    }


def test_prediction_without_any_matching_suffix(trained):
    model = draft.Draft(trained, "model", list("abcdef"))
    ids = [0, 5, 2]
    assert not spec.propose(ids, 4, 10, 1)
    token, prob = model.predict(ids, 2)
    assert model.propose(ids, 2, 4, 10, 0, 1) == [token]
    assert 0 < prob < 1
    assert not model.propose(ids, 2, 4, 10, 1, 1)
    assert not model.propose(ids, 2, 4, 1, 0, 0)
    assert len(model.propose(ids, 2, 4, 3, 0, 0)) == 1
    assert len(model.propose(ids, 2, 4, 4, 0, 0)) == 3
    model.propose([1, 2, 3, 4, 1], 3, 4, 10, 0, 0)
    assert ids == [0, 5, 2] and model.predict(ids, 2) == (token, prob)


def test_no_target_or_weight_substitution(trained):
    with pytest.raises(ValueError, match="Incompatible"):
        draft.Draft(trained, "other", [])
    bad = copy.deepcopy(trained)
    bad["weights"][0][0][0] = float("nan")
    with pytest.raises(ValueError, match="weights"):
        draft.Draft(bad, "model", [])
    bad = copy.deepcopy(trained)
    bad["table"][""][0][0] = 202048
    with pytest.raises(ValueError, match="transition"):
        draft.Draft(bad, "model", [])
    with pytest.raises(ValueError, match="eight-bit"):
        chat.chat(None, [], 32, None, "batch", draft_model="draft", kv_bits=4, speculate=4)
    with pytest.raises(ValueError, match="checksum"):
        draft.profile_for({"draft_sha256": "wrong"}, draft.Draft(trained, "model", []), {})


@pytest.mark.parametrize("limit", [1, 2, 3, 5, 13])
def test_learned_rejection_never_feeds_unconfirmed_tokens(limit):
    ids = [9, 8]
    target = [3, 2, 4, 5, 6, 4, 7, 8, 9]
    seen = []

    def propose(history, start, width, remaining):
        assert history == ids + target[: len(history) - start]
        assert start == len(ids) and width == 4
        seen.append(list(history))
        return [2, 0, 7] if remaining >= 4 else [0]

    def verify(raw, pos):
        tokens = [raw] if isinstance(raw, int) else raw
        assert pos + len(tokens) <= len(ids) + limit - 1
        scores = torch.zeros(len(tokens), 10)
        for i in range(len(tokens)):
            j = pos + 1 - len(ids) + i
            scores[i, target[j] if j < len(target) else 0] = 10
        return scores

    output, rounds = spec.decode(
        dict.fromkeys((1, 2, 4), verify),
        ids,
        limit,
        (9,),
        2,
        time.perf_counter(),
        lambda: None,
        proposer=propose,
    )
    assert output == target[:limit]
    assert all(0 <= r["draft_seconds"] <= r["seconds"] for r in rounds)
    if limit >= 5:
        assert rounds[1]["accepted"] == 1 and seen[0] == ids + [3]


def test_reject_oversized_proposal():
    with pytest.raises(ValueError, match="available positions"):
        spec.decode(
            {1: lambda *_: torch.ones(1, 4), 4: None},
            [0],
            3,
            (),
            2,
            time.perf_counter(),
            lambda: None,
            proposer=lambda *_: [1, 2, 3],
        )


def test_kernel_selection_ignores_inexact_or_incomplete_results():
    rows = [
        {
            "width": width,
            "variant": key,
            "threads": threads,
            "rep": rep,
            "seconds": [0.01 if key == "two" else 0.03 if key == "stream" else 0.04]
            * (16 // width),
            "host": {"free": 8 << 30},
            "exact": key != "two",
        }
        for width in (1, 2, 4)
        for rep in (0, 1)
        for key, threads in kernels.CANDIDATES[:: 1 if rep == 0 else -1]
    ]
    assert [r["variant"] for r in kernels.select(rows)] == ["stream"] * 3
    with pytest.raises(ValueError, match="kernel screen"):
        kernels.select(rows[:-1])


def test_actual_chats_match_the_serial_eight_bit_replies():
    proof = report.verify(RESULTS)
    for arm in proof["race"].values():
        assert arm["tokens"] == 1404
        assert all(row["matches_baseline"] for row in arm["chats"].values())
    for mode in ("learned", "tuned"):
        trial = proof["race"][mode]
        assert trial["draft_seconds"] > 0 and trial["accepted"] > 0
    row = report.base.read(RESULTS, "race.code")["tuned"]
    row["rounds"][1]["draft_seconds"] = 999
    with pytest.raises(ValueError, match="draft timing"):
        report.check_policy(row, "tuned", proof["profile"])


def test_calibration_ties_to_actual_model_and_exact_kernel_settings():
    profile = report.base.read(RESULTS, "profile")
    fit_data = report.base.read(RESULTS, "draft.fit")
    screen = report.base.read(RESULTS, "kernels")
    assert report.study.calibrate(fit_data, screen) == profile
    screen["selected"][0]["threads"] = 0
    with pytest.raises(ValueError, match="calibration mismatch"):
        report.study.calibrate(fit_data, screen)
    model = draft.Draft.load(RESULTS / "draft.json", fit_data["sha256"], None)
    profile["kernels"].pop()
    with pytest.raises(ValueError, match="profile"):
        draft.profile_for(profile, model, kernels.cmd.VARIANTS)


def test_two_turn_replay_used_the_same_context_and_visible_replies():
    proof = report.verify(RESULTS, conversation=True)
    for run in proof["conversation"].values():
        assert len(run["chats"]) == 2
        assert all(c["matches_baseline"] for c in run["chats"])
    assert proof["conversation"]["tuned"]["chats"][1]["accepted"] > 0


def test_wider_candidate_tables_use_the_same_trace_and_policies():
    fit_data = report.base.read(RESULTS, "draft.fit")
    proof = report.verify(RESULTS, support=True)
    comparison = proof["support"]
    assert proof["wide"]["tuned"]["tokens"] == proof["race"]["serial"]["tokens"]
    assert {r["dev_positions"] for r in comparison.values()} == {fit_data["dev_positions"]}
    for small, big in ((8, 16), (16, 32)):
        assert comparison[small]["covered"] <= comparison[big]["covered"]
        assert comparison[small]["draft_bytes"] < comparison[big]["draft_bytes"]
