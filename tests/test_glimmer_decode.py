"""Packed Glimmer attention, speculative rollback and measurement integrity."""

import time
from pathlib import Path

import pytest
import torch

from scripts import glimmer_chat as chat
from scripts import glimmer_decode_report as report
from scripts import glimmer_kv as kv
from scripts import glimmer_kv_check as cache_check
from scripts import glimmer_spec as spec

RESULTS = Path("research/results/glimmer_decode_2026_12_20")


def test_saved_trials_account_for_all_drafts_and_timings():
    proof = report.verify(RESULTS)
    assert proof["probes"][8]["top1"] == 1
    assert proof["pack4"]["cache_bytes"] < proof["single"]["cache_bytes"]
    assert proof["lookup"]["passes"] < proof["single"]["passes"]
    assert proof["rq8-lookup"]["passes"] < proof["rq8"]["passes"]
    assert proof["rq8"]["tokens"] == proof["rq8-lookup"]["tokens"]
    assert proof["single"]["tokens"] == proof["lookup"]["tokens"]
    for arm in ("single", "lookup", "rq8", "rq8-lookup"):
        assert proof[arm]["rate"] == proof[arm]["tokens"] / proof[arm]["seconds"]


def test_reject_bad_cache_and_token_receipts():
    ref = report.read(RESULTS, "baseline")["chats"][0]
    story = report.read(RESULTS, "race.story")["rq8-lookup"]

    def check():
        report.check_chat(story, ref, "story", 8, 4, 2, report.UNIFORM)

    check()
    story["kv_bytes"] += 4
    with pytest.raises(ValueError, match="cache size"):
        check()
    story["kv_bytes"] -= 4
    story["rounds"][-1]["accepted"] += 1
    with pytest.raises(ValueError, match="speculative round"):
        check()
    story["rounds"][-1]["accepted"] -= 1
    story["tokens_per_second"] *= 2
    with pytest.raises(ValueError, match="chat rate"):
        check()
    block = report.read(RESULTS, "checked")
    block["probes"][-1]["versus_serial"]["relative_l2"] = 0.0001
    with pytest.raises(ValueError, match="batch changed scores"):
        report.check_probes(block, report.read(RESULTS, "baseline"))


def test_draft_is_conversation_local_and_bounded():
    ids = [1, 2, 3, 4, 5, 1, 2, 3]
    assert spec.propose(ids, 4, 9, 3) == [4, 5, 1]
    assert spec.propose(ids, 4, 2, 3) == [4]
    assert not spec.propose(ids, 4, 1, 3)
    assert not spec.propose(ids, 4, 8, 4)
    assert spec.propose([7] * 9, 8, 20, 2) == [7] * 7
    with pytest.raises(ValueError):
        spec.propose(ids, 3, 3, 1)


def test_rejection_and_stop_inside_block():
    assert spec.accept([1, 2, 3], [1, 2, 3, 4], ()) == ([1, 2, 3, 4], 3)
    assert spec.accept([1, 2, 3], [1, 9, 3, 4], ()) == ([1, 9], 1)
    assert spec.accept([1, 2, 3], [1, 2, 3, 4], (2,)) == ([1, 2], 2)
    assert spec.accept([1, 2, 3], [9, 2, 3, 4], (9,)) == ([9], 0)
    with pytest.raises(ValueError):
        spec.accept([1, 2], [1, 2], ())


@pytest.mark.parametrize("limit", [1, 2, 6, 25])
def test_causal_rollback_with_stale_values(limit):
    ids = [1, 2, 3, 1, 2]
    target = [3, 1, 8, 3, 1, 2, 3, 1, 2, 9]
    cache = ids[:-1] + [None] * limit
    first = []

    def verify(raw, pos):
        batch = raw if isinstance(raw, list) else [raw]
        ref = (ids + target)[: pos + 1]
        assert cache[:pos] + batch[:1] == ref and pos + len(batch) <= len(cache)
        cache[pos : pos + len(batch)] = batch
        scores = torch.zeros(len(batch), 10)
        for i in range(len(batch)):
            t = pos + i + 1 - len(ids)
            correct = cache[: pos + i + 1] == (ids + target)[: pos + i + 1]
            scores[i, target[t] if correct and t < len(target) else 0] = 3
        return scores

    output, rounds = spec.decode(
        dict.fromkeys([1, 2, 4], verify),
        ids,
        limit,
        (9,),
        2,
        time.perf_counter(),
        lambda: first.append(True),
    )
    assert output == target[:limit] and first == [True]
    assert sum(r["emitted"] for r in rounds) == len(output)
    if limit >= 6:
        assert any(r["batch"] > r["emitted"] for r in rounds)


def test_invalid_cache_and_policy_before_allocating():
    with pytest.raises(ValueError):
        kv.config(3)
    with pytest.raises(ValueError):
        kv.Packed(2049, 8)
    with pytest.raises(ValueError, match="four-row"):
        chat.chat(None, [], 10, None, "batch", backend="shared", kv_bits=4)
    with pytest.raises(ValueError, match="speculative"):
        chat.generate(None, [1], 3, [], batch=True, speculate=3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal required")
@pytest.mark.parametrize("bits", [4, 8])
def test_kv_reference_and_batched_causality(bits):
    result = cache_check.check(bits, capacity=33, layers=2)
    assert result["bytes"] == 2 * 33 * 4 * (1 + 4 * bits) * 4
    assert result["reference_max_error"] < 2e-6
    for kind in ("global", "local"):
        assert result[kind]["max_attention_error"] < 5e-6
    cache = kv.Packed(3, bits, 1)
    with pytest.raises(ValueError):
        cache.store(0, torch.zeros(4, 4, 128, device="mps"))
