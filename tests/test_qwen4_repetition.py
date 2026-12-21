"""Development screen, native replay receipts and confidence-head isolation."""

import json

import numpy as np
import pytest

from rotquant.auto_repetition import score_rows
from rotquant.repetition import repeated_block, repeated_span
from scripts import qwen4_chat_bench as bench
from scripts import qwen4_head_ablation as head
from scripts import qwen4_repetition as probe
from scripts import qwen4_repetition_report as replay


def test_cycle_and_partial_block_copy_are_distinct():
    phrase = [7154, 11, 2857, 11, 2556, 11, 43424, 11, 23813, 11]
    assert repeated_span(phrase * 16) == {"start": 0, "period": 10, "length": 64}
    block = list(range(132))
    generated = block + list(range(250, 364)) + block + [-1]
    assert repeated_span(generated) is None
    assert repeated_block(generated) == {"start": 0, "period": 246, "length": 132}
    assert repeated_block([9] * 127) is None
    assert repeated_block([1, 2, 3] * 4) is None
    with pytest.raises(ValueError, match="positive"):
        repeated_block(block, minimum_span=0)


def test_same_seed_prompts_and_single_sampler_change():
    by_label = {label: probe.request(*args) for label, *args in probe.cases()}
    for left, right in zip(replay.SEEDS, replay.DRY, strict=True):
        a, b = by_label[left], by_label[right]
        assert {**a, **probe.DRY} == b
        assert a["seed"] in {1, 17, 42}
        assert a["cache_prompt"] is False and a["reasoning_budget_tokens"] == 512
        assert a["max_tokens"] == 2048 and a["messages"] == by_label["imports"]["messages"]
    assert all(label in by_label for label in replay.PRIMARY)


def _row(**changes):
    return {
        "id": "seed17",
        "cap": 2048,
        "generated_tokens": 1200,
        "completed": True,
        "repetition": None,
        "repeated_block": None,
        "request_sha256": "same",
        "prompt_tokens": 71,
        "valid": True,
        **changes,
    }


def test_native_gate_uses_exactly_matched_visible_turns():
    rows = {"seed17": _row()}
    candidate = {
        "seed17": _row(
            completed=False,
            generated_tokens=2048,
            repeated_block={"start": 78, "period": 92, "length": 92},
        )
    }
    verdict = replay.paired(candidate, rows, ["seed17"])
    assert verdict["new_capped_copies"] == ["seed17"] and not verdict["passed"]
    for field in ("request_sha256", "prompt_tokens"):
        with pytest.raises(ValueError, match="Unmatched"):
            replay.paired({"seed17": _row(**{field: "wrong"})}, rows, ["seed17"])
    for batch in ([], [_row(), _row()]):
        with pytest.raises(ValueError, match="unique"):
            score_rows(batch)


def test_prefix_replay_checks_sampler_and_tail(tmp_path):
    for count in range(3):
        for dry in (False, True):
            label = f"prefix{count}" + ("-dry" if dry else "")
            request = {
                "prompt": probe.PREAMBLE + count * probe.CYCLE,
                "cache_prompt": False,
                "seed": 1,
                "temperature": 0.7,
                "top_p": 0.95,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0,
                "n_predict": 160,
            }
            sample = {
                "generation_settings": {
                    **request,
                    "post_sampling_probs": True,
                    "top_k": 0,
                    **(probe.DRY if dry else {"dry_multiplier": 0.0}),
                },
                "truncated": False,
                "stop": True,
                "stop_type": "limit",
                "tokens": [11] * 160,
                "tokens_predicted": 160,
                "completion_probabilities": [
                    {"id": 11, "prob": 1.0, "top_probs": [{"id": 11, "prob": 1.0}]}
                ]
                * 160,
            }
            probe.save(tmp_path / (label + ".request.json"), request)
            probe.save(tmp_path / (label + ".json"), sample)
    rows = replay.prefix_metrics(tmp_path)
    assert len(rows) == 6 and rows[0]["tail_singleton_tokens"] == 40
    sample["generation_settings"]["temperature"] = 0
    (tmp_path / "prefix2-dry.json").write_text(json.dumps(sample))
    with pytest.raises(ValueError, match="Sampler mismatch"):
        replay.prefix_metrics(tmp_path)


def test_no_visible_reasoning_is_counted_only_with_explicit_opt_in():
    events = [
        (
            0.1,
            json.dumps(
                {
                    "model": bench.MODEL,
                    "choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 2, "prompt_tokens": 1},
                    "timings": {
                        "predicted_ms": 50,
                        "predicted_n": 2,
                        "prompt_n": 1,
                        "cache_n": 0,
                        "prompt_ms": 30,
                    },
                }
            ),
        ),
        (0.2, "[DONE]"),
    ]
    with pytest.raises(ValueError, match="reasoning"):
        bench.parse_stream(events, 0.3)
    answer, row = bench.parse_stream(events, 0.3, require_reasoning=False)
    assert answer["reasoning_content"] == "" and row["answer_chars"] == 2
    with pytest.raises(ValueError, match="Incomplete"):
        bench.parse_stream(events[:-1], 0.3, require_reasoning=False)


def test_replay_requires_matching_and_complete_requests(tmp_path):
    body = probe.request("imports", 1, 1024, {})
    (tmp_path / "imports.request.json").write_text(json.dumps(body))
    with pytest.raises(ValueError, match="unmatched"):
        probe.existing(tmp_path, "imports", {**body, "seed": 42})
    (tmp_path / "imports.jsonl").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        probe.existing(tmp_path, "imports", body)


def test_ablation_partitions_head_without_mutating_source():
    original = np.zeros(head.SHAPE, dtype="<f4")
    original[1] = 1.0
    original[:, :5] = np.arange(8, dtype="<f4")[:, None] + 0.75
    saved = original.copy()
    neutral = head.variant(original, "neutral")
    scale = head.variant(original, "scale")
    features = head.variant(original, "features")
    np.testing.assert_array_equal(original, saved)
    np.testing.assert_array_equal(neutral[1], 1.0)
    np.testing.assert_array_equal(scale[1], original[1])
    np.testing.assert_array_equal(features[1], 1.0)
    np.testing.assert_array_equal(scale + features - neutral, original)
    assert np.count_nonzero(neutral) == head.SHAPE[1]
    original[-1, -1] = 1.0
    with pytest.raises(ValueError, match="Protected"):
        head.variant(original, "neutral")
