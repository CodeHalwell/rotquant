"""Freshness, paired fidelity and confidence limits without a downloaded model."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from rotquant.auto import CompressionConfig
from rotquant.auto_runtime import _paired_scores, cache_fidelity
from rotquant.eval.confirmation import TeacherReference, paired_quality
from rotquant.eval.holdouts import claim_holdout, record_development


def test_independent_document_claims_survive_reordering_partial_reuse_and_failure(tmp_path):
    ledger = tmp_path / "ledger.sqlite3"
    record_development(ledger, development=["train"], run_id="search")
    first = claim_holdout(ledger, development=[], confirmation=["a", "b"], run_id="first")
    assert first["fresh"] and not first["previous_runs"]
    replay = claim_holdout(ledger, development=[], confirmation=["b", "a"], run_id="again")
    assert not replay["fresh"] and replay["digest"] == first["digest"]
    # A partial replay still consumes its previously unseen document.
    mixed = claim_holdout(ledger, development=[], confirmation=["b", "train", "c"], run_id="mixed")
    assert mixed["overlap_count"] == 2 and mixed["previous_runs"] == ["first", "search"]
    assert not claim_holdout(ledger, development=[], confirmation=["c"], run_id="fail")["fresh"]
    with pytest.raises(ValueError, match="overlap"):
        claim_holdout(ledger, development=["d"], confirmation=["d"], run_id="bad")
    with pytest.raises(ValueError, match="duplicate"):
        claim_holdout(ledger, development=[], confirmation=["e", "e"], run_id="bad")


def test_only_one_concurrent_confirmation_can_be_fresh(tmp_path):
    def reserve(n):
        return claim_holdout(tmp_path / "shared", development=[], confirmation=["x"], run_id=str(n))

    with ThreadPoolExecutor(max_workers=4) as workers:
        receipts = list(workers.map(reserve, range(4)))
    assert sum(r["fresh"] for r in receipts) == 1


@pytest.mark.parametrize("k", [1, 3, 64])
def test_teacher_probabilities_include_tail_and_argmax_is_not_truncated(k):
    rows = [torch.tensor([[1, 2, 0]])]
    teacher = torch.tensor([[[0.6, 0.2, 0.2], [0.2, 0.5, 0.3]]], dtype=torch.double)
    student = torch.tensor([[[0.1, 0.6, 0.3], [0.2, 0.6, 0.2]]], dtype=torch.double)
    ref = TeacherReference(rows, k)
    ref.capture(0, 0, teacher.log())
    ref.compare(0, 0, student.log())
    result = ref.metrics(rows)
    if k == 1:
        teacher = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.double)
        student = torch.tensor([[0.1, 0.9], [0.6, 0.4]], dtype=torch.double)
    expected = (teacher * (teacher / student).log()).sum(-1).mean().item()
    assert result["mean_teacher_kl"] == pytest.approx(expected, abs=1e-6)
    assert result["top1_agreement"] == 0.5 and result["tokens"] == 2


def test_teacher_checks_alignment_and_all_next_token_positions():
    rows = [torch.tensor([[0, 1, 2]])]
    ref = TeacherReference(rows, 1)
    logits = torch.zeros(1, 2, 3)
    ref.capture(0, 0, logits)
    with pytest.raises(ValueError, match="coverage"):
        ref.metrics(rows)
    ref.compare(0, 0, logits)
    assert ref.metrics(rows)["top1_agreement"] == 1
    with pytest.raises(ValueError, match="windows"):
        ref.metrics([rows[0].flip(-1)])
    with pytest.raises(ValueError, match="out-of-order"):
        ref.compare(0, 0, logits)


def test_exact_teacher_match_with_large_logit_offset():
    rows = [torch.tensor([[0, 1, 2]])]
    logits = torch.tensor([[[0.0, -1.0, -2.0], [1.0, 0.0, 0.0]]])
    ref = TeacherReference(rows, 1)
    ref.capture(0, 0, logits)
    ref.compare(0, 0, logits + 2**21)
    assert ref.metrics(rows)["mean_teacher_kl"] == pytest.approx(0, abs=1e-7)


def test_pooled_cache_uses_labelled_positions_and_token_weights():
    # A change at the last logit has no in-document label. The prefill does.
    zero = torch.zeros(3, 2)
    other = zero.clone()
    other[2, 1] = 10
    labels = torch.zeros(2, dtype=torch.long)
    assert _paired_scores(zero, other, labels)["mean_teacher_kl"] == 0
    other[0, 1] = 10
    drift = _paired_scores(zero, other, labels)
    assert drift["mean_teacher_kl"] > 1 and drift["top1_agreement"] == 0.5
    rows = [
        {"scored_tokens": 10, "mean_teacher_kl": 0.1, "top1_agreement": 0.5},
        {"scored_tokens": 90, "mean_teacher_kl": 0.0, "top1_agreement": 1.0},
    ]
    result = cache_fidelity(rows, CompressionConfig())
    assert result["passed"] and result["mean_teacher_kl"] == pytest.approx(0.01)
    assert result["top1_agreement"] == pytest.approx(0.95)
    assert not cache_fidelity(rows, CompressionConfig(min_cache_top1=0.96))["passed"]
    assert not cache_fidelity(rows, CompressionConfig(max_cache_kl=0.005))["passed"]


@pytest.mark.parametrize("count", [2, 40])
def test_confirmation_rejects_noisy_point_estimate_and_respects_document_weights(count):
    n = count // 2
    rows = {"test": [torch.ones(1, 9)] * n, "long_test": [torch.ones(1, 17)] * n}
    base = {k: {"document_nll": [2.0] * n} for k in rows}
    measured = {"test": {"document_nll": [1.96] * n}, "long_test": {"document_nll": [2.04] * n}}
    result = paired_quality(rows, base, measured, 0.02)
    assert result["increase"] == pytest.approx(0.0134226, abs=1e-6)
    assert result["upper_95"] > 0.02 and not result["passed"]
    assert paired_quality(rows, base, base, 0.02)["passed"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_teacher_kl", -1),
        ("max_cache_kl", float("nan")),
        ("teacher_top_k", 0),
        ("min_top1_agreement", 1.1),
        ("min_cache_top1", -0.01),
        ("max_cache_kl", None),
    ],
)
def test_invalid_gate(field, value):
    with pytest.raises(ValueError, match=field):
        CompressionConfig(**{field: value})


def test_ledger_compares_window_and_source_aliases_without_double_counting(tmp_path):
    ledger = tmp_path / "shared"
    first = claim_holdout(
        ledger,
        development=[],
        confirmation=["long", "short"],
        windows=["crop", "short"],
        run_id="jsonl",
    )
    assert first["fresh"] and first["documents"] == 2
    second = claim_holdout(ledger, development=[], confirmation=["crop"], run_id="frozen")
    assert second["overlap_count"] == 1 and second["previous_runs"] == ["jsonl"]
    other = claim_holdout(
        ledger,
        development=[],
        confirmation=["long"],
        windows=["new"],
        run_id="reseeded",
    )
    assert other["overlap_count"] == 1
    with pytest.raises(ValueError, match="overlap"):
        claim_holdout(
            ledger, development=["crop"], confirmation=["other"], windows=["crop"], run_id="overlap"
        )


@pytest.mark.parametrize("scored_tokens", [0, 63])
def test_locked_auto_cache_failure_does_not_substitute_dense(monkeypatch, scored_tokens):
    from rotquant import auto

    def probe(model, ids, policy, **kwargs):
        assert policy == "k4v4"
        return {
            "perplexity": 1,
            "scored_tokens": scored_tokens,
            "mean_teacher_kl": 0.1,
            "top1_agreement": 0.8,
        }

    monkeypatch.setattr(auto, "probe_runtime", probe)
    report = {"cache_plan": {"policy": "k4v4"}, "rejected": []}
    rows = {"test": [torch.ones(1, 8)], "long_test": [torch.ones(1, 128)]}
    auto._verify_cache(None, rows, report, CompressionConfig(), lambda: None, lambda _: None)
    assert report["rejected"] and not report["cache_fidelity"]["passed"]
    assert report["cache_plan"]["policy"] == "k4v4"


def test_memory_budget_includes_every_cache_replay():
    from rotquant.auto import _check_serving_memory

    trials = [
        {"peak_vram_bytes": 90, "cache_bytes": 19},
        {"peak_vram_bytes": 98, "cache_bytes": 9},
        {"peak_vram_bytes": 103, "cache_bytes": 20},
    ]
    report = {
        "cache_plan": {"cache_bytes": 20},
        "runtime": trials[0],
        "cache_windows": trials,
        "rejected": [],
    }
    _check_serving_memory(
        {"selection": {"estimated_bytes": 60}},
        report,
        CompressionConfig(max_vram=100, workspace_bytes=1),
    )
    assert report["projected_decode_peak_bytes"] == 109
    assert report["rejected"] == ["estimated_serving_bytes", "peak_vram_bytes"]
