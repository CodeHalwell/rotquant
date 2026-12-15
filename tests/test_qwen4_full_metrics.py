"""Full Qwen4 paired quality, actual routed dispatch, cache and timing regression checks."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from scripts import qwen4_full_metrics as qm
from scripts.qwen4_full_context import _NGramLookup


def test_table_control_keeps_experts_fixed_and_restores_lookup(tmp_path, monkeypatch):
    monkeypatch.setattr(qm, "_LAYERS", 1)
    table = torch.nn.Embedding(10, 2)
    lookup = _NGramLookup(table, "cpu", torch.float32, 2)
    ple = SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=lookup))
    model = SimpleNamespace(text=SimpleNamespace(layers=[None, SimpleNamespace(ple=ple)]))
    docs = [torch.tensor([1, 2, 4])]
    rows = {"ple_row_ids": torch.tensor([4]), "ple_row_weights": torch.ones(1, 2)}
    branches = [object()]
    ref = {
        "nll": torch.zeros(1, 2),
        "ids": torch.arange(8).repeat(1, 3, 1),
        "scores": torch.full((1, 3, 8), 0.125),
    }
    trial = {**ref, "nll": ref["nll"] + 0.25, "input_ids": torch.stack(docs)}
    qm.save_file(trial, tmp_path / "routes.safetensors")

    def score(m, d, b):
        assert m is model and d is docs and b is branches
        assert torch.equal(lookup(torch.tensor([4])), torch.ones(1, 2))
        return ref, None

    monkeypatch.setattr(qm, "_score", score)
    qm.compare_ngram(model, docs, branches, tmp_path, rows, ref)
    report = json.loads((tmp_path / "ngram-control.json").read_bytes())
    assert report["original_table_to_packed"]["delta_nll"] == 0.25
    assert lookup.lookup is table
    with pytest.raises(ValueError, match="same held-out"):
        qm.compare_ngram(model, [docs[0] + 1], branches, tmp_path, rows, ref)


def test_perplexity_uses_paired_document_nll():
    source = torch.tensor([[1.0, 3.0], [4.0, 6.0]])
    result = qm._paired(source, source + 0.25)
    assert result["targets"] == 4
    assert result["teacher_ppl"] == pytest.approx(math.exp(3.5))
    assert result["ppl"] == pytest.approx(math.exp(3.75))
    assert result["ppl_change_percent"] == pytest.approx(100 * math.expm1(0.25))
    assert result["paired_bootstrap"]["delta_nll_ci95"] == [0.25, 0.25]
    with pytest.raises(ValueError, match="paired"):
        qm._paired(source, source * float("nan"))


def test_routes_count_every_slot_and_distinguish_sets_from_order(monkeypatch):
    monkeypatch.setattr(qm, "_LAYERS", 2)
    ids = torch.arange(8).repeat(2, 3, 1)
    scores = torch.full_like(ids, 1 / 8, dtype=torch.float32)
    before = {"ids": ids, "scores": scores}
    after = {"ids": ids.clone(), "scores": scores.clone()}
    after["ids"][0] = ids[0].flip(-1)
    after["ids"][1, :, 0] = 42
    drift = qm._drift(before, after)
    assert drift["layers"][0]["top1_agreement"] == 0
    assert drift["layers"][0]["unchanged_set"] == 1
    assert drift["layers"][1]["mean_total_variation"] == 1 / 8
    assert drift["decisions"] == 48 and drift["retained"] == 45
    assert drift["top8_overlap"] == 45 / 48
    after["ids"][1, :, 0] = 1
    with pytest.raises(ValueError, match="choices"):
        qm._drift(before, after)


def test_validation_disallows_overlapping_prompt_and_changed_pairing(monkeypatch):
    monkeypatch.setattr(qm, "_LAYERS", 1)
    docs = [torch.arange(128) + i for i in range(8)]
    prompt = docs[-1] + 1
    baseline = {
        "ids": torch.arange(8).repeat(1, 1024, 1),
        "scores": torch.full((1, 1024, 8), 1 / 8),
        "nll": torch.zeros(8, 127),
        "input_ids": torch.stack(docs),
    }
    rows = qm._validate(docs, baseline, prompt)
    assert torch.equal(rows[-1], prompt)
    with pytest.raises(ValueError, match="repeated"):
        qm._validate(docs, baseline, docs[-1])
    with pytest.raises(ValueError, match="differ"):
        qm._validate(docs[::-1], baseline, prompt)


def test_capture_restores_plain_fused_callables_on_failure(monkeypatch):
    monkeypatch.setattr(qm, "_LAYERS", 2)
    branches = [SimpleNamespace(experts=lambda x, ids, scores: x) for _ in range(2)]
    originals = [b.experts for b in branches]
    with pytest.raises(RuntimeError, match="routing call"), qm._capture(branches):
        branches[1].experts(None, torch.zeros((128, 8), dtype=torch.long), torch.zeros((128, 8)))
    assert [b.experts for b in branches] == originals


@torch.inference_mode()
def test_live_qwen_cache_with_ple_and_sparse_attention(monkeypatch):
    from test_qwen4_full_context import CONFIG, IDS, qwen

    from scripts.qwen4_full_context import _TextLM

    monkeypatch.setattr(qm, "_LAYERS", 4)
    monkeypatch.setattr(qm, "_VOCAB", CONFIG["vocab_size"])
    monkeypatch.setattr(qm, "_WIDTH", IDS.size(1))
    cfg = qwen.Qwen4MoeTextConfig(
        **{**CONFIG, "num_experts": 9, "num_experts_per_tok": 8}, attn_implementation="eager"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        ref = qwen.Qwen4MoeForCausalLM(cfg).eval()
    model = _TextLM(ref.model, ref.lm_head).eval()
    branches = [layer.mlp for layer in ref.model.layers]
    originals = [b.experts for b in branches]
    docs = [IDS[0], IDS[0].flip(0)]
    receipt, tail = qm._score(model, docs, branches)
    assert [b.experts for b in branches] == originals
    assert receipt["ids"].shape == (4, 26, 8)
    assert receipt["nll"].shape == (2, 12)
    logits, cache = model(IDS, use_cache=True)
    torch.testing.assert_close(
        receipt["nll"][0], F.cross_entropy(logits[0, :-1], IDS[0, 1:], reduction="none")
    )
    parity = qm._parity(model, docs[0], tail)
    assert parity["relative_rmse"] < 5e-5
    assert parity["argmax_matches"] == 8
    assert parity["cache"]["kv_layers"] == 1
    assert parity["cache"]["recurrent_layers"] == 3
    assert parity["cache"]["indexer_tensor_bytes"] > 0
    with pytest.raises(RuntimeError, match="history"):
        qm._check_cache(cache, docs[0].flip(0))
    cache.layers[2].cumulative_length_linear.sub_(1)
    with pytest.raises(RuntimeError, match="advance"):
        qm._check_cache(cache, docs[0])


def test_timing_uses_only_generated_ids_and_fresh_requests(monkeypatch):
    monkeypatch.setattr(qm, "_VOCAB", 16)
    monkeypatch.setattr(qm, "_UPDATES", 3)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 77)
    clock = iter([0.0, 1.0, 10.0, 11.0, 12.0, 16.0, 18.0, 20.0, 23.0, 24.0, 27.0, 29.0])
    monkeypatch.setattr(qm.time, "perf_counter", lambda: next(clock))
    calls = []

    def model(ids, cache, use_cache):
        assert use_cache
        if cache is None:
            cache = []
            calls.append(cache)
        cache.extend(ids.flatten().tolist())
        return F.one_hot(ids + 1, num_classes=16).float(), cache

    def check(cache, consumed):
        assert cache == consumed.tolist()
        return {"length": len(cache)}

    monkeypatch.setattr(qm, "_check_cache", check)
    result = qm._timing(model, torch.tensor([2, 4, 6]))
    assert calls == [[2, 4, 6, 7, 8, 9]] * 4
    assert result["median_decode_tokens_per_second"] == 1.0
    assert result["median_prefill_tokens_per_second"] == 1.5
    assert result["identical_tokens"]
    assert len(result["rounds"]) == 3


def test_unrequested_or_replaced_cache_fails(monkeypatch):
    monkeypatch.setattr(qm, "_VOCAB", 3)

    def model(*_, **kwargs):
        return torch.ones(1, 1, 3), object()

    with pytest.raises(RuntimeError, match="replaced"):
        qm._forward(model, torch.tensor([1]), object(), True)
    with pytest.raises(RuntimeError, match="unexpected"):
        qm._forward(model, torch.tensor([1]))
