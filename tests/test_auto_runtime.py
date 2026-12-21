"""Cache planning, fixed-prefix scoring, storage accounting and cleanup."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from rotquant import auto_runtime
from rotquant.auto_runtime import estimate_cache, probe_runtime


def _qwen(**options):
    return {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 32,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            **options,
        },
    }


def test_cache_plan_matches_resident_qwen_layout():
    config = _qwen()
    plan = estimate_cache(config, 4100, "auto")
    assert plan["estimated"] and plan["capacity_known"] and plan["policy"] == "k4v4"
    assert plan["recurrent_layers"] == 24 and plan["kv_layers"] == 8
    assert plan["recurrent_bytes"] == 51_904_704
    assert plan["fp16_cache_bytes"] == 186_253_504
    assert plan["kv_bytes"] == 36_558_784
    assert plan["cache_bytes"] == plan["k4v4_cache_bytes"] == 88_463_488
    assert estimate_cache(config, 4100, "fp16")["cache_bytes"] == plan["fp16_cache_bytes"]
    assert estimate_cache(config, 36, "auto")["policy"] == "fp16"
    assert estimate_cache(config, 36, "k4v4")["cache_bytes"] > 0
    json.dumps(plan, allow_nan=False)


def test_dense_unknown_and_unsupported_layouts():
    text = SimpleNamespace(
        model_type="llama",
        num_attention_heads=4,
        num_hidden_layers=2,
        hidden_size=64,
        num_key_value_heads=2,
        dtype=torch.float32,
        layer_types=["full_attention", "sliding_attention"],
        sliding_window=16,
    )
    plan = estimate_cache(text, 128, "auto")
    assert plan["policy"] == "fp16" and plan["k4v4_cache_bytes"] is None
    assert plan["cache_bytes"] == 128 * 2 * 2 * 16 * 2 * 4 + 8
    assert plan["recurrent_bytes"] == 0
    with pytest.raises(ValueError, match="k4v4"):
        estimate_cache(text, 128, "k4v4")
    for bad in (
        {},
        _qwen(layer_types=["linear_attention"] * 32),
        _qwen(layer_types=None, linear_value_head_dim=None),
        _qwen(layer_types=None, max_position_embeddings=64),
        _qwen(layer_types=["mamba"] * 32),
    ):
        unknown = estimate_cache(bad, 128, "auto")
        assert not unknown["capacity_known"] and unknown["cache_bytes"] is None
        assert unknown["reason"]
        with pytest.raises(ValueError, match="k4v4"):
            estimate_cache(bad, 128, "k4v4")
    for bad in (
        _qwen(layer_types=None, _attn_implementation="flash_attention_2"),
        _qwen(layer_types=None, head_dim=127),
    ):
        assert estimate_cache(bad, 128, "auto")["policy"] == "fp16"
        with pytest.raises(ValueError, match="k4v4"):
            estimate_cache(bad, 128, "k4v4")
    for context in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="context_length"):
            estimate_cache(text, context, "auto")
    with pytest.raises(ValueError, match="kv_cache"):
        estimate_cache(text, 128, "fake")


class _LegacyLM(torch.nn.Module):
    """Deterministic next-token scores and a shared legacy tuple cache."""

    config = SimpleNamespace(model_type="gpt2", n_head=1, n_embd=8, n_layer=1)

    def __init__(self):
        super().__init__()
        self.lengths = []

    def forward(self, input_ids, attention_mask, use_cache, past_key_values=None):
        assert use_cache
        old = 0 if past_key_values is None else past_key_values[0][0].size(1)
        stop = old + input_ids.size(1)
        assert attention_mask.shape == (1, stop) and attention_mask.all()
        self.lengths.append(stop)
        predictions = (input_ids + 1) % 8
        logits = torch.nn.functional.one_hot(predictions, 8).float() * 2
        data = torch.zeros(1, stop, 8)
        return SimpleNamespace(logits=logits, past_key_values=((data, data),))


def test_shifted_fixed_continuation_and_legacy_cache():
    model = _LegacyLM().eval()
    ids = torch.arange(8)[None]
    actual = probe_runtime(model, ids, "auto")
    assert model.lengths == [4, 5, 6, 7, 8]
    assert actual["prompt_tokens"] == actual["decode_tokens"] == 4
    assert actual["cache_bytes"] == 8 * 8 * 4
    assert actual["perplexity"] == pytest.approx(1 + 7 / math.exp(2))
    assert actual["dense_perplexity"] == actual["perplexity"]
    assert actual["top1_agreement"] == 1.0 and actual["mean_teacher_kl"] == 0.0
    assert actual["comparison"] == "identity"
    assert actual["peak_vram_bytes"] is None and actual["incremental_peak_bytes"] is None
    json.dumps(actual, allow_nan=False)
    for invalid in (ids[0], ids[:, :-1], ids.expand(2, -1), ids.float()):
        with pytest.raises(ValueError, match="input_ids"):
            probe_runtime(model, invalid, "fp16")
    with pytest.raises(ValueError, match="eval"):
        probe_runtime(model.train(), ids, "fp16")


def test_packed_cache_needs_a_label_after_the_first_decode(monkeypatch):
    model = _LegacyLM().eval()
    model.config = _qwen()
    settings = SimpleNamespace(
        joint=True, kv_cache="auto", max_vram=None, workspace_bytes=0,
        context_length=512, max_cache_kl=0.02, min_cache_top1=None,
    )

    def replay(model, ids, prompt, policy, check):
        logits = torch.zeros(ids.size(1) - prompt + 1, 2)
        packed = 0
        if policy != "fp16":
            # Neither prefill nor the unlabelled final output measures packed drift.
            logits[[0, -1], 1] = 10
            packed = ids.size(1) - 36
        return {"packed_tokens": packed, "cache_bytes": 1}, logits

    monkeypatch.setattr(auto_runtime, "_replay", replay)
    ids = torch.zeros(1, 39, dtype=torch.long)
    assert not auto_runtime.packed_window(ids, 38)
    assert auto_runtime.packed_window(ids, 39)
    short = probe_runtime(model, ids[:, :38], "k4v4")
    assert short["packed_tokens"] == 2 and short["decode_tokens"] == 1
    assert short["scored_tokens"] == 0
    assert short["mean_teacher_kl"] is short["top1_agreement"] is None
    with pytest.raises(ValueError, match="no paired cache targets"):
        auto_runtime.cache_fidelity([short], settings)
    plan, trials = auto_runtime.select_cache(model, ids[:, :38], settings, 0)
    assert plan["policy"] == "fp16" and all(t["status"] == "skipped" for t in trials[1:])

    valid = probe_runtime(model, ids, "k4v4")
    assert valid["decode_tokens"] == 2 and valid["scored_tokens"] == 1
    assert valid["perplexity"] > valid["dense_perplexity"]
    assert valid["mean_teacher_kl"] == 0 and valid["top1_agreement"] == 1
    _, trials = auto_runtime.select_cache(model, ids, settings, 0)
    assert all(t["scored_tokens"] == 1 and t["passed"] for t in trials[1:])


def test_cache_drift_weights_only_labelled_positions_that_read_packed_kv():
    # Two windows have one and three scored updates despite timing two and four.
    rows = []
    for n in (2, 4):
        dense = torch.zeros(n + 1, 2)
        packed = dense.clone()
        if n == 2:
            packed[1, 1] = 2
        scores = auto_runtime._paired_scores(
            dense, packed, torch.zeros(n, dtype=torch.long), packed_tokens=n + 1
        )
        rows.append(dict(scores, decode_tokens=n))
    settings = SimpleNamespace(max_cache_kl=0.1, min_cache_top1=None)
    pooled = auto_runtime.cache_fidelity(rows, settings)
    assert pooled["tokens"] == 4 and pooled["top1_agreement"] == 0.75
    assert pooled["mean_teacher_kl"] == pytest.approx(math.log(math.cosh(1)) / 4)
    assert not pooled["passed"]


def test_real_sliding_decode_matches_uncached_continuation():
    pytest.importorskip("transformers.models.mistral")
    from transformers import MistralConfig, MistralForCausalLM

    torch.manual_seed(11)
    cfg = MistralConfig(
        vocab_size=63,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        sliding_window=8,
        max_position_embeddings=128,
    )
    model = MistralForCausalLM(cfg).eval()
    ids = torch.randint(2, 61, (1, 64))
    result = probe_runtime(model, ids, "auto")
    with torch.inference_mode():
        logits = model(ids, use_cache=False).logits
        expected = torch.nn.functional.cross_entropy(logits[0, -17:-1].double(), ids[0, -16:]).exp()
    assert result["perplexity"] == pytest.approx(expected.item(), rel=1e-6)
    assert result["cache_storage"]["floating_dtypes"] == ["torch.float32"]
    assert result["policy"] == "fp16" and result["packed_tokens"] == 0
    assert 0 < result["cache_bytes"] < estimate_cache(cfg, 64, "auto")["cache_bytes"]
    with pytest.raises(ValueError, match="positions"):
        probe_runtime(model, ids.repeat(1, 3), "auto")


def _tiny():
    pytest.importorskip("transformers.models.qwen3_5")
    from scripts.preflight_packed_validation import tiny_model

    torch.manual_seed(7)
    return tiny_model(dtype=torch.float16)


def test_paired_qwen_storage_drift_and_stale_rope_state():
    model = _tiny()
    attn = model.model.language_model.layers[1].self_attn
    original = attn.config
    ids = torch.randint(1, 120, (1, 128))
    model.model.rope_deltas = sentinel = torch.tensor([[21]])
    plan = estimate_cache(model.config, 128, "auto")
    actual = probe_runtime(model, ids, "k4v4")
    assert model.model.rope_deltas is sentinel and attn.config is original
    assert actual["comparison"] == "paired" and not actual["estimated"]
    assert actual["decode_tokens"] == 16 and actual["prompt_tokens"] == 112
    assert actual["scored_tokens"] == 15
    assert actual["packed_tokens"] == 128 - 36
    assert actual["cache_storage"]["source_dtype"] == "torch.float16"
    assert 0 < actual["mean_teacher_kl"] < 0.1 and 0 <= actual["top1_agreement"] <= 1
    assert actual["cache_bytes"] < actual["dense"]["cache_bytes"] <= plan["fp16_cache_bytes"]
    assert actual["cache_bytes"] <= plan["cache_bytes"]
    assert actual["cache_storage"]["codes"] == (128 - 36) * 2 * 32
    assert 0 < actual["cache_storage"]["non_kv"] <= plan["recurrent_bytes"]
    for arm in (actual["selected"], actual["dense"]):
        assert arm["prefill_seconds"] > 0 and arm["decode_seconds"] > 0
        assert arm["decode_tokens_per_second"] == pytest.approx(16 / arm["decode_seconds"])
    model.model.rope_deltas = None
    fresh = probe_runtime(model, ids, "fp16")
    assert actual["dense_perplexity"] == pytest.approx(fresh["perplexity"])
    short = probe_runtime(model, ids[:, :12], "k4v4")
    assert short["packed_tokens"] == short["cache_storage"]["codes"] == 0
    json.dumps(actual, allow_nan=False)


def test_budget_abort_restores_packed_backend():
    model = _tiny()
    attn = model.model.language_model.layers[1].self_attn
    original = attn.config
    packed_calls = 0

    def check():
        nonlocal packed_calls
        if attn.config is not original:
            packed_calls += 1
            if packed_calls == 3:
                raise TimeoutError("budget")

    ids = torch.arange(1, 65)[None]
    with pytest.raises(TimeoutError, match="budget"):
        probe_runtime(model, ids, "k4v4", check_budget=check)
    assert attn.config is original and not model.training
    assert probe_runtime(model, ids, "fp16")["cache_bytes"] > 0
