"""Regression checks for adaptive resident KV page allocation."""

from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("transformers.models.qwen3_5")

from rotquant.auto_runtime import estimate_cache
from rotquant.cli import parser
from rotquant.kv_adaptive import AdaptiveKVConfig, _allocate
from rotquant.kv_cache import KVQuantConfig, build_kv_rotation, quantize_kv
from rotquant.kv_runtime import RotatedKVLayer, cache_precision, cache_storage_bytes


def _config(dim=32):
    return {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": dim,
        "layer_types": ["full_attention"],
    }


def test_serialised_policy_hard_cap_and_unsupported_models():
    args = parser().parse_args(["compress", "test", "--kv-cache", "adaptive"])
    plan = estimate_cache(_config(), 4100, args.kv_cache)
    assert plan["policy"] == "adaptive"
    config = AdaptiveKVConfig(**plan["packed_qwen_cache"])
    assert config == AdaptiveKVConfig(**json.loads(json.dumps(asdict(config))))
    assert plan["cache_bytes"] < plan["k4v4_cache_bytes"] < plan["fp16_cache_bytes"]
    layer = RotatedKVLayer(config, 256)
    layer.update(*torch.randn(2, 1, 2, 4100, 32, dtype=torch.float16))
    cache = SimpleNamespace(layers=[layer])
    report = cache_storage_bytes(cache)
    assert report["total"] == plan["cache_bytes"]
    assert report["rotation_and_codebook"] == 64 + 4 * (7 + 15 + 31)
    assert report["codes"] == cache_precision(cache)["code_bytes"]
    assert report["scales"] == 4064 * 2 * 2 * 2
    with pytest.raises(ValueError, match="adaptive"):
        estimate_cache(_config(dim=24), 4100, "adaptive")
    with pytest.raises(ValueError, match="adaptive"):
        estimate_cache(dict(_config(), model_type="llama"), 4100, "adaptive")


@pytest.mark.parametrize(
    "bad",
    [{"target_bits": x} for x in (1, 4.1, float("nan"), True, None)]
    + [
        {"sample_tokens": 0},
        {"sample_tokens": True},
        {"key_bits": 3},
        {"value_bits": 2},
        {"bits": 3},
    ],
)
def test_reject_invalid_or_ambiguous_settings(bad):
    with pytest.raises(ValueError):
        AdaptiveKVConfig(**bad)


def _oracle(data, pages, *, value):
    """Repack each page independently in its assigned width and source basis."""
    result = data.clone()
    start = pages.config.sink_tokens
    for pair in pages.pages:
        weight = pair[int(value)]
        stop = start + weight.out_features // (pages.batch * pages.heads)
        cfg = KVQuantConfig(
            bits=weight.packed.bits,
            group_size=pages.config.group_size,
            rotation_block=pages.config.rotation_block,
            seed=pages.config.seed,
        )
        rotation = build_kv_rotation(pages.dim, cfg, value=value)
        chunk = quantize_kv(data[:, :, start:stop], rotation, cfg, value=value)
        result[:, :, start:stop] = chunk.dequantize(original_basis=True)
        start = stop
    assert start == data.size(2) - pages.config.recent_window
    return result.repeat_interleave(2, dim=1)


@pytest.mark.parametrize("target", [2, 2.75, 3, 3.375, 4])
def test_page_widths_locked_on_append_and_exact_reconstructed_attention(target):
    generator = torch.Generator().manual_seed(8)
    cfg = AdaptiveKVConfig(
        target_bits=target, rotation_block=16, group_size=13, sink_tokens=2, recent_window=5
    )
    layer = RotatedKVLayer(cfg, page_size=8)
    cache = SimpleNamespace(layers=[layer])
    assert cache_precision(cache)["code_bits_per_element"] is None
    keys, values = torch.randn(2, 2, 2, 64, 32, generator=generator)
    keys[:, :, 2:10] *= 0.02
    keys[:, :, 10:18] *= 6
    queries = torch.randn(2, 4, 1, 32, generator=generator)
    layer.update(keys[:, :, :42], values[:, :, :42])
    frozen = [[(w.packed.bits, w.packed.data.clone()) for w in page] for page in layer.pages]
    for i in range(42, 64):
        layer.update(keys[:, :, i : i + 1], values[:, :, i : i + 1])
        hist = cache_precision(cache)
        assert 2 <= hist["code_bits_per_element"] <= target
        assert sum(hist["key_layer_tokens"].values()) == 2 * (i + 1 - 7)
        assert hist["code_bytes"] == cache_storage_bytes(cache)["codes"]
    if target == 3:
        assert set(hist["key_layer_tokens"]) == {"2", "3", "4"}
        assert layer.pages[0][0].packed.bits < layer.pages[1][0].packed.bits
    for old_page, new_page in zip(frozen, layer.pages):
        for (width, words), weight in zip(old_page, new_page):
            assert weight.packed.bits == width
            assert torch.equal(weight.packed.data[: words.numel()], words)
    mask = torch.ones(2, 1, 1, 64, dtype=torch.bool)
    mask[0, :, :, :11] = False
    expected = F.scaled_dot_product_attention(
        queries, _oracle(keys, layer, value=False), _oracle(values, layer, value=True), mask
    )
    torch.testing.assert_close(
        layer.attend(queries, 32**-0.5, mask), expected, atol=2e-6, rtol=2e-5
    )
    layer.reset()
    assert cache_storage_bytes(cache)["total"] == 0


def test_exact_tier_only_and_bad_alignment():
    cfg = AdaptiveKVConfig(sink_tokens=4, recent_window=4)
    layer = RotatedKVLayer(cfg, 16)
    with pytest.raises(ValueError, match="32-bit"):
        layer.update(*torch.randn(2, 1, 1, 10, 16))
    layer.update(*torch.randn(2, 1, 1, 8, 32))
    assert layer.pages == []
    layer.update(*torch.randn(2, 1, 1, 1, 32))
    assert len(layer.pages) == 1 and layer.pages[0][0].out_features == 1


def test_nonlinear_upgrade_and_nonfinite_errors():
    assert _allocate([[12, 13, 0], [1, 0.9, 0.8]], 3) == [(4, 2)]
    with pytest.raises(ValueError, match="nonfinite"):
        _allocate([[float("nan"), 3, 1], [1, 1, 1]], 3)


def test_probe_queries_favour_attended_pages_and_respect_masks():
    cfg = AdaptiveKVConfig(sink_tokens=2, recent_window=4, group_size=32)
    generator = torch.Generator().manual_seed(3)
    keys, values = torch.randn(2, 1, 1, 38, 32, generator=generator)
    # Equal projection statistics across all four pages. Only Q identifies
    # which of these pages should be promoted at the same byte limit.
    keys[:, :, 2:34] = keys[:, :, 2:10].clone().repeat(1, 1, 4, 1)
    keys[:, :, 10:18].neg_()
    values[:, :, 2:34] = values[:, :, 2:10].clone().repeat(1, 1, 4, 1)
    q = keys[:, :, 11:12].repeat(1, 2, 4, 1) * 10
    first = RotatedKVLayer(cfg, 8)
    first.update(keys, values, prefill_queries=q)
    widths = [tuple(w.packed.bits for w in page) for page in first.pages]
    assert widths[1] == (4, 4)
    mask = torch.ones(1, 1, 4, keys.size(2), dtype=torch.bool)
    mask[..., 10:18] = False
    mask[..., 0, :] = False
    second = RotatedKVLayer(cfg, 8)
    second.update(keys, values, prefill_queries=q, attention_mask=mask)
    assert sum(w.packed.bits for w in second.pages[1]) < sum(widths[1])
    bias = torch.zeros_like(mask, dtype=torch.float32).masked_fill_(~mask, -torch.inf)
    third = RotatedKVLayer(cfg, 8)
    third.update(keys, values, prefill_queries=q, attention_mask=bias)
    assert all(
        torch.equal(a.packed.data, b.packed.data)
        for left, right in zip(second.pages, third.pages)
        for a, b in zip(left, right)
    )


@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_adaptive_route_uses_only_prompt_queries_and_restores_model(backend, monkeypatch):
    import inspect

    import rotquant.kv_adaptive as adaptive
    from rotquant.kv_runtime import packed_qwen_cache
    from scripts.preflight_packed_validation import tiny_model

    torch.manual_seed(18)
    model = tiny_model()
    model.set_attn_implementation(backend)
    query_lengths = []
    score = adaptive._salience

    def record(keys, query, *args, **kwargs):
        query_lengths.append(query.size(-2))
        return score(keys, query, *args, **kwargs)

    monkeypatch.setattr(adaptive, "_salience", record)
    cfg = AdaptiveKVConfig(sink_tokens=2, recent_window=4)
    ids = torch.randint(1, 120, (1, 65))
    keyword = (
        "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    )
    attention = model.model.language_model.layers[1].self_attn
    original = attention.config
    with torch.inference_mode():
        source = model(input_ids=ids[:, :64], use_cache=False).logits
    with packed_qwen_cache(model, cfg, page_size=8) as cache:
        layer = cache.layers[1]
        first = model(input_ids=ids[:, :64], use_cache=True, **{keyword: cache})
        torch.testing.assert_close(first.logits, source, rtol=0, atol=0)
        assert layer.pending_middle == 0 and len(layer.pages) == 8
        decoded = model(input_ids=ids[:, 64:], use_cache=True, **{keyword: cache})
        assert torch.isfinite(decoded.logits).all()
        assert layer.get_seq_length() == 65
        assert layer.capture_queries
        assert query_lengths == [64]
    assert attention.config is original and not layer.capture_queries
