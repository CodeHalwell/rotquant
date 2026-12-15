"""Physical KV residency, streamed attention and real hybrid generation."""
import inspect

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("transformers.models.qwen3_5")

from transformers.cache_utils import DynamicCache

from rotquant.kv_cache import KVQuantConfig, build_kv_rotation, quantize_kv
from rotquant.kv_runtime import RotatedKVLayer, cache_storage_bytes, packed_qwen_cache
from rotquant.quantize import QuantizedWeight
from scripts.preflight_packed_validation import tiny_model


def _dense_history(tensor, config, value):
    """Independent oracle: reconstruct the packed middle in the source basis."""
    result = tensor.clone()
    start = config.sink_tokens
    end = tensor.shape[2] - config.recent_window
    if start < end:
        rotation = build_kv_rotation(tensor.shape[-1], config, value=value)
        middle = quantize_kv(tensor[:, :, start:end], rotation, config, value=value,
                             sink_tokens=0, recent_window=0)
        result[:, :, start:end] = middle.dequantize(original_basis=True)
    return result.repeat_interleave(3, dim=1)


@pytest.mark.parametrize("sinks,recent", [(0, 0), (3, 4), (2, 0), (0, 6)])
def test_streamed_gqa_matches_independent_dense_oracle_as_rows_age(sinks, recent):
    torch.manual_seed(101)
    keys, values = torch.randn(2, 2, 2, 24, 32)
    query = torch.randn(2, 6, 1, 32)
    cfg = KVQuantConfig(key_bits=3, value_bits=4, group_size=13, rotation_block=16,
                        sink_tokens=sinks, recent_window=recent)
    layer = RotatedKVLayer(cfg, page_size=5)
    for end in range(1, 25):
        layer.update(keys[:, :, end - 1:end], values[:, :, end - 1:end])
        if end not in (1, 4, 8, 12, 21, 24):
            continue
        k = _dense_history(keys[:, :, :end], cfg, False)
        v = _dense_history(values[:, :, :end], cfg, True)
        mask = torch.ones(2, 1, 1, end, dtype=torch.bool)
        if end >= 12:
            # An entirely masked first page must not poison later pages.
            mask[0, ..., :8] = False
        if end == 24:
            mask = torch.zeros_like(mask, dtype=torch.float32).masked_fill_(~mask, -torch.inf)
        expected = F.scaled_dot_product_attention(query, k, v, mask)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = layer.attend(query, 32 ** -0.5, mask)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        assert layer.get_seq_length() == end
        assert layer.keys is None and layer.values is None
    layer.reset()
    assert layer.get_seq_length() == 0 and not layer.pages
    assert layer.sinks is None and layer.recent is None


def test_tiers_do_not_pin_prefill_and_decode_only_unpacks_bounded_pages(monkeypatch):
    from types import SimpleNamespace

    cfg = KVQuantConfig(bits=4, group_size=16, sink_tokens=3, recent_window=4)
    layer = RotatedKVLayer(cfg, page_size=17)
    keys, values = torch.randn(2, 1, 2, 257, 32, dtype=torch.float16)
    layer.update(keys, values)
    cache = SimpleNamespace(layers=[layer])
    report = cache_storage_bytes(cache)
    assert report["exact_tiers"] == 7 * 2 * 2 * 32 * 2
    assert report["codes"] == 250 * 2 * 2 * 32 // 2
    assert report["scales"] == 250 * 2 * 2 * 2 * 2
    assert report["rotation_and_codebook"] == 2 * 32 + (16 + 15) * 4
    assert report["total"] < keys.numel() * 2
    for pair in (layer.sinks, layer.recent):
        for item in pair:
            assert item.untyped_storage().data_ptr() != keys.untyped_storage().data_ptr()

    seen = []
    original = QuantizedWeight.dequantize

    def checked(weight):
        seen.append(weight.out_features // 2)
        return original(weight)

    monkeypatch.setattr(QuantizedWeight, "dequantize", checked)
    layer.update(keys[:, :, :1], values[:, :, :1])
    layer.attend(torch.randn(1, 4, 1, 32), 32 ** -0.5)
    assert max(seen) <= 17
    assert sum(seen) == 2 * 251
    with pytest.raises(ValueError, match="single-token"):
        layer.update(keys[:, :, :2], values[:, :, :2])
    assert layer.get_seq_length() == 258


def _run(model, ids, cache):
    keyword = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    outputs = []
    with torch.inference_mode():
        for part in (ids[:, :128], *ids[:, 128:].split(1, dim=1)):
            result = model(input_ids=part, use_cache=True, logits_to_keep=1, **{keyword: cache})
            outputs.append(result.logits[:, -1].float())
    return torch.cat(outputs)


@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_hybrid_qwen_keeps_prefill_recurrent_state_and_precision_endpoint(backend):
    torch.manual_seed(13)
    model = tiny_model()
    model.set_attn_implementation(backend)
    attention = model.model.language_model.layers[1].self_attn
    original_config = attention.config
    ids = torch.randint(1, 120, (1, 136))
    source = DynamicCache(config=model.config)
    expected = _run(model, ids, source)
    baseline = cache_storage_bytes(source)
    assert baseline["non_kv"] > 0
    errors = {}
    for bits in (2, 4, 8):
        cfg = KVQuantConfig(bits=bits, group_size=16, sink_tokens=2, recent_window=4)
        with packed_qwen_cache(model, cfg, page_size=23) as cache:
            actual = _run(model, ids, cache)
            assert cache.get_seq_length() == ids.shape[1]
            assert torch.equal(actual[0], expected[0])
            assert cache.layers[0] is not source.layers[0]
            report = cache_storage_bytes(cache)
            assert report["non_kv"] == baseline["non_kv"]
            assert report["total"] < baseline["total"]
            errors[bits] = F.kl_div(actual[1:].double().log_softmax(-1),
                                    expected[1:].double().softmax(-1), reduction="batchmean")
        assert attention.config is original_config
    assert errors[8] < 1e-4
    assert 0 < errors[8] < errors[4] < errors[2]


def test_generate_explicit_cache_retains_only_packed_middle_and_exact_tiers():
    torch.manual_seed(29)
    model = tiny_model()
    ids = torch.arange(1, 65).unsqueeze(0)
    keyword = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    cfg = KVQuantConfig(sink_tokens=4, recent_window=8)
    with packed_qwen_cache(model, cfg, page_size=11) as cache:
        output = model.generate(input_ids=ids, min_new_tokens=4, max_new_tokens=4,
                                do_sample=False, return_dict_in_generate=True, **{keyword: cache})
        assert output.sequences.shape == (1, 68)
        # The sampled final token hasn't itself been through the model.
        assert int(cache.get_seq_length()) == 67
        assert len(cache.layers[1].pages) == 5
        assert cache_storage_bytes(cache)["exact_tiers"] == 12 * 2 * 2 * 32 * 4


@torch.inference_mode()
def test_real_probe_suffix_projection_matches_native_causal_attention():
    from scripts.probe_kv_qwen35 import _project

    torch.manual_seed(23)
    model = tiny_model()
    model.set_attn_implementation("sdpa")
    text = model.model.language_model
    layer = text.layers[1]
    attn = layer.self_attn
    hidden = torch.randn(1, 65, attn.config.hidden_size)
    positions = torch.arange(65).view(1, 1, -1).expand(3, -1, -1)
    native, _ = attn(layer.input_layernorm(hidden), text.rotary_emb(hidden, positions), None)
    queries, keys, values, gate = _project(layer, text.rotary_emb, hidden, 4)
    for idx, q in enumerate(queries.split(1, 2)):
        # Independent dense oracle using the real invocation's causal prefix.
        stop = 62 + idx
        k = keys[:, :, :stop].repeat_interleave(attn.num_key_value_groups, dim=1)
        v = values[:, :, :stop].repeat_interleave(attn.num_key_value_groups, dim=1)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        actual = attn.o_proj(y * gate[:, idx:idx+1])
        torch.testing.assert_close(actual, native[:, stop-1:stop], atol=2e-6, rtol=2e-5)


@torch.inference_mode()
def test_paired_layer_stream_matches_native_dense_and_packed_model_replay():
    from scripts.probe_kv_mixed import CONFIG, PAGE_SIZE, _check_device, _metrics, _stream

    torch.manual_seed(11)
    model = tiny_model()
    model.set_attn_implementation("sdpa")
    text = model.model.language_model
    ids = torch.randint(1, 120, (1, 132))
    hidden, storage = _stream(text.config, text.embed_tokens(ids), text.rotary_emb,
                              lambda i: text.layers[i], 128)
    actual = model.lm_head(text.norm(hidden))
    dense = DynamicCache(config=model.config)
    expected_dense = _run(model, ids, dense)[1:]
    with packed_qwen_cache(model, CONFIG, page_size=PAGE_SIZE) as packed:
        expected_packed = _run(model, ids, packed)[1:]
        assert storage["packed"] == cache_storage_bytes(packed)
    assert storage["dense"] == cache_storage_bytes(dense)
    torch.testing.assert_close(actual[0], expected_dense, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual[1], expected_packed, atol=2e-6, rtol=2e-5)
    stats = _metrics(actual)
    assert len(stats["per_query_kl"]) == 4 and stats["mean_teacher_kl"] > 0
    assert _check_device("cpu")["gaussian_grid_roundtrip"]


def test_mixed_replay_binds_manifest_and_frozen_tokens(monkeypatch, tmp_path):
    from scripts import probe_kv_mixed as probe

    def calibration(digest):
        return lambda root: (None, {"token_ids_sha256": digest})

    monkeypatch.setattr(probe, "_calibration", calibration("changed"))
    with pytest.raises(ValueError, match="same frozen"):
        probe.replay(tmp_path, tmp_path, "cpu")
    monkeypatch.setattr(probe, "_calibration", calibration(probe.TOKEN_DIGEST))
    monkeypatch.setattr(probe, "_check_device", lambda device: {})
    seen = []

    def capture(paths, *, expected):
        seen.append(expected["w4"])
        raise ValueError("checkpoint not present")

    monkeypatch.setattr(probe, "Bank", capture)
    with pytest.raises(ValueError, match="not present"):
        probe.replay(tmp_path, tmp_path, "cpu")
    with pytest.raises(ValueError, match="not present"):
        probe.replay(tmp_path, tmp_path, "cpu", expected_manifest_sha256="0" * 64)
    assert seen == [probe.MANIFEST, "0" * 64]


def test_reject_unsupported_modes_and_restore_config_after_error():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    model = tiny_model()
    attention = model.model.language_model.layers[1].self_attn
    original_config = attention.config
    original_routes = set(qwen.ALL_ATTENTION_FUNCTIONS)
    invalid = KVQuantConfig(scale_bits=8)
    with pytest.raises(ValueError, match="FP16 scales"), packed_qwen_cache(model, invalid):
        pytest.fail("invalid cache format accepted")
    with pytest.raises(NotImplementedError, match="beam search"), packed_qwen_cache(model) as cache:
        cache.reorder_cache(torch.tensor([0]))
    assert attention.config is original_config
    assert set(qwen.ALL_ATTENTION_FUNCTIONS) == original_routes
