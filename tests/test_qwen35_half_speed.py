"""Offline checks of the unquantised hybrid decode control."""

import json
from types import SimpleNamespace

import pytest
import torch

from scripts import qwen35_half_speed as speed


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@torch.inference_mode()
def test_tiny_sharded_text_weights_and_cache(tmp_path, monkeypatch, precision):
    tf = pytest.importorskip("transformers.models.qwen3_5")
    safetensors = pytest.importorskip("safetensors.torch")
    config = {
        "vocab_size": 67,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "layer_types": ["linear_attention", "full_attention"],
        "tie_word_embeddings": True,
        "eos_token_id": 66,
        "pad_token_id": 0,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        tiny = tf.Qwen3_5ForCausalLM(tf.Qwen3_5TextConfig(**config))
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}))
    items = list(tiny.model.state_dict().items())
    shards = {}
    for i in range(2):
        state = {speed.PREFIX + name: t.bfloat16() for name, t in items[i::2]}
        state[f"mtp.{i}"] = torch.ones(1)
        path = tmp_path / f"{i}.safetensors"
        safetensors.save_file(state, path)
        shards[path.name] = speed.digest(path)
    monkeypatch.setattr(speed, "SHARDS", shards)
    monkeypatch.setattr(speed, "PARAMETERS", sum(t.numel() for t in tiny.model.parameters()))
    monkeypatch.setattr(speed, "UPDATES", 4)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    device = torch.device("cpu")
    model, formats = speed._load(tmp_path, device, speed.DTYPES[precision])
    assert formats == {"torch.bfloat16": speed.PARAMETERS}
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.lm_head.weight.dtype == speed.DTYPES[precision]
    result = speed._timing(model, torch.arange(12))
    json.dumps(result, allow_nan=False)
    assert result["identical_tokens"] and len(result["rounds"]) == 3
    run = result["rounds"][0]
    assert len(run["generated_ids"]) == 4 and run["peak_allocated_bytes"] == 123
    assert run["cache"]["length"] == 16
    assert run["cache"]["kv_layers"] == run["cache"]["recurrent_layers"] == 1
    assert run["cache"]["kv_tensor_bytes"] > 0 and run["cache"]["recurrent_tensor_bytes"] > 0
    if precision == "fp16":
        _check_fast_dispatch(model, monkeypatch, run["generated_ids"])
    (tmp_path / "0.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        speed._load(tmp_path, device, speed.DTYPES[precision])


def test_wrong_prompt_and_replaced_cache_rejected(tmp_path):
    path = tmp_path / "records.json"
    path.write_text(json.dumps([{"split": "calibration", "row": 15, "ids": [0] * 128}]))
    with pytest.raises(ValueError, match="prompt"):
        speed._prompt(path)
    with pytest.raises(RuntimeError, match="replaced"):
        speed._forward(lambda **kw: SimpleNamespace(cache=object()), torch.tensor([0]), object())


def _check_fast_dispatch(model, monkeypatch, baseline):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from scripts import qwen4_speed_recurrent as step

    original = qwen.torch_recurrent_gated_delta_rule
    prompt = torch.arange(12)
    # An unsupported CPU layout must never produce a fast benchmark result.
    with pytest.raises(RuntimeError, match="without fallback"):
        speed._fast_timing(model, prompt)
    assert qwen.torch_recurrent_gated_delta_rule is original

    def launch(q, k, v, g, beta, state, final, normalize):
        assert q.size(1) == 1 and state is not None and final and normalize
        return original(q, k, v, g, beta, state, final, normalize)

    monkeypatch.setattr(step, "_supported", lambda *args: True)
    monkeypatch.setattr(step, "_launch", launch)
    timing = speed._fast_timing(model, prompt)
    assert timing["recurrent_dispatch"] == {
        "backend": "scripts.qwen4_speed_recurrent",
        "includes_warmup": True,
        "expected_per_request": 4,
        "fused": 16,
        "fallback": 0,
    }
    assert all(r["generated_ids"] == baseline for r in timing["rounds"])
    assert qwen.torch_recurrent_gated_delta_rule is original
    with pytest.raises(RuntimeError, match="synthetic"), speed._accelerated():
        raise RuntimeError("synthetic")
    assert qwen.torch_recurrent_gated_delta_rule is original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_triton_fp16_qwen35_grouped_recurrence():
    pytest.importorskip("triton")
    qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    gen = torch.Generator(device="cuda").manual_seed(31)

    def sample(*shape):
        return torch.randn(*shape, generator=gen, device="cuda")

    q, k, v = sample(1, 1, 64, 128).half().split((16, 16, 32), dim=2)
    initial = sample(1, 32, 128, 128)
    args = (
        q,
        k,
        v,
        -sample(1, 1, 32).abs(),
        sample(1, 1, 32).sigmoid().half(),
        initial,
        True,
        True,
    )
    expected, state = qwen.torch_recurrent_gated_delta_rule(*args)
    with speed._accelerated() as counts:
        actual, updated = qwen.torch_recurrent_gated_delta_rule(*args)
    assert counts == {"fused": 1, "fallback": 0}
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=3e-6)
    torch.testing.assert_close(updated, state, rtol=2e-5, atol=3e-6)


def test_paired_order_uses_all_rounds_and_surfaces_divergence(monkeypatch):
    calls = []

    def timing(label):
        def perform(model, prompt):
            calls.append(label)
            values = (1, 3, 51) if len(calls) < 3 else (2, 50, 100)
            return {
                "identical_tokens": True,
                "median_decode_tokens_per_second": values[1],
                "rounds": [
                    {
                        "prefill_tokens_per_second": v * 2,
                        "decode_tokens_per_second": v,
                        "generated_ids": [label],
                    }
                    for v in values
                ],
            }

        return perform

    monkeypatch.setattr(speed, "_timing", timing(0))
    monkeypatch.setattr(speed, "_fast_timing", timing(1))
    report = speed._paired(None, None)
    assert calls == [0, 1, 1, 0]
    assert report["median_tokens_per_second"]["reference"] == {"prefill": 53, "decode": 26.5}
    assert not report["all_tokens_equal"]


def test_recurrent_cache_without_a_token_counter_requires_live_state():
    layer = SimpleNamespace(has_previous_state=[False])
    cache = SimpleNamespace(layers=[layer], get_seq_length=lambda: 10)
    config = SimpleNamespace(num_hidden_layers=1, layer_types=["linear_attention"])
    with pytest.raises(ValueError, match="recurrent cache state"):
        speed._cache(cache, config, 10, torch.device("cpu"))
