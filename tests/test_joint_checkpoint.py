"""Joint serving and entropy projection integrity across a checkpoint boundary."""

from __future__ import annotations

import copy

import pytest
import torch

from rotquant.checkpoint import load_packed_model, save_packed_checkpoint, verify_checkpoint
from rotquant.entropy_linear import EntropyLinear
from rotquant.format import FormatValidationError, validate_checkpoint_manifest
from rotquant.inference import packed_inference
from rotquant.rate_gptq import fit_rate_gptq


@torch.no_grad()
def test_rate_checkpoint_keeps_fp32_centroids_and_selected_policy(tmp_path):
    tf = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(78)
        cfg = tf.LlamaConfig(
            vocab_size=96,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        model = tf.AutoModelForCausalLM.from_config(cfg, dtype=torch.float16).eval()
        source = model.model.layers[0].mlp.gate_proj
        raw = fit_rate_gptq(source, torch.randn(48, 128), bits=4, seed=13)
        ids = torch.randint(0, 95, (1, 15))
    model.model.layers[0].mlp.gate_proj = raw
    expected = model(ids).logits
    coded = EntropyLinear.from_linear(raw)
    model.model.layers[0].mlp.gate_proj = coded
    coded.enable_fallback()
    saved = save_packed_checkpoint(
        model,
        tmp_path / "model",
        model_loader="causal_lm",
        deployment_metadata={"joint": True, "kv_cache": "fp16", "context_length": 256},
    )
    manifest = verify_checkpoint(
        tmp_path / "model", expected_manifest_sha256=saved["manifest_sha256"]
    )
    assert manifest["format_version"] == 5
    assert not manifest["quantized_modules"]
    assert saved["quantized_modules"] == 1
    loaded = load_packed_model(tmp_path / "model", device="cpu")
    actual = loaded.model.layers[0].mlp.gate_proj
    assert isinstance(actual, EntropyLinear)
    assert actual._fp_cache is None and not actual.fallback
    assert actual.centroids.dtype == torch.float32
    assert torch.equal(actual.centroids, raw.qweight.codebook.centroids)
    assert torch.equal(actual.restore().qweight.packed.data, raw.qweight.packed.data)
    with packed_inference(loaded, kv_config="selected") as request:
        assert request.cache is None
        assert torch.equal(expected, loaded(ids, **request.model_kwargs(loaded)).logits)
    assert actual._fp_cache is None
    with (
        pytest.raises(ValueError, match="selected cache"),
        packed_inference(model, kv_config="selected"),
    ):
        pass
    for key, value in (
        ("aliases", ["model.layers.0.mlp.gate_proj"]),
        ("tensors", ["x", "x"]),
        ("name", "__class__"),
        ("layout", None),
        ("in_features", 0),
    ):
        invalid = copy.deepcopy(manifest)
        invalid["entropy_modules"][0][key] = value
        with pytest.raises(FormatValidationError):
            validate_checkpoint_manifest(invalid)
    manifest["deployment"]["kv_cache"] = "guess"
    with pytest.raises(FormatValidationError, match="cache policy"):
        validate_checkpoint_manifest(manifest)
