"""Exercise the model planner with tiny local configurations only."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from rotquant.auto import CompressionConfig
from rotquant.auto_bank import VariantBank
from rotquant.auto_calibration import discover
from rotquant.auto_plan import plan_model
from rotquant.vocabulary import VocabularyConfig, quantize_vocabulary

hf = pytest.importorskip("transformers")


def _llama(tied=True):
    return hf.LlamaConfig(
        hidden_size=16,
        intermediate_size=19,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=29,
        tie_word_embeddings=tied,
        max_position_embeddings=512,
        attention_bias=True,
        mlp_bias=True,
        dtype=torch.bfloat16,
    )


def test_no_pretrained_load_no_cpu_parameters_and_no_mutation(monkeypatch):
    config = _llama(tied=False)
    before = config.to_json_string(use_diff=False)
    original = hf.AutoModelForCausalLM.from_config
    constructed = []

    def inspect(*args, **kwargs):
        model = original(*args, **kwargs)
        assert all(p.device.type == "meta" for p in model.parameters())
        constructed.append(sum(p.numel() for p in model.parameters()))
        return model

    def reject(*args, **kwargs):
        pytest.fail("metadata preflight must never request a checkpoint")

    monkeypatch.setattr(hf.AutoModelForCausalLM, "from_config", staticmethod(inspect))
    monkeypatch.setattr(hf.AutoModelForCausalLM, "from_pretrained", staticmethod(reject))
    options = CompressionConfig(dtype="float32", context_length=128, workspace_bytes=81)
    plan = plan_model(config, options)
    assert json.loads(json.dumps(plan, allow_nan=False)) == plan
    assert plan["mode"] == "metadata_only"
    assert constructed == [plan["parameters"]]
    assert config.to_json_string(use_diff=False) == before
    assert plan["dense_bytes_by_dtype"] == {"float32": plan["parameters"] * 4}
    assert plan["dense_bytes"] == plan["parameters"] * 4
    assert plan["vocabulary"]["mode"] == "keep"
    assert plan["projection_count"] == 7
    assert plan["exclusion_counts"] == {"vocabulary": 1}
    assert plan["source_bytes"] is None and plan["source_parameter_delta"] is None
    assert plan["runtime"]["cache_bytes"] == 128 * 2 * 1 * 8 * 4
    assert plan["bank_bytes"] == sum(x["projection_bytes"] for x in plan["per_bit"].values())
    for detail in plan["per_bit"].values():
        assert detail["tensor_cache_workspace_bytes"] == (
            detail["tensor_bytes"] + plan["runtime"]["cache_bytes"] + 81
        )
    assert plan["estimate_min_disk_bytes"] == (
        plan["dense_bytes"] + plan["bank_bytes"] + plan["minimum_tensor_bytes"]
    )
    with pytest.raises(ValueError, match="share one Parameter"):
        plan_model(config, replace(options, vocabulary="6"))


def test_plan_matches_tiny_real_bank_with_bias_partial_groups_and_tied_vocabulary(tmp_path):
    pytest.importorskip("safetensors")
    settings = CompressionConfig(
        context_length=128, bits=(2, 3), group_size=5, rotation_trials=1, refit=False
    )
    cfg = _llama()
    plan = plan_model(cfg, settings)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44)
        model = hf.AutoModelForCausalLM.from_config(cfg, dtype=torch.float16).eval()
    selected, _ = discover(model)
    assert plan["parameters"] == sum(p.numel() for p in model.parameters())
    assert plan["dense_bytes"] == sum(p.nbytes for p in model.parameters())
    assert plan["projection_parameters"] == sum(m.weight.numel() for m in selected.values())
    vocab = model.get_input_embeddings().weight
    assert vocab is model.get_output_embeddings().weight
    packed = quantize_vocabulary(vocab.detach(), VocabularyConfig(bits=6, group_size=1, block=16))
    assert plan["vocabulary"]["packed_bytes"] == packed.packed_bytes()
    remainder = (
        plan["dense_bytes"]
        - vocab.nbytes
        - sum(p.nbytes for layer in selected.values() for p in layer.parameters())
    )
    assert plan["dense_remainder_bytes"] == remainder
    bank = VariantBank(tmp_path, "tiny")
    sizes = dict.fromkeys(settings.bits, 0)
    for name, layer in selected.items():
        for variant in bank.fit(
            name,
            layer,
            settings.bits,
            seed=0,
            group_size=settings.group_size,
            activations=torch.ones(1, layer.in_features),
        ):
            sizes[variant.bits] += variant.nbytes
    for bits, size in sizes.items():
        item = plan["per_bit"][str(bits)]
        assert item["projection_bytes"] == size
        assert item["tensor_bytes"] == remainder + packed.packed_bytes() + size
    assert plan["additional_cache_estimates"]["refinement_upper_bytes"] == 0


def test_source_totals_differ_from_loaded_architecture_and_unknown_context():
    options = CompressionConfig(context_length=1024, vocabulary="keep")
    plan = plan_model(_llama(), options, source_bytes=65000, source_parameters=32500)
    assert plan["source_parameter_delta"] == 32500 - plan["parameters"]
    assert plan["estimate_min_disk_bytes"] == (
        65000 + plan["bank_bytes"] + plan["minimum_tensor_bytes"]
    )
    assert not plan["runtime"]["capacity_known"]
    assert all(x["tensor_cache_workspace_bytes"] is None for x in plan["per_bit"].values())
    with pytest.raises(ValueError, match="positive"):
        plan_model(_llama(), options, source_bytes=-1)


def test_qwen_hybrid_reports_mtp_and_dense_vision_coverage():
    from scripts.preflight_packed_validation import tiny_model

    with torch.random.fork_rng(devices=[]):
        config = tiny_model().config
    config.text_config.mtp_num_hidden_layers = 1
    plan = plan_model(config, CompressionConfig(context_length=256))
    assert any("mtp" in pattern for pattern in plan["ignored_source_key_patterns"])
    assert any("multi-token prediction" in note for note in plan["notes"])
    assert plan["exclusion_counts"]["non-text or routing/state control"] > 0
    assert plan["runtime"]["kv_layers"] == plan["runtime"]["recurrent_layers"] == 1
    assert plan["runtime"]["policy"] == "k4v4"
