"""Untrusted Hub configs should only ever reach the native meta planner."""

import socket
from copy import deepcopy

import pytest

from scripts import recipe_estimate

SETTINGS = {"bits": [3, 4, 5, 6, 8], "vocabulary": "keep", "kv_cache": "fp16"}
TEXT = {
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
}
LLAMA = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], **TEXT}


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected pretrained load, remote code, network or CUDA access")


def test_offline_plan_uses_native_meta_only(monkeypatch):
    hf = pytest.importorskip("transformers")
    import huggingface_hub
    import torch
    from transformers import dynamic_module_utils

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(dynamic_module_utils, "get_class_from_dynamic_module", forbidden)
    for cls in (hf.AutoConfig, hf.AutoTokenizer, hf.AutoModelForCausalLM, hf.PreTrainedModel):
        monkeypatch.setattr(cls, "from_pretrained", forbidden)
    config = dict(LLAMA, _name_or_path="/untrusted", _commit_hash="unused", vision_config=None)
    original = deepcopy(config)
    plan = recipe_estimate.estimate(config, SETTINGS)
    assert config == original
    assert plan["mode"] == "metadata_only"
    assert plan["projection_count"] == 14
    sizes = [plan["per_bit"][str(bits)]["tensor_bytes"] for bits in SETTINGS["bits"]]
    assert min(sizes) > 0
    assert sorted(set(sizes)) == sizes


@pytest.mark.parametrize(
    "override",
    [
        {"auto_map": {"AutoModel": "repo.Model"}},
        {"vision_config": {"pretrained_model_name_or_path": "/tmp/file"}},
        {"vision_config": {"depth": 2**31}},
        {"vision_config": {"encoder_layers": 2**31}},
        {"vision_config": "/tmp/model"},
        {"text_config": {**TEXT, "quantization_config": {"quant_method": "awq"}}},
        {"quantization": {"bits": 4, "group_size": 64}},
        {"text_config": {**TEXT, "hidden_size": 2**31}},
        {"text_config": {**TEXT, "num_hidden_layers": 10000}},
        {"text_config": {**TEXT, "nested": {"model_type": "timm_wrapper"}}},
        {"text_config": []},
        {"num_hidden_layers": True},
        {"vocab_size": 0},
        {"num_labels": 10**9},
        {"num_hidden_layers": 128, "num_local_experts": 2048},
        {"layer_types": ["full_attention"] * 5000},
        {"attn_implementation": "someone/kernel"},
        {"load_in_4bit": True},
        {"_auto_class": "Arbitrary"},
        {"hidden_size": float("inf")},
        {"rope_theta": float("nan")},
    ],
)
def test_bad_config_rejected_before_construction(monkeypatch, override):
    monkeypatch.setattr(recipe_estimate, "_native", forbidden)
    with pytest.raises(ValueError):
        recipe_estimate.estimate({**LLAMA, **override}, SETTINGS)


@pytest.mark.parametrize(
    "config",
    [
        {**LLAMA, "model_type": "unrecognised_model"},
        {**LLAMA, "architectures": ["CustomForCausalLM"]},
        {
            "model_type": "llava",
            "vision_config": {"model_type": "timm_wrapper"},
            "text_config": LLAMA,
        },
    ],
)
def test_requires_installed_native_mapping(monkeypatch, config):
    hf = pytest.importorskip("transformers")
    monkeypatch.setattr(hf.AutoConfig, "for_model", forbidden)
    with pytest.raises(ValueError):
        recipe_estimate.estimate(config, SETTINGS)


@pytest.mark.parametrize(
    ("canonical", "alias"),
    [("num_hidden_layers", "n_layer"), ("hidden_size", "n_embd")],
)
def test_rejects_aliases_ignored_by_native_decoder(monkeypatch, canonical, alias):
    pytest.importorskip("transformers")
    from rotquant import auto_plan

    monkeypatch.setattr(auto_plan, "plan_model", forbidden)
    config = LLAMA.copy()
    config[alias] = config.pop(canonical)
    with pytest.raises(ValueError, match=canonical):
        recipe_estimate.estimate(config, SETTINGS)


def test_accepts_aliases_resolved_by_native_decoder():
    pytest.importorskip("transformers.models.gptj")
    config = {"model_type": "gptj", "n_layer": 2, "n_embd": 64, "n_head": 4, "vocab_size": 128}
    parsed = recipe_estimate._native(config)
    assert (parsed.num_hidden_layers, parsed.hidden_size) == (2, 64)


def test_fused_experts_surface_the_sdk_blocker():
    pytest.importorskip("transformers.models.mixtral")
    config = dict(TEXT, model_type="mixtral", num_local_experts=4, num_experts_per_tok=2)
    with pytest.raises(ValueError, match="Unsupported fused MoE"):
        recipe_estimate.estimate(config, SETTINGS)
