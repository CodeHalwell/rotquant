"""Offline metadata plans for multimodal releases. No model weights or forward passes."""

from dataclasses import replace

import pytest

from rotquant.auto import CompressionConfig
from rotquant.auto_plan import plan_model

hf = pytest.importorskip("transformers")
SETTINGS = CompressionConfig(bits=(4,), vocabulary="keep", kv_cache="fp16")
TEXT = {
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "layer_types": ["sliding_attention", "full_attention"],
}
VISION = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
}


def gemma_config(family, *, moe=False):
    pytest.importorskip(f"transformers.models.{family}")
    text = dict(**TEXT, global_head_dim=32, num_global_key_value_heads=1, attention_k_eq_v=True)
    vision = {"mm_embed_dim": 64, "mm_posemb_size": 16, "output_proj_dims": 64}
    if family == "gemma4":
        text.update(hidden_size_per_layer_input=0)
        if moe:
            text.update(
                enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=32
            )
        vision = dict(**VISION, num_key_value_heads=4, head_dim=16, position_embedding_size=16)
    return hf.AutoConfig.for_model(family, text_config=text, vision_config=vision)


@pytest.mark.parametrize("family", ["gemma4", "gemma4_unified"])
def test_gemma_global_and_sliding_heads_plan_without_assuming_uniform_kv(family):
    config = gemma_config(family)
    plan = plan_model(config, SETTINGS)
    assert plan["mode"] == "metadata_only"
    # Seven text projections in local attention, six in global attention (K=V).
    assert plan["projection_count"] == 13
    assert plan["vocabulary"]["mode"] == "keep"
    assert not plan["runtime"]["capacity_known"]
    assert "per-layer" in plan["runtime"]["reason"]
    assert plan["per_bit"]["4"]["tensor_cache_workspace_bytes"] is None
    limited = plan_model(config, replace(SETTINGS, max_vram=10**12))
    assert limited["budget_conflicts"] == ["Unknown cache capacity for --max-vram"]
    with pytest.raises(ValueError, match="k4v4 unavailable"):
        plan_model(config, replace(SETTINGS, kv_cache="k4v4"))


def test_gemma_sparse_experts_cannot_use_the_dense_plan():
    config = gemma_config("gemma4", moe=True)
    with pytest.raises(ValueError, match="Unsupported fused MoE"):
        plan_model(config, SETTINGS)


def test_muse_vision_connector_stays_out_of_text_estimate():
    pytest.importorskip("transformers.models.muse_glimmer")
    config = hf.MuseGlimmerConfig(
        text_config=TEXT.copy(),
        vision_config=VISION.copy(),
        out_hidden_size=64,
        projector_hidden_size=64,
    )
    plan = plan_model(config, SETTINGS)
    # Five gated attention and three FFN projections per block, no vision adapters.
    assert plan["projection_count"] == 16
    assert plan["runtime"]["capacity_known"]
