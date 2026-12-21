"""Bounded Qwen3.5 vision fitting, accounting and multimodal replay."""

import json

import pytest
import torch

pytest.importorskip("safetensors")
pytest.importorskip("transformers.models.qwen3_5")

from safetensors.torch import load_file, save_file
from transformers import AutoModelForMultimodalLM, Qwen3_5Config

from rotquant import auto_vision, vision_packing
from rotquant.auto import _Patcher
from rotquant.auto_vision import fit_vision
from rotquant.checkpoint import load_packed_model, save_packed_checkpoint, verify_checkpoint
from rotquant.linear import QuantLinear


def _tiny(width=32, depth=1):
    cfg = Qwen3_5Config(
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "layer_types": ["full_attention"],
            "tie_word_embeddings": True,
            "eos_token_id": 127,
            "pad_token_id": 0,
        },
        vision_config={
            "depth": depth,
            "hidden_size": width,
            "intermediate_size": width,
            "num_heads": 4,
            "out_hidden_size": 64,
            "num_position_embeddings": 16,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
        },
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        return AutoModelForMultimodalLM.from_config(cfg, dtype=torch.float16).eval()


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_cpu_fit_matches_all_sidecar_tensors(bits, tmp_path, monkeypatch):
    model = _tiny(width=128)
    before = {k: t.clone() for k, t in model.state_dict().items()}
    source, packed = tmp_path / "source", tmp_path / "packed"
    save_file({k: v for k, v in before.items() if k.startswith("model.visual.")}, source)
    vision_packing.pack_vision(source, packed, seed=17, bits=bits)
    expected = load_file(packed)
    monkeypatch.setattr(auto_vision, "_CHUNK_VALUES", 32 * 128)
    report = fit_vision(model, bits, 17, lambda: None, lambda msg: None)
    assert report["matrices"] == 6
    after = model.state_dict()
    for name, tensor in before.items():
        if not vision_packing._LINEAR.fullmatch(name):
            assert torch.equal(after[name], tensor)
            continue
        layer = model.get_submodule(name.removesuffix(".weight"))
        assert isinstance(layer, QuantLinear) and layer._fp_cache is None
        prefix = f"rotquant_vision.{name}."
        q = layer.qweight
        assert torch.equal(q.packed.data.view(torch.uint8), expected[prefix + "codes"].flatten())
        assert torch.equal(q.scales, expected[prefix + "scales"])
        assert torch.equal(layer.act_rotation.signs, expected[prefix + "signs"])
        assert torch.equal(q.codebook.centroids, expected["rotquant_vision.centroids"])


@torch.no_grad()
def test_reloaded_multimodal_forward_and_cost_include_one_codebook(tmp_path):
    model = _tiny(depth=2)
    inputs = {
        "input_ids": torch.tensor([[1, 122, 120, 120, 120, 120, 123, 2]]),
        "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0]]),
        "pixel_values": torch.linspace(-1, 1, 16 * 12).half().view(16, 12),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "use_cache": False,
    }
    before = _Patcher(model, {}, None, lambda: None).dense
    text = torch.tensor([[1, 2, 3, 4]])
    control = model(text, use_cache=False).logits
    messages = []
    report = fit_vision(model, 6, 0, lambda: None, messages.append)
    assert messages and report["matrices"] == 10
    assert report["original_bytes"] == 2 * report["quantized_weights"]
    assert report["codebook_bytes"] == 4 * 64
    assert report["packed_bytes"] < report["original_bytes"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    after = _Patcher(model, {}, None, lambda: None).dense
    assert (
        after + report["qweight_bytes"]
        == before - report["original_bytes"] + report["packed_bytes"]
    )
    assert torch.equal(control, model(text, use_cache=False).logits)
    expected = model(**inputs).logits
    assert torch.isfinite(expected).all()
    path = tmp_path / "multimodal"
    saved = save_packed_checkpoint(model, path, model_loader="multimodal_lm")
    manifest = verify_checkpoint(path, expected_manifest_sha256=saved["manifest_sha256"])
    assert len(manifest["quantized_modules"]) == report["matrices"]
    payload = load_file(path / manifest["packed_state"])
    assert sum(t.nbytes for t in payload.values()) == report["qweight_bytes"]
    restored = load_packed_model(path, device="cpu", fallback=False)
    assert torch.equal(expected, restored(**inputs).logits)
    assert torch.equal(control, restored(text, use_cache=False).logits)


def test_incomplete_tower_and_cancellation_leave_dense_model_untouched():
    model = _tiny()
    original = dict(model.named_modules())
    remaining = 4

    def check():
        nonlocal remaining
        remaining -= 1
        if not remaining:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        fit_vision(model, 8, 0, check, lambda msg: None)
    assert dict(model.named_modules()) == original
    with pytest.raises(ValueError, match="width"):
        fit_vision(model, 3, 0, lambda: None, lambda msg: None)
    with pytest.raises(ValueError, match="multimodal"):
        fit_vision(model.model.language_model, 8, 0, lambda: None, lambda msg: None)
    del model.model.visual.merger.linear_fc2
    with pytest.raises(ValueError, match="complete"):
        fit_vision(model, 8, 0, lambda: None, lambda msg: None)
    assert not any(isinstance(m, QuantLinear) for m in model.modules())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_fit_keeps_quantized_weights_on_device():
    model = _tiny(width=128).cuda()
    report = fit_vision(model, 6, 0, lambda: None, lambda msg: None)
    assert report["device"].startswith("cuda")
    for layer in model.modules():
        if isinstance(layer, QuantLinear):
            assert layer.qweight.packed.data.is_cuda and layer.qweight.scales.is_cuda
            assert layer.act_rotation.signs.is_cuda and layer.qweight.codebook.centroids.is_cuda
            assert torch.isfinite(
                layer(torch.ones(1, layer.in_features, device="cuda").half())
            ).all()


def test_plan_matches_measured_vision_with_padded_groups():
    from rotquant.auto import CompressionConfig
    from rotquant.auto_plan import plan_model

    model = _tiny()
    options = CompressionConfig(joint=True, vision_bits=6)
    estimate = plan_model(model.config, options)["vision"]
    report = fit_vision(model, 6, 0, lambda: None, lambda _: None)
    assert estimate["packed_bytes"] == report["packed_bytes"]
    assert estimate["replaced_bytes"] == report["original_bytes"]


def test_mixed_vision_plans_and_packs_only_mlps():
    from rotquant.auto import CompressionConfig
    from rotquant.auto_plan import plan_model

    model = _tiny(width=128)
    opts = CompressionConfig(joint=True, vision_bits=4, vision_w3_mlps=1)
    with pytest.warns(UserWarning, match="Low quantization coverage"):
        estimate = plan_model(model.config, opts)["vision"]
    report = fit_vision(model, 4, 0, lambda: None, lambda _: None, w3_mlps=1)
    assert estimate["packed_bytes"] == report["packed_bytes"]
    assert report["codebook_bytes"] == 4 * (8 + 16)
    assert len(report["w3_mlps"]) == 1
    assert ".mlp.linear_fc" in report["w3_mlps"][0]
    for name, layer in model.named_modules():
        if isinstance(layer, QuantLinear):
            assert layer.qweight.packed.bits == (3 if name in report["w3_mlps"] else 4)
    with pytest.raises(ValueError, match="unsupported W3"):
        fit_vision(_tiny(width=128), 4, 0, lambda: None, lambda _: None, w3_mlps=99)
