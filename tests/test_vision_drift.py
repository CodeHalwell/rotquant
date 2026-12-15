"""Synthetic patch replay, strict sidecar coverage and numerical checks."""

import json

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5")
pytest.importorskip("safetensors")

from safetensors.torch import save_file

from rotquant.vision_packing import pack_vision
from scripts import probe_vision_drift as probe


@torch.inference_mode()
def test_tiny_vision_drift_reloads_complete_tower_and_merger(tmp_path, monkeypatch):
    cfg = probe.qwen.Qwen3_5VisionConfig(
        depth=1,
        hidden_size=128,
        num_heads=4,
        intermediate_size=128,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=2,
        num_position_embeddings=64,
        out_hidden_size=64,
    )
    cfg._attn_implementation = "sdpa"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"vision_config": cfg.to_dict()}))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82)
        model = probe.qwen.Qwen3_5VisionModel(cfg).eval()
    source = tmp_path / "vision.safetensors"
    packed = tmp_path / "packed.safetensors"
    # Convert only the saved weights. Keep the reference model's original
    # nonpersistent FP32 rotary buffers, independently of their module name.
    state = {key: value.half() for key, value in model.state_dict().items()}
    model.load_state_dict(state, strict=True, assign=True)
    weights = {probe.PREFIX + key: value for key, value in state.items()}
    save_file(weights, source)
    inputs = probe._inputs(cfg)
    assert torch.equal(inputs[0], probe._inputs(cfg)[0])
    result, count = probe._forward(source, cfg, inputs)
    assert count == len(weights)
    expected = model(*inputs, return_dict=True)
    assert torch.equal(result["before_merger"].flatten(0, 1), expected.last_hidden_state)
    assert torch.equal(result["merged"].flatten(0, 1), expected.pooler_output)
    pack_vision(source, packed, bits=4)
    with pytest.raises(ValueError, match="retained FP16"):
        probe.probe(config, source, {4: packed})
    monkeypatch.setattr(probe, "AUX_HASH", probe.digest(source))
    report = probe.probe(config, source, {4: packed})
    assert report["outputs"] == {"before_merger": [3, 64, 128], "merged": [3, 16, 64]}
    candidate = report["results"]["w4"]
    assert candidate["packed_matrices"] == 6
    assert set(candidate["merged"]["patterns"]) == set(probe.PATTERNS)
    assert candidate["merged"]["aggregate"]["relative_mse"] > 0
    json.dumps(report, allow_nan=False)


def test_error_metric_rejects_unusable_measurements():
    original = torch.ones(4, 4)
    assert probe._errors(original * 0.5, original)["relative_mse"] == 0.25
    with pytest.raises(ValueError, match="shape"):
        probe._errors(original[0], original)
    with pytest.raises(ValueError, match="nonfinite"):
        probe._errors(original * float("nan"), original)
    with pytest.raises(ValueError, match="zero"):
        probe._errors(original, original * 0)
