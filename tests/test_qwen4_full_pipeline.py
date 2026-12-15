"""Regression checks for full-text coverage and the offline model entry point."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import optimise_qwen4_full as full
from scripts import prepare_qwen4_full as prep


def test_all_sources_are_counted_once():
    specs = {
        f"model.language_model.layers.{i}.mlp.experts.{role}_proj": {"start": 0, "stop": 1}
        for i in range(40)
        for role in ("gate_up", "down")
    }
    specs.update(
        {
            f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight": {
                "start": 0,
                "stop": 1,
            }
            for i in range(128)
        }
    )
    specs["lm_head.weight"] = {"start": 0, "stop": prep.TOTAL - len(specs)}
    assert prep.select({**specs, "mtp.other": {}, "model.visual.other": {}}) == specs
    missing = specs.copy()
    del missing["model.language_model.layers.39.mlp.experts.down_proj"]
    with pytest.raises(ValueError, match="complete"):
        prep.select(missing)
    missing["model.language_model.unrelated"] = {"start": 0, "stop": 1}
    with pytest.raises(ValueError, match="Incomplete"):
        prep.select(missing)


def test_export_rejects_repeated_layers_and_mismatched_bytes():
    r = [
        {"layer_idx": i, "bf16_bytes": 2, "w3": 128, "w4": 128, "calibration_tokens": 1024}
        for i in range(40)
    ]
    body = {"tensor_bytes": prep.TOTAL - 81}
    full._check_accounting(r, body, {"source_bytes": 1})
    with pytest.raises(ValueError, match="coverage"):
        full._check_accounting(r, body, {"source_bytes": 2})
    with pytest.raises(ValueError, match="consecutive"):
        full._check_accounting(r[:-1] + r[:1], body, {"source_bytes": 1})
    r[30]["w3"] = 127
    with pytest.raises(ValueError, match="Missing"):
        full._check_accounting(r, body, {"source_bytes": 1})


def test_gpu_placement_and_module_adapter():
    assert full.placement(40_000_000_000) == (40, True)
    for free in (15_500_000_000, 23_000_000_000):
        count, table = full.placement(free)
        assert not table and 0 < count < 40
        assert count * 365_000_000 + 12_700_000_000 <= free
    raw = SimpleNamespace(matrix=torch.eye(3))
    branch = full._Adapter(lambda x: x @ raw.matrix)
    x = torch.randn(1, 4, 3)
    assert isinstance(branch, nn.Module) and torch.equal(branch(x), x)


def test_bad_manifest_never_loads_weights(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        full.load_model(tmp_path, "0" * 64)
