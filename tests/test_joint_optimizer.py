"""Offline integration gates for the automatic joint weight and cache search."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from rotquant.auto import CompressionConfig
from rotquant.auto_bank import VariantBank
from rotquant.auto_joint import _requests
from rotquant.checkpoint import verify_checkpoint
from scripts.probe_joint_optimizer import run


def test_joint_options_do_not_change_legacy_candidates_and_bind_cache_keys(tmp_path):
    default = CompressionConfig()
    assert not default.joint and "ternary" not in default.bits
    with pytest.raises(ValueError, match="group_size"):
        replace(default, joint=True, group_size=32)
    config = replace(default, bits=(4, 5), joint=True)
    assert config.bits == ("ternary", 4, 5)
    bank = VariantBank(tmp_path / "cache", "source")

    def keys(settings):
        requests = _requests("site", 12, settings, [128])
        return {(r["fit"], r.get("target_bits")): bank._key(r) for r in requests}

    base = keys(config)
    assert set(base) == {("entropy_qat", None), ("rate_gptq", 4), ("rate_gptq", 5)}
    for settings, changed in (
        (replace(config, entropy_beta=config.entropy_beta + 0.1), "entropy_qat"),
        (replace(config, qat_steps=config.qat_steps + 1), "entropy_qat"),
        (replace(config, rate_steps=config.rate_steps + 1), "rate_gptq"),
        (replace(config, rate_lambda=config.rate_lambda + 0.1), "rate_gptq"),
    ):
        candidate = keys(settings)
        for key in base:
            assert (base[key] != candidate[key]) == (key[0] == changed)


def test_joint_optimizer_v5_cache_selection_reload_and_warm_reuse(tmp_path):
    pytest.importorskip("transformers.models.qwen3_5")
    pytest.importorskip("safetensors")
    root = tmp_path / "integration"
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(min(previous, 2))
        result = run(root, device="cpu", warm=True, progress=lambda _: None)
    finally:
        torch.set_num_threads(previous)
    assert result["status"] == "passed"
    cold, warm = result["cold"], result["warm"]
    assert cold["locked_recipe"] == warm["locked_recipe"]
    assert cold["held_out"] == warm["held_out"]
    assert cold["calibration"]["fitted"] == warm["calibration"]["reused"] > 0
    assert warm["calibration"]["fitted"] == 0 and warm["calibration"]["sample_reused"]
    assert cold["block_search"]["computed"] == warm["block_search"]["reused"] >= 2
    assert cold["scores"]["computed"] == warm["scores"]["reused"] >= 2
    assert cold["holdout"]["fresh"] and warm["status"] == "regression_only"
    assert cold["fidelity"] == warm["fidelity"]
    assert cold["fidelity"]["tokens"] == 190
    assert cold["cache_fidelity"]["documents"] == 2
    assert cold["cache_fidelity"]["tokens"] > 32
    assert cold["held_out"]["test"]["tokens"] == 63
    assert cold["held_out"]["long_test"]["tokens"] == 127
    joint = cold["calibration"]["joint"]
    assert len(joint["refinement_sites"]) == 2
    fits = list(joint["fits"].values())
    qat = [v for v in fits if v["request"]["fit"] == "entropy_qat"]
    learned = [v for v in fits if v["request"]["fit"] == "rate_gptq"]
    assert len(qat) == 2 and len(learned) == 4
    assert all(v["teacher"] == "source_projection" and v["steps_per_tile"] == 2 for v in qat)
    assert all(v["initial"]["objective"] >= v["final"]["objective"] for v in qat)
    assert all(v["request"]["bits"] == v["request"]["target_bits"] + 1 for v in learned)
    assert sum(v["sign_changes"] for v in learned) > 0
    encodings = joint["encodings"]
    assert any(v["bytes"] < v["raw_bytes"] for v in encodings.values())
    assert any(v["bytes"] >= v["raw_bytes"] for v in encodings.values())

    lock = json.loads((root / "cold/selection-lock.json").read_text())
    manifest = verify_checkpoint(
        root / "cold/model", expected_manifest_sha256=lock["manifest_sha256"]
    )
    assert manifest["format_version"] == 5
    assert lock["cache_policy"] == manifest["deployment"]["kv_cache"] == "adaptive"
    assert manifest["deployment"]["joint"] is True
    assert cold["export"]["artifact_bytes"] == cold["reload"]["artifact_bytes"]
    assert not cold["export"]["fallback_cache_serialized"]
    assert cold["reload"]["replay_exact"] and cold["reload"]["native_max_abs"] == 0
    assert cold["reload"]["test_ppl"] == pytest.approx(cold["held_out"]["test"]["ppl"])
    encoded = cold["reload"]["entropy_tensor_bytes"]
    assert "model.layers.0.mlp.down_proj" in encoded
    for name, charge in encoded.items():
        variant = lock["projections"][name]
        entry = encodings[variant["key"]]
        assert entry["bytes"] == variant["nbytes"] == charge < entry["raw_bytes"]
        assert charge > entry["offset_bytes"] + entry["lut_bytes"] + entry["payload_bytes"]

    trials = cold["cache_trials"][cold["locked_recipe"]]
    assert {row["policy"] for row in trials} == {"fp16", "k4v4", "adaptive"}
    assert all(row["prompt_tokens"] + row["decode_tokens"] == 64 for row in trials)
    runtime = cold["runtime"]
    assert runtime["comparison"] == "paired" and runtime["packed_tokens"] == 92
    assert runtime["cache_storage"]["codes"] == runtime["precision"]["code_bytes"] > 0
    assert runtime["cache_storage"]["non_kv"] > 0
    assert runtime["cache_bytes"] < runtime["dense"]["cache_bytes"]
    assert runtime["precision"]["code_bits_per_element"] <= 3
    with pytest.raises(FileExistsError):
        run(root, device="cpu")
