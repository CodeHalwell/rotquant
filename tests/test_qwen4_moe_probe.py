"""Offline regression tests for byte-limited Qwen4 expert selection and replay."""

from __future__ import annotations

import json

import pytest
import torch

from scripts import probe_qwen4_moe as probe


def test_half_open_expert_ranges_and_fetch_budget(tmp_path, monkeypatch):
    layout = {
        "experts.gate_up_proj": ("shard11", 18928, 1073760752, (256, 1024, 2048)),
        "experts.down_proj": ("shard12", 704, 536871616, (256, 2048, 512)),
    }
    specs = probe._expert_specs(layout, [0, 255])
    assert specs[0] == ("000-gate_up.bin", "shard11", 18928, 18928 + 4194304, None)
    assert specs[1][3] == 1073760752
    assert specs[2] == ("000-down.bin", "shard12", 704, 704 + 2097152, None)
    assert specs[3][3] == 536871616
    with pytest.raises(ValueError, match="expert out of range"):
        probe._expert_specs(layout, [256])
    monkeypatch.setattr(probe, "_fetch", lambda *_: pytest.fail("over-budget fetch"))
    with pytest.raises(ValueError, match="exceeds fetch limit"):
        probe._Cache(tmp_path, True, 12582911).require(specs)
    with pytest.raises(FileNotFoundError, match="offline"):
        probe._Cache(tmp_path, False, 0).require(specs)


def test_cache_rejects_changed_payload_and_bad_http_range(tmp_path, monkeypatch):
    def wrong_response(command, text):
        assert text
        assert probe.REVISION in command[command.index("--output") - 1]
        return "200 OK"

    monkeypatch.setattr(probe.subprocess, "check_output", wrong_response)
    spec = ("002-down.bin", probe._shard(12), 5, 8, None)
    cache = probe._Cache(tmp_path, True, 3)
    with pytest.raises(ValueError, match="response range"):
        cache.require([spec])
    path = tmp_path / spec[0]
    assert not path.exists()
    path.write_bytes(b"abc")
    cache.require([spec])
    path.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="checksum"):
        cache.require([spec])


def test_arbitrary_split_lengths_must_match_activation_pin(tmp_path):
    st = pytest.importorskip("safetensors.torch")
    path = tmp_path / "inputs.safetensors"
    parts = {"calibration": torch.ones(2, 2048), "held_out": torch.zeros(7, 2048)}
    st.save_file(parts, path)
    meta = {"revision": probe.REVISION, "sha256": probe._sha(path)}
    path.with_suffix(".json").write_text(json.dumps(meta))
    x, split, source = probe._inputs(path)
    assert split == 2 and x.shape == (9, 2048) and source["sha256"] == meta["sha256"]
    assert torch.equal(x[:split], parts["calibration"])
    assert torch.equal(x[split:], parts["held_out"])
    parts["held_out"][2, 0] = float("nan")
    st.save_file(parts, path)
    with pytest.raises(ValueError, match="checksum"):
        probe._inputs(path)
    meta["sha256"] = probe._sha(path)
    path.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="finite"):
        probe._inputs(path)


def test_upgrade_ignores_held_only_and_negative_gain():
    rows = [
        {"id": i, "calibration_hits": int(i != 0), "gain": gain}
        for i, gain in enumerate([100, 4, 4, -2, 0, 1, -5])
    ]
    assert probe._upgrades(rows) == [1, 2, 5]
    assert probe._upgrades(rows[:5]) == [1, 2]


def _tiny_block():
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    cfg = hf.Qwen4MoeTextConfig()
    cfg._experts_implementation = "eager"
    cfg.hidden_size = cfg.moe_intermediate_size = cfg.shared_expert_intermediate_size = 128
    cfg.num_experts = 4
    cfg.num_experts_per_tok = 2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(213)
        block = hf.Qwen4MoeTextSparseMoeBlock(cfg).eval()
        for weight in block.parameters():
            weight.normal_(std=0.08)
            weight.copy_(weight.bfloat16())
        x = torch.randn(27, 128)
    return block, cfg, x


@torch.no_grad()
def test_streamed_experts_reproduce_transformers_and_reuse_packed_bank(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    block, cfg, x = _tiny_block()
    files = probe._Cache(tmp_path, False, 0)
    for expert in range(cfg.num_experts):
        for role in ("gate_up", "down"):
            weight = getattr(block.experts, role + "_proj")[expert].bfloat16()
            (tmp_path / f"{expert:03d}-{role}.bin").write_bytes(
                weight.view(torch.uint8).numpy().tobytes()
            )
    _, weights, ids = block.gate(x)
    bank = probe.VariantBank(tmp_path / "bank", "tiny")
    totals, rows, upgrades = probe._mix(files, bank, cfg, x, 13, ids, weights)
    reference = block(x[None])[0]
    shared = block.shared_expert(x) * block.shared_expert_gate(x).sigmoid()
    assert torch.equal(totals["bf16"] + shared, reference)
    assert sum(r["held_out_hits"] for r in rows) == 14 * 2
    for r in rows:
        cost = r["bytes"]
        assert 0 < cost["ternary"] < cost["w3"] < cost["w4"]
    for label in (*probe.MODES, "mixed"):
        assert probe._metrics(totals[label], totals["bf16"])["relative_mse"] > 0
    monkeypatch.setattr(bank, "_publish", lambda *_: pytest.fail("refit on cache hit"))
    repeated, seen, choices = probe._mix(files, bank, cfg, x, 13, ids, weights)
    assert seen == rows and choices == upgrades
    assert all(torch.equal(a, repeated[k]) for k, a in totals.items())
