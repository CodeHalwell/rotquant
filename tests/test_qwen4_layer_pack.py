"""Compare the streaming CPU/CUDA layer optimiser with the original layer-zero fits."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from rotquant.auto_bank import VariantBank
from rotquant.pack import pack_indices
from scripts import probe_qwen4_moe as original
from scripts import qwen4_layer_pack as layer


@pytest.fixture
def tiny(monkeypatch):
    pytest.importorskip("safetensors")
    for key, n in {"COUNT": 5, "WIDTH": 256, "INNER": 128, "TOP_K": 2}.items():
        monkeypatch.setattr(layer.packed, key, n)
    gen = torch.Generator().manual_seed(163)

    def matrix(*size):
        return (torch.randn(*size, generator=gen) * 0.04).bfloat16()

    state = {
        "gate.weight": torch.eye(5, 256, dtype=torch.bfloat16),
        "experts.gate_up_proj": matrix(5, 256, 256),
        "experts.down_proj": matrix(5, 256, 128),
        "shared_expert.down_proj.weight": matrix(256, 128),
        "shared_expert.gate_proj.weight": matrix(128, 256),
        "shared_expert.up_proj.weight": matrix(128, 256),
        "shared_expert_gate.weight": matrix(1, 256),
    }
    x = torch.randn(32, 256, generator=gen)
    x[:, 4] = -100
    x[:, :5] = torch.tensor([[3, 2, 1, 0, -2], [0, 1, 3, 2, -2.0]]).repeat(16, 1)
    return state, x


@pytest.mark.parametrize("bits", [3, 4])
def test_vectorized_codes_include_word_spills(bits):
    codes = torch.arange(32 * 17).reshape(17, -1) % (2**bits)
    expected = pack_indices(codes, bits).data
    assert torch.equal(layer._words(codes, bits), expected)
    if torch.cuda.is_available():
        assert torch.equal(layer._words(codes.cuda(), bits).cpu(), expected)


@torch.no_grad()
def test_cpu_mixture_matches_original_bank_and_gain_selection(tiny, tmp_path):
    tf = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    state, x = tiny
    output = tmp_path / "branch"
    report = layer.optimise(0, state, x, output)
    json.dumps(report, allow_nan=False)
    assert report["artifact_bytes"] == sum(p.stat().st_size for p in output.iterdir())
    model = layer.load_moe(output, report["manifest_sha256"])
    assert torch.equal(model.router, state["gate.weight"])
    assert torch.equal(model.shared, torch.cat([state[k].flatten() for k in layer.SHARED]))
    cfg = tf.Qwen4MoeTextConfig()
    cfg.hidden_size, cfg.moe_intermediate_size = 256, 128
    bank = VariantBank(tmp_path / "prior", "reference")

    def weight(name, *shape):
        expert, role = name.removesuffix(".bin").split("-")
        return state[f"experts.{role}_proj"][int(expert)].float().view(*shape)

    ids, scores = model.route(x)
    direct, rows, upgrades = original._mix(
        SimpleNamespace(weight=weight), bank, cfg, x, len(x), ids, scores
    )
    assert report["upgraded_to_w4"] == upgrades
    assert report["calibration_experts"] == 4 and report["allocation"][4] == 3
    assert [r["gain"] for r in report["gains"]] == [r["gain"] for r in rows]
    assert torch.equal(model(x), direct["mixed"] + model._shared(x))
    for e in range(4):
        for role, projection in zip(layer.ROLES, model.experts[e], strict=True):
            name = original.PREFIX + f"experts.{e}.{role}_proj"
            (v,) = bank.lookup(
                name,
                (report["allocation"][e],),
                seed=original._seed(name, 0, 0),
                group_size=128,
                gptq=False,
            )
            old = bank.load(v)
            assert torch.equal(old.act_rotation.signs, projection.act_rotation.signs)
            assert torch.equal(old.qweight.packed.data, projection.qweight.packed.data)
            assert torch.equal(old.qweight.dequantize(), projection.qweight.dequantize())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
)
@torch.no_grad()
def test_stacked_affine_grids_and_rotations_match_independent_fits(tiny, device):
    state, _ = tiny
    idx = [2, 1, 4, 0]
    qs = {
        b: layer.Quantizer(
            layer.QuantConfig(bits=b, group_size=128, scale="mse_search", scale_bits=8)
        )
        for b in (3, 4)
    }
    site = "model.language_model.layers.9.mlp"
    signs, _, source, fits = layer._project(site, "down", idx, state, device, qs)
    for i, e in enumerate(idx):
        rotation = layer.RandomizedHadamard(
            128, seed=original._seed(f"{site}.experts.{e}.down_proj", 0, 0)
        )
        assert torch.equal(signs[i], rotation.signs)
        for bits, q in qs.items():
            expected = q.quantize_weight(rotation.rotate_weight(source[i]))
            actual = fits[bits][0][i]
            assert torch.equal(actual.packed.data, expected.packed.data.cpu())
            assert torch.equal(actual.scale_offsets, expected.scale_offsets.cpu())
            assert torch.equal(actual.scale_steps, expected.scale_steps.cpu())
            assert torch.equal(actual.scales, expected.scales.cpu())
            assert torch.equal(fits[bits][1][i], expected.dequantize())


def test_reject_bad_inputs_and_existing_destination(tiny, tmp_path):
    state, x = tiny
    output = tmp_path / "new"
    with pytest.raises(FileExistsError):
        layer.optimise(0, state, x, tmp_path)
    with pytest.raises(ValueError, match="calibration"):
        layer.optimise(2, state, x[:0], output)
    with pytest.raises(ValueError, match="BF16"):
        layer.optimise(2, {**state, "gate.weight": state["gate.weight"].float()}, x, output)
    assert not output.exists()


def test_secondary_traffic_export_reuses_fits_and_original_selection(tiny, tmp_path, monkeypatch):
    state, x = tiny
    original_path, paired_path, traffic_path = (tmp_path / p for p in ("single", "gain", "traffic"))
    single = layer.optimise(0, state, x, original_path)
    assert "traffic" not in single
    real_fit = layer._fit
    calls = []

    def once(*args, **kwargs):
        calls.append(1)
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(layer, "_fit", once)
    paired = layer.optimise(0, state, x, paired_path, traffic_output=traffic_path)
    assert calls == [1]
    assert single["manifest_sha256"] == paired["manifest_sha256"]
    assert paired["allocation"] == single["allocation"]
    traffic = paired["traffic"]
    assert traffic["tensor_bytes"] == single["tensor_bytes"]
    assert traffic["artifact_bytes"] == sum(f.stat().st_size for f in traffic_path.iterdir())
    assert traffic["upgraded_to_w4"] == list(range(single["w4"]))
    assert single["w4"] == 2
    branch = layer.load_moe(traffic_path, traffic["manifest_sha256"])
    for e, projections in enumerate(branch.experts):
        assert all(q.qweight.packed.bits == (4 if e < 2 else 3) for q in projections)
    assert torch.isfinite(branch(x)).all()


def test_traffic_orders_hits_then_id_without_gain():
    rows = [
        {"id": 0, "calibration_hits": 1, "gain": 1000},
        {"id": 3, "calibration_hits": 6, "gain": 100},
        {"id": 2, "calibration_hits": 6, "gain": -100},
        {"id": 4, "calibration_hits": 9, "gain": -1000},
    ]
    assert layer._traffic_upgrades(rows, 2) == [2, 4]
    assert layer._traffic_upgrades(rows, 0) == []


def test_traffic_paths_fail_before_fit(tiny, tmp_path, monkeypatch):
    state, x = tiny
    monkeypatch.setattr(layer, "_fit", lambda *_: pytest.fail("unexpected fit"))
    output = tmp_path / "gain"
    stale = tmp_path / "existing"
    stale.mkdir()
    for other in (output, output / "nested"):
        with pytest.raises(ValueError, match="separate"):
            layer.optimise(0, state, x, output, traffic_output=other)
    with pytest.raises(FileExistsError):
        layer.optimise(0, state, x, output, traffic_output=stale)
    assert not output.exists() and not list(stale.iterdir())
