"""CPU-only round trips and interruption tests for the projection bank."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from rotquant import _internal
from rotquant.auto_bank import VariantBank
from rotquant.dynamic import _local_error
from rotquant.linear import QuantLinear
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard

pytest.importorskip("safetensors")


@pytest.fixture
def sample():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        return nn.Linear(12, 5, dtype=torch.float16), torch.randn(3, 7, 12)


def test_bank_matches_direct_pack_and_real_tensor_cost(tmp_path, sample):
    source, x = sample
    bank = VariantBank(tmp_path, "run")
    variants = bank.fit("layer", source, (3, 2), seed=9, group_size=5, activations=x)
    assert [v.bits for v in variants] == [3, 2]
    # Existing scalar banks used only width, seed, group size and GPTQ status.
    assert variants[1].key == "7bb903a3e48dca51e86ce25a450a379d8d77ca93763cfd39b4d31c08e6b75cad"
    assert all(v.format == "scalar" and v.rotation_block == 4 for v in variants)
    restarted = VariantBank(tmp_path, "run")
    assert restarted.lookup("layer", (2, 3), seed=9, group_size=5, gptq=False) == variants[::-1]
    for variant in variants:
        rotation = RandomizedHadamard(12, seed=9)
        config = QuantConfig(
            bits=variant.bits, group_size=5, seed=9, scale="mse_search", scale_bits=8
        )
        direct = QuantLinear.from_linear(source, config, weight_rotation=rotation)
        loaded = restarted.load(variant)
        assert loaded._quant_config == config
        assert loaded._fallback_dtype == source.weight.dtype
        assert loaded.bias.dtype == source.bias.dtype
        assert loaded.act_rotation.block == 4
        assert torch.equal(loaded.act_rotation.signs, rotation.signs)
        assert torch.equal(loaded.qweight.dequantize(), direct.qweight.dequantize())
        assert torch.equal(loaded(x.half()), direct(x.half()))
        assert not loaded.fallback and loaded._fp_cache is None
        assert variant.score == pytest.approx(_local_error(source, direct, x, len(x))[2])
        assert loaded.qweight.scales.dtype == torch.uint8
        assert variant.nbytes == (
            direct.packed_state_bytes()
            + direct.qweight.codebook.centroids.nbytes
            + rotation.signs.nbytes
            + source.bias.nbytes
        )


def test_gptq_shares_context_and_restores_saved_signs(tmp_path, monkeypatch):
    bank = VariantBank(tmp_path, "gptq")
    source = nn.Linear(8, 4, bias=False)
    x = torch.randn(20, 8)
    hessian = x.T @ x
    seen = []
    original = _internal.rotate_hessian

    def rotate_once(rotation, h):
        seen.append(rotation)
        return original(rotation, h)

    monkeypatch.setattr(_internal, "rotate_hessian", rotate_once)
    variants = bank.fit(
        "proj", source, (2, 3), seed=15, group_size=4, activations=x, hessian=hessian
    )
    assert len(seen) == 1
    rotation = seen[0]
    rotated_hessian = original(rotation, hessian)
    for variant in variants:
        loaded = bank.load(variant)
        assert loaded.bias is None and loaded._quant_config.error_comp == "gptq"
        direct = QuantLinear.from_linear(source, loaded._quant_config, rotation, H=rotated_hessian)
        assert torch.equal(loaded(x), direct(x))
        assert variant.nbytes == (
            direct.packed_state_bytes()
            + direct.qweight.codebook.centroids.nbytes
            + rotation.signs.nbytes
        )
    # Reload must not depend on the current implementation of RNG.
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.zeros(8))
    assert torch.equal(bank.load(variants[0]).act_rotation.signs, rotation.signs)


def test_scale_refit_is_distinct_and_keeps_gptq_codes(tmp_path, sample):
    source, x = sample
    x = x.reshape(-1, 12) * torch.logspace(-1, 1, 12)
    hessian = x.T @ x / len(x)
    bank = VariantBank(tmp_path, "run")
    settings = {"seed": 5, "group_size": 4}
    args = ("p", source, (3,))
    with pytest.raises(ValueError, match="GPTQ Hessian"):
        bank.fit(*args, activations=x, refit=True, **settings)
    with pytest.raises(ValueError, match="GPTQ Hessian"):
        bank.lookup("p", (3,), gptq=False, refit=True, **settings)
    (base,) = bank.fit(*args, activations=x, hessian=hessian, **settings)
    assert bank.lookup("p", (3,), gptq=True, refit=True, **settings) is None
    (fitted,) = bank.fit(*args, activations=x, hessian=hessian, refit=True, **settings)
    restarted = VariantBank(tmp_path, "run")
    assert restarted.lookup("p", (3,), gptq=True, refit=True, **settings) == [fitted]
    assert restarted.lookup("p", (3,), gptq=True, refit=False, **settings) == [base]
    assert base.key != fitted.key and base.nbytes == fitted.nbytes
    assert fitted.score < base.score
    plain, refined = restarted.load(base), restarted.load(fitted)
    assert not plain._quant_config.activation_refit
    assert refined._quant_config.scale_refit == "hessian"
    assert torch.equal(plain.qweight.packed.data, refined.qweight.packed.data)
    assert torch.equal(plain.qweight.scale_offsets, refined.qweight.scale_offsets)
    assert torch.equal(plain.qweight.scale_steps, refined.qweight.scale_steps)
    assert fitted.score == pytest.approx(_local_error(source, refined, x, len(x))[2])


def test_resume_skips_finished_widths_and_isolates_requests(tmp_path, sample, monkeypatch):
    source, x = sample
    bank = VariantBank(tmp_path, "run")
    settings = {"seed": 11, "group_size": 128}

    def check_budget():
        if bank.lookup("p", (2,), gptq=False, **settings):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        bank.fit("p", source, (2, 3), activations=x, check_budget=check_budget, **settings)
    restarted = VariantBank(tmp_path, "run")
    assert restarted.lookup("p", (2, 3), gptq=False, **settings) is None
    (first,) = restarted.lookup("p", (2,), gptq=False, **settings)
    original = Quantizer.quantize_weight
    calls = []

    def count(self, *args, **kwargs):
        calls.append(self.cfg.bits)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Quantizer, "quantize_weight", count)
    variants = restarted.fit("p", source, (2, 3), activations=x, **settings)
    assert variants[0] == first
    assert restarted.fit("p", source, (2, 3), activations=torch.empty(0), **settings) == variants
    assert calls == [3]
    assert restarted.lookup("q", (2,), gptq=False, **settings) is None
    assert restarted.lookup("p", (2,), gptq=True, **settings) is None
    assert restarted.lookup("p", (2,), gptq=False, seed=11, group_size=64) is None
    (other,) = restarted.fit("p", source, (2,), seed=12, group_size=128, activations=x)
    assert other.key != first.key
    assert not torch.equal(bank.load(first).act_rotation.signs, bank.load(other).act_rotation.signs)
    foreign = VariantBank(tmp_path, "other-run")
    assert foreign.lookup("p", (2,), gptq=False, **settings) is None
    with pytest.raises(ValueError, match="identity"):
        foreign.load(first)
    with pytest.raises(ValueError, match="does not match"):
        restarted.load(replace(first, nbytes=0))
    with pytest.raises(ValueError, match="invalid variant key"):
        restarted.load(replace(first, key="../outside"))


@pytest.mark.parametrize("metadata", [False, True])
def test_corrupt_entry_is_not_accepted_or_replaced(tmp_path, sample, metadata):
    source, x = sample
    bank = VariantBank(tmp_path, "run")
    settings = {"seed": 2, "group_size": 128}
    (variant,) = bank.fit("p", source, (2,), activations=x, **settings)
    entry = tmp_path / variant.key
    if metadata:
        path = entry / "variant.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "score": -1}))
    else:
        path = entry / "variant.safetensors"
        path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        bank.lookup("p", (2,), gptq=False, **settings)
    with pytest.raises(ValueError, match="checksum"):
        bank.load(variant)
    with pytest.raises(ValueError, match="checksum"):
        bank.fit("p", source, (2,), activations=x, **settings)


def test_exclusive_publication_reuses_winner(tmp_path, sample, monkeypatch):
    source, x = sample
    bank = VariantBank(tmp_path, "run")
    original = Path.rename
    winner = None
    winner_inode = None

    def race(path, destination):
        nonlocal winner, winner_inode
        monkeypatch.setattr(Path, "rename", original)
        winner = bank.fit("p", source, (2,), seed=0, group_size=128, activations=x)
        winner_inode = destination.stat().st_ino
        return original(path, destination)

    monkeypatch.setattr(Path, "rename", race)
    result = bank.fit("p", source, (2,), seed=0, group_size=128, activations=x)
    assert result == winner
    assert (tmp_path / result[0].key).stat().st_ino == winner_inode
    assert list(tmp_path.iterdir()) == [tmp_path / result[0].key]


def test_interrupted_publication_leaves_no_partial_entry(tmp_path, sample, monkeypatch):
    source, x = sample
    bank = VariantBank(tmp_path, "run")

    def fail(path, destination):
        assert (path / "variant.safetensors").is_file()
        assert not destination.exists()
        raise OSError("write interrupted")

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError, match="write interrupted"):
        bank.fit("p", source, (2,), seed=0, group_size=128, activations=x)
    assert not list(tmp_path.iterdir())
    assert bank.lookup("p", (2,), seed=0, group_size=128, gptq=False) is None


def test_invalid_samples_do_not_publish(tmp_path, sample):
    source, x = sample
    bank = VariantBank(tmp_path, "run")
    for bad in (x[:0], x[..., :-1], x.fill_(float("nan"))):
        with pytest.raises(ValueError):
            bank.fit("proj", source, (2,), seed=0, group_size=4, activations=bad)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bias, block", [(True, 128), (False, 256)])
def test_ternary_packed_cost_forward_and_restart(tmp_path, bias, block):
    from rotquant.trits import TritLinear

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        source = nn.Linear(256, 5, bias=bias, dtype=torch.float16)
        x = torch.randn(2, 7, 256)
    bank = VariantBank(tmp_path, "run")
    opts = {"seed": 19, "block": block}
    assert bank.lookup_ternary("p", **opts) is None
    variant = bank.fit_ternary("p", source, activations=x, **opts)
    assert variant.bits == 2 and variant.format == "ptq1_0" and variant.rotation_block == block
    assert bank.lookup("p", (2,), seed=19, group_size=128, gptq=False) is None
    (scalar,) = bank.fit("p", source, (2,), seed=19, group_size=128, activations=x)
    assert scalar.key != variant.key and scalar.format == "scalar"
    assert scalar.nbytes > variant.nbytes
    restarted = VariantBank(tmp_path, "run")
    assert restarted.lookup_ternary("p", **opts) == variant
    assert restarted.lookup_ternary("p", seed=20, block=block) is None
    other_block = 128 if block == 256 else 256
    assert restarted.lookup_ternary("p", seed=19, block=other_block) is None
    assert VariantBank(tmp_path, "other").lookup_ternary("p", **opts) is None
    assert (
        restarted.fit_ternary(
            "p",
            source,
            activations=torch.empty(0),
            **opts,
            check_budget=lambda: pytest.fail("cache miss"),
        )
        == variant
    )
    restored = restarted.load(variant)
    assert isinstance(restored, TritLinear)
    assert not restored.fallback and restored._fp_cache is None
    assert restored._fallback_dtype == torch.float16
    assert restored.blocks.dtype == torch.uint8
    assert restored.blocks.shape == (5, 2, 28)
    assert restored.act_rotation.block == block
    assert torch.equal(restored.act_rotation.signs, RandomizedHadamard(256, **opts).signs)
    if bias:
        assert restored.bias.dtype == source.bias.dtype == torch.float16
        assert torch.equal(restored.bias, source.bias)
    else:
        assert restored.bias is None
    assert variant.nbytes == (
        restored.blocks.nbytes
        + restored.act_rotation.signs.nbytes
        + (source.bias.nbytes if bias else 0)
    )
    direct = TritLinear.from_linear(source, **opts)
    assert torch.equal(restored.blocks, direct.blocks)
    assert torch.equal(restored(x.half()), direct(x.half()))
    reference = source.float()(x)
    predicted = restored(x)
    signal = torch.nn.functional.linear(x, source.weight)
    relative_error = (predicted - reference).square().sum() / signal.square().sum()
    assert variant.score == pytest.approx(relative_error.item())
    with pytest.raises(ValueError, match="does not match"):
        restarted.load(replace(variant, format="scalar"))
    with pytest.raises(ValueError, match="does not match"):
        restarted.load(replace(variant, rotation_block=64))


def test_ternary_tail_reports_effective_block_and_validates_wire_bytes(tmp_path):
    from safetensors.torch import load, save_file

    from rotquant import checkpoint
    from rotquant.auto_bank import _digest

    bank = VariantBank(tmp_path, "run")
    source = nn.Linear(132, 3, bias=False)
    variant = bank.fit_ternary("p", source, seed=9, block=256, activations=torch.randn(5, 132))
    assert variant.rotation_block == 4
    assert variant.nbytes == 3 * 2 * 28 + 132
    assert bank.load(variant).act_rotation.block == 4

    # Even a checksummed file from a faulty writer must pass wire-format validation.
    path = tmp_path / variant.key / "variant.safetensors"
    manifest = path.with_suffix(".json")
    tensors = load(path.read_bytes())
    tensors["blocks"][0, 0, 0] = 1  # Noncanonical radix-three byte.
    save_file(tensors, path)
    record = json.loads(manifest.read_text())
    del record["metadata_sha256"]
    record["weights_sha256"] = checkpoint._sha256(path)
    record["metadata_sha256"] = _digest(record)
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="noncanonical"):
        bank.load(variant)


def test_ternary_honors_budget_and_integrity(tmp_path):
    source = nn.Linear(128, 3)
    x = torch.randn(8, 128)
    opts = {"seed": 25, "block": 128}
    bank = VariantBank(tmp_path, "run")

    def exhausted():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        bank.fit_ternary("p", source, activations=x, check_budget=exhausted, **opts)
    assert bank.lookup_ternary("p", **opts) is None
    with pytest.raises(ValueError, match="rotation block"):
        bank.lookup_ternary("p", seed=25, block=127)
    with pytest.raises(ValueError, match="nonempty calibration"):
        bank.fit_ternary("p", source, activations=x[:0], **opts)
    variant = bank.fit_ternary("p", source, activations=x, **opts)
    path = tmp_path / variant.key / "variant.safetensors"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        bank.lookup_ternary("p", **opts)
    with pytest.raises(ValueError, match="checksum"):
        bank.load(variant)
