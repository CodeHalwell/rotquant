"""Byte-level reference and inference tests for PTQ1_0."""

import itertools
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from rotquant import trits
from rotquant.rotate import RandomizedHadamard
from rotquant.ternary import TernaryConfig, TernaryLinear
from rotquant.trits import TritLinear, pack_trits, unpack_trits


@pytest.mark.parametrize("width,rotation,fixed", [(256, 256, True), (131, 1, False)])
def test_repack_ternary_qat_preserves_learned_weights(monkeypatch, width, rotation, fixed):
    monkeypatch.setattr(trits, "_TILE_ELEMENTS", 512)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        student = TernaryLinear.from_linear(
            nn.Linear(width, 35), TernaryConfig(rotation_block=rotation, seed=57)
        )
        value = torch.randn(3, width)
    if fixed:
        student.freeze_assignments()
    with torch.no_grad():
        student.log_scales.add_(0.125)
        if not fixed:
            student.latent_weight[0].neg_()
    source = student.to_quant_linear()
    compact = TritLinear.from_quant_linear(source)
    codes, scales = unpack_trits(compact.blocks, width)
    assert torch.equal(codes, student.hard_codes())
    assert torch.equal(scales, source.qweight.scales)
    assert torch.equal(compact.dequantize(), student.quantized_weight())
    assert torch.equal(compact(value), student(value))
    assert torch.equal(compact.enable_fallback()(value), student(value))
    if width == 256:
        assert (
            compact.blocks.numel() * 34 == (source.qweight.packed.data.nbytes + scales.nbytes) * 28
        )
    source.qweight.scales.zero_()
    source.act_rotation.signs.neg_()
    assert torch.equal(compact(value), student(value))


def test_repack_rejects_incompatible_qat_or_reserved_symbol():
    other = TernaryLinear.from_linear(nn.Linear(128, 2), TernaryConfig(group_size=64))
    with pytest.raises(ValueError, match="per 128"):
        TritLinear.from_quant_linear(other.to_quant_linear())
    source = TernaryLinear.from_linear(nn.Linear(128, 2)).to_quant_linear()
    source.qweight.packed.data[0] |= 3
    with pytest.raises(ValueError, match="reserved code"):
        TritLinear.from_quant_linear(source)


def test_prism_interleaved_reference_bytes_and_scale():
    # Independent scalar implementation of ggml quantize_row_ptq1_0_ref for
    # x[i] = 1.625 * (((37*i + 17)**2 % 101) % 3 - 1). FP16 scale is 0x3e80.
    wire = bytes.fromhex(
        "17 80 90 9f cf 55 af 95 79 7f 38 66 cf 7c b9 22 93 1c 99 8e 46 92 80 61 fa 62 80 3e"
    )
    codes = torch.tensor(
        [[((37 * i + 17) ** 2 % 101) % 3 - 1 for i in range(128)]], dtype=torch.int8
    )
    scales = torch.tensor([[1.625]], dtype=torch.float16)
    expected = torch.tensor(list(wire), dtype=torch.uint8).view(1, 1, 28)
    assert torch.equal(pack_trits(codes, scales), expected)
    decoded, actual_scales = unpack_trits(expected, 128)
    assert torch.equal(decoded, codes)
    assert torch.equal(actual_scales, scales)


def test_all_five_and_four_digit_bytes_follow_ceiling_and_ranges():
    # Exhaust the 243 qs and 81 qh patterns at every lane.
    patterns = torch.tensor(list(itertools.product((-1, 0, 1), repeat=5)), dtype=torch.int8)
    codes = torch.cat(
        [
            patterns.repeat_interleave(16, dim=1),
            patterns.repeat_interleave(8, dim=1),
            patterns[:, :4].repeat_interleave(2, dim=1),
        ],
        dim=1,
    )
    scales = torch.ones(len(codes), 1, dtype=torch.float16)
    blocks = pack_trits(codes, scales)
    for i, row in enumerate(blocks[:, 0]):
        assert row[:24].tolist() == [math.ceil(i * 256 / 243)] * 24
        assert row[24:26].tolist() == [math.ceil((i // 3) * 256 / 81)] * 2
    assert torch.equal(unpack_trits(blocks, 128)[0], codes)


@pytest.mark.parametrize("width", [1, 39, 80, 120, 127, 128, 129, 256, 269])
def test_roundtrip_with_partial_groups_and_noncontiguous_inputs(width):
    groups = (width + 127) // 128
    codes = torch.randint(-1, 2, (width, 3), generator=torch.Generator().manual_seed(width)).T
    scales = torch.tensor([[2**-24, 65504.0, 0.0625]] * groups, dtype=torch.float16).T
    blocks = pack_trits(codes, scales)
    assert blocks.shape == (3, groups, 28) and blocks.dtype == torch.uint8
    assert blocks.nbytes == 3 * groups * 28
    decoded, restored = unpack_trits(blocks, width)
    assert decoded.dtype == torch.int8 and restored.dtype == torch.float16
    assert torch.equal(decoded, codes) and torch.equal(restored, scales)
    padded, _ = unpack_trits(blocks, groups * 128)
    assert not padded[:, width:].any()


def test_reject_invalid_scales_trits_and_width():
    codes = torch.zeros(1, 4)
    scales = torch.zeros(1, 1, dtype=torch.float16)
    # Prism encodes a completely zero block with an amax of zero.
    blocks = pack_trits(codes, scales)
    assert blocks.flatten().tolist() == [128] * 24 + [127, 127, 0, 0]
    assert torch.equal(unpack_trits(blocks, 4)[0], codes)
    for scale in (-0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="scales"):
            pack_trits(codes, torch.full_like(scales, scale))
    with pytest.raises(ValueError, match="zero scale"):
        pack_trits(codes + 1, scales)
    with pytest.raises(ValueError, match="FP16 scales"):
        pack_trits(codes, scales.float())
    for symbol in (0.1, 2, -2, float("nan")):
        with pytest.raises(ValueError, match="trit"):
            pack_trits(codes + symbol, scales + 1)
    for width in (0, -1, 129, True):
        with pytest.raises(ValueError):
            unpack_trits(blocks, width)
    with pytest.raises(ValueError, match="blocks"):
        unpack_trits(blocks[..., :-1], 4)


@pytest.mark.parametrize("corruption", ["unused_byte", "qh", "scale", "zero", "padding"])
def test_reject_corrupt_blocks_at_unpack_constructor_and_validate(corruption):
    codes = torch.ones(1, 129, dtype=torch.int8)
    scales = torch.ones(1, 2, dtype=torch.float16)
    blocks = pack_trits(codes, scales)
    rotation = RandomizedHadamard(129, block=1)
    layer = TritLinear(blocks.clone(), rotation)
    if corruption == "unused_byte":
        blocks[0, 0, 0] = 1  # ceil(q * 256 / 243) can never be 1.
    elif corruption == "qh":
        blocks[0, 0, 24] = 2  # q = 1 is legal only for qs.
    elif corruption == "scale":
        blocks[0, 0, 27] = 0x7E
    elif corruption == "zero":
        blocks[0, 0, 26:] = 0
    else:
        blocks = pack_trits(F.pad(codes, (0, 1), value=1), scales)
    layer.blocks.copy_(blocks)
    with pytest.raises(ValueError):
        layer.validate()
    with pytest.raises(ValueError):
        unpack_trits(blocks, 129)
    with pytest.raises(ValueError):
        TritLinear(blocks, rotation)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_tiled_fit_is_exact_ternary_initializer_and_has_no_dense_state(dtype, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(80)
        source = nn.Linear(160, 7, dtype=dtype)
        x = torch.randn(2, 3, 160, dtype=dtype)
    reference = TernaryLinear(source, TernaryConfig(group_size=128, rotation_block=32, seed=13))
    monkeypatch.setattr(trits, "_TILE_ELEMENTS", 512)
    calls = []
    layer = TritLinear.from_linear(source, seed=13, check_budget=lambda: calls.append(1))
    assert len(calls) >= 4
    assert layer.act_rotation.block == 32
    assert layer._fallback_dtype == dtype
    assert layer.dequantize().dtype == torch.float32
    assert torch.equal(layer.dequantize(), reference.quantized_weight())
    assert torch.equal(layer(x), reference(x))
    assert not list(layer.parameters()) and not layer.fallback and layer._fp_cache is None
    assert set(layer.state_dict()) == {"blocks", "act_rotation.signs", "bias"}
    layer.enable_fallback()
    assert layer.fallback and layer._fp_cache.dtype == dtype
    assert set(layer.state_dict()) == {"blocks", "act_rotation.signs", "bias"}
    assert torch.equal(layer(x), reference(x))
    layer.fallback = False
    layer._fp_cache.zero_()
    assert torch.equal(layer(x), reference(x))


def test_dtype_moves_preserve_blocks_and_rebuild_from_exact_fp16_scales():
    codes = torch.ones(2, 128)
    scales = torch.tensor([[1.001], [1.003]], dtype=torch.float16)
    blocks = pack_trits(codes, scales)
    layer = TritLinear(blocks.clone(), RandomizedHadamard(128, seed=5))
    assert layer.bfloat16()._fallback_dtype == torch.bfloat16
    layer.enable_fallback()
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        layer.to(dtype=dtype)
        assert layer._fallback_dtype == layer._fp_cache.dtype == dtype
        assert torch.equal(layer.blocks, blocks)
        assert layer.act_rotation.signs.dtype == torch.int8
        assert torch.equal(layer._fp_cache, layer.dequantize().to(dtype))
    replacement = TritLinear(pack_trits(-codes, scales), RandomizedHadamard(128, seed=7))
    layer.load_state_dict(replacement.state_dict())
    inputs = torch.ones(3, 128)
    assert torch.equal(layer(inputs), replacement(inputs))
    assert set(layer.state_dict()) == {"blocks", "act_rotation.signs"}


def test_fit_rejects_invalid_source_and_obeys_budget():
    source = nn.Linear(128, 8)

    def expired():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        TritLinear.from_linear(source, check_budget=expired)
    layer = TritLinear.from_linear(source)
    layer.act_rotation.signs[1] = 0
    with pytest.raises(ValueError, match="signs"):
        layer.validate()
    with torch.no_grad():
        source.weight[0, 1] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        TritLinear.from_linear(source)
