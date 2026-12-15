import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from rotquant import vision_packing
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard
from rotquant.vision_packing import pack_vision_w8, unpack_vision_w8
from scripts.pack_vision_w8 import audit_vision_w8

_QKV = "model.visual.blocks.0.attn.qkv.weight"
_MERGER = "model.visual.merger.linear_fc2.weight"
_PACKED = f"rotquant_vision.{_QKV}."


@pytest.fixture
def example(tmp_path):
    source = tmp_path / "auxiliary.safetensors"
    generator = torch.Generator().manual_seed(9)
    matrices = torch.randn(64, 256, generator=generator).half()
    save_file(
        {
            _QKV: matrices,
            _MERGER: matrices[:4].clone(),
            "model.visual.pos_embed.weight": matrices[:2].clone(),
            "model.visual.patch_embed.proj.weight": torch.zeros(4, 3, 2, 16, 16).half(),
            "model.visual.blocks.0.attn.qkv.bias": torch.ones(64).half(),
            "model.language_model.layers.0.mlp.up_proj.weight": matrices[:2].clone(),
        },
        source,
        metadata={"origin": "example"},
    )
    return source, tmp_path / "vision-w8.safetensors", tmp_path / "reconstructed.safetensors"


def test_reconstructs_original_quantizer_with_chunk_boundaries(example, monkeypatch):
    source, packed, output = example
    monkeypatch.setattr(vision_packing, "_CHUNK_VALUES", 3 * 256)
    report = pack_vision_w8(source, packed, seed=41)
    assert report["matrices"] == 2
    assert report["quantized_weights"] == 68 * 256
    assert report["retained_tensors"] == 4
    assert report["packed_bytes"] == packed.stat().st_size < report["source_bytes"]
    unpack_vision_w8(packed, output)
    raw, storage, decoded = map(load_file, (source, packed, output))
    assert raw.keys() == decoded.keys()
    with safe_open(output, framework="pt") as restored:
        assert restored.metadata() == {"origin": "example"}
    for key in raw.keys() - {_QKV, _MERGER}:
        assert torch.equal(decoded[key], raw[key])
        assert torch.equal(storage[key], raw[key])
    assert storage[_PACKED + "codes"].dtype == torch.uint8
    assert storage[_PACKED + "scales"].dtype == torch.float16
    assert storage[_PACKED + "signs"].dtype == torch.int8
    rotation = RandomizedHadamard(256, block=128, seed=0)
    rotation.signs.copy_(storage[_PACKED + "signs"])
    quantizer = Quantizer(QuantConfig(bits=8, group_size=128, scale="rms"))
    expected = quantizer.quantize_weight(rotation.rotate_weight(raw[_QKV].float()))
    assert torch.equal(expected.scales, storage[_PACKED + "scales"])
    assert torch.equal(rotation.inverse_activation(expected.dequantize()).half(), decoded[_QKV])
    audit = audit_vision_w8(source, packed)
    assert audit["quantized_weights"] == report["quantized_weights"]
    assert 0 < audit["weight_nmse"] < 0.001
    with pytest.raises(FileExistsError):
        pack_vision_w8(source, packed)
    with pytest.raises(FileExistsError):
        unpack_vision_w8(packed, source)


@pytest.mark.parametrize("shape", [(4, 120), (4,), (0, 128)])
def test_rejects_invalid_selected_matrices(tmp_path, shape):
    source, packed = tmp_path / "source", tmp_path / "packed"
    save_file({_QKV: torch.ones(shape, dtype=torch.float16)}, source)
    with pytest.raises(ValueError, match="vision"):
        pack_vision_w8(source, packed)
    assert not packed.exists()


def test_text_only_is_never_quantized(tmp_path):
    source, packed = tmp_path / "source", tmp_path / "packed"
    save_file({"model.layers.0.attn.qkv.weight": torch.zeros(32, 128).half()}, source)
    with pytest.raises(ValueError, match="vision sidecar"):
        pack_vision_w8(source, packed)
    assert not packed.exists()


@pytest.mark.parametrize("defect", ["signs", "scales", "codes", "centroids", "missing"])
def test_invalid_packed_metadata_is_not_published(example, tmp_path, defect):
    source, packed, output = example
    pack_vision_w8(source, packed)
    stored = load_file(packed)
    with safe_open(packed, framework="pt") as handle:
        metadata = handle.metadata()
    if defect == "missing":
        del stored[_PACKED + "signs"]
    elif defect == "centroids":
        stored["rotquant_vision.centroids"][0] = float("nan")
    elif defect == "codes":
        stored[_PACKED + defect] = stored[_PACKED + defect].float()
    else:
        stored[_PACKED + defect].zero_()
    invalid = tmp_path / "invalid.safetensors"
    save_file(stored, invalid, metadata=metadata)
    with pytest.raises(ValueError):
        unpack_vision_w8(invalid, output)
    assert not output.exists()


@pytest.mark.parametrize("bits", [4, 5, 6])
def test_subbyte_sidecar_roundtrip_and_width_check(example, bits):
    source, packed, output = example
    receipt = vision_packing.pack_vision(source, packed, bits=bits, seed=37)
    assert receipt["quantized_weights"] == 68 * 256
    with pytest.raises(ValueError, match="unsupported"):
        unpack_vision_w8(packed, output)
    vision_packing.unpack_vision(packed, output, expected_bits=bits)
    raw, storage, decoded = map(load_file, (source, packed, output))
    assert storage[_PACKED + "codes"].nbytes == 64 * 256 * bits // 8
    rotation = RandomizedHadamard(256, block=128)
    rotation.signs.copy_(storage[_PACKED + "signs"])
    quantizer = Quantizer(QuantConfig(bits=bits, group_size=128, scale="mse_search"))
    expected = quantizer.quantize_weight(rotation.rotate_weight(raw[_QKV].float()))
    assert torch.equal(rotation.inverse_activation(expected.dequantize()).half(), decoded[_QKV])
    for key in raw.keys() - {_QKV, _MERGER}:
        assert torch.equal(raw[key], decoded[key])
