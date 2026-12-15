"""Rotated sub-byte and W8 storage for Qwen3.5 vision linear layers.

Unpack to FP16 before loading the auxiliary model. Positional embeddings,
patch convolution, biases and normalisation tensors remain untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .auxiliary import publish_payload
from .pack import PackedTensor, unpack_indices
from .quantize import QuantConfig, Quantizer
from .rotate import RandomizedHadamard, fwht

_FORMAT = "rotquant-vision-w8-v1"
_GROUP = 128
_CHUNK_VALUES = 1 << 20
_PREFIX = "rotquant_vision."
_CENTROIDS = _PREFIX + "centroids"
_LINEAR = re.compile(
    r"model\.visual\.(?:blocks\.[0-9]+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])"
    r"|merger\.linear_fc[12])\.weight"
)


def _write(tensors, metadata, destination):
    destination = Path(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "packed.safetensors"
        save_file(tensors, staged, metadata=metadata)
        publish_payload(staged, destination)


def _encode(weight, quantizer, seed, bits=8):
    if weight.dtype != torch.float16 or weight.ndim != 2 or not weight.numel():
        raise ValueError("vision projections require nonempty FP16 matrices")
    rows, width = weight.shape
    if width % _GROUP:
        raise ValueError("vision width must be divisible by 128")
    rotation = RandomizedHadamard(width, block=_GROUP, seed=seed)
    codes = torch.empty((rows, width * bits // 8), dtype=torch.uint8)
    scales = torch.empty((rows, width // _GROUP), dtype=torch.float16)
    start = 0
    for chunk in weight.split(max(1, _CHUNK_VALUES // width)):
        block = quantizer.quantize_weight(rotation.rotate_weight(chunk.float()))
        end = start + len(chunk)
        if bits == 8:
            codes[start:end] = unpack_indices(block.packed).view_as(chunk)
        else:
            codes[start:end] = block.packed.data.view(torch.uint8).view(len(chunk), -1)
        scales[start:end] = block.scales
        start = end
    return codes, scales, rotation.signs


@torch.no_grad()
def pack_vision_w8(source: Path, destination: Path, *, seed: int = 0) -> dict:
    return pack_vision(source, destination, seed=seed, bits=8)


@torch.no_grad()
def pack_vision(source: Path, destination: Path, *, seed: int = 0, bits: int = 4) -> dict:
    """Pack the vision block and merger linears, keeping all other tensors intact."""
    if type(bits) is not int or bits not in (4, 5, 6, 8):
        raise ValueError("expected a vision width of 4, 5, 6 or 8")
    encoding = f"rotquant-vision-w{bits}-v1"
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with safe_open(source, framework="pt", device="cpu") as original:
        names = original.keys()
        selected = sorted(name for name in names if _LINEAR.fullmatch(name))
        if not selected or any(name.startswith(_PREFIX) for name in names):
            raise ValueError("expected an unpacked Qwen3.5 vision sidecar")
        quantizer = Quantizer(
            QuantConfig(bits=bits, group_size=_GROUP, scale="rms" if bits == 8 else "mse_search")
        )
        tensors = {name: original.get_tensor(name) for name in names if name not in selected}
        tensors[_CENTROIDS] = quantizer.codebook.centroids
        count = 0
        for name in selected:
            layer_seed = hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8]
            codes, scales, signs = _encode(
                original.get_tensor(name), quantizer, int.from_bytes(layer_seed, "little"), bits
            )
            tensors[_PREFIX + name + ".codes"] = codes
            tensors[_PREFIX + name + ".scales"] = scales
            tensors[_PREFIX + name + ".signs"] = signs
            count += codes.numel() * 8 // bits
        metadata = {
            "format": encoding,
            "source_metadata": json.dumps(original.metadata()),
            "matrices": json.dumps(selected),
        }
        _write(tensors, metadata, destination)
    return {
        "format": encoding,
        "seed": seed,
        "matrices": len(selected),
        "quantized_weights": count,
        "retained_tensors": len(names) - len(selected),
        "source_bytes": Path(source).stat().st_size,
        "packed_bytes": Path(destination).stat().st_size,
    }


def _decode(codes, scales, signs, centroids):
    if codes.ndim != 2 or not codes.numel() or codes.dtype != torch.uint8:
        raise ValueError("expected a nonempty W8 code matrix")
    rows, width = codes.shape
    if width % _GROUP or scales.shape != (rows, width // _GROUP) or signs.shape != (width,):
        raise ValueError("inconsistent vision tensor shapes")
    if signs.dtype != torch.int8 or not (signs.abs() == 1).all():
        raise ValueError("invalid vision signs")
    if scales.dtype != torch.float16 or not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("invalid vision scales")
    weight = torch.empty_like(codes, dtype=torch.float16)
    stride = max(1, _CHUNK_VALUES // width)
    for start in range(0, rows, stride):
        section = slice(start, start + stride)
        rotated = centroids[codes[section].long()].reshape(-1, width // _GROUP, _GROUP)
        rotated.mul_(scales[section, :, None])
        weight[section] = fwht(rotated).view(-1, width) * signs
    if not torch.isfinite(weight).all():
        raise ValueError("decoded vision weights exceed finite FP16")
    return weight


@torch.inference_mode()
def unpack_vision_w8(source: Path, destination: Path) -> None:
    unpack_vision(source, destination, expected_bits=8)


@torch.inference_mode()
def unpack_vision(source: Path, destination: Path, *, expected_bits=None) -> None:
    """Reconstruct FP16 weights from the stored codebook, codes, scales and signs."""
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with safe_open(source, framework="pt", device="cpu") as packed:
        metadata = packed.metadata() or {}
        widths = {f"rotquant-vision-w{bits}-v1": bits for bits in (4, 5, 6, 8)}
        bits = widths.get(metadata.get("format"))
        if bits is None or (expected_bits is not None and expected_bits != bits):
            raise ValueError("unsupported vision format")
        selected = json.loads(metadata.get("matrices", "null"))
        if (
            not isinstance(selected, list)
            or not selected
            or any(not isinstance(k, str) or not _LINEAR.fullmatch(k) for k in selected)
            or len(set(selected)) != len(selected)
        ):
            raise ValueError("invalid vision matrix list")
        keys = set(packed.keys())
        expected = {
            _PREFIX + name + suffix
            for name in selected
            for suffix in (".codes", ".scales", ".signs")
        }
        expected.add(_CENTROIDS)
        if {key for key in keys if key.startswith(_PREFIX)} != expected or any(
            _LINEAR.fullmatch(key) for key in keys
        ):
            raise ValueError("inconsistent packed vision tensor names")
        centroids = packed.get_tensor(_CENTROIDS)
        if (
            centroids.dtype != torch.float32
            or centroids.shape != (1 << bits,)
            or not torch.isfinite(centroids).all()
            or not (centroids.diff() > 0).all()
        ):
            raise ValueError("invalid vision codebook")
        tensors = {key: packed.get_tensor(key) for key in keys - expected}
        for name in selected:
            codes = packed.get_tensor(_PREFIX + name + ".codes")
            if bits != 8:
                if (
                    codes.ndim != 2
                    or codes.dtype != torch.uint8
                    or not codes.numel()
                    or codes.size(1) % (bits * 16)
                ):
                    raise ValueError("invalid sub-byte vision rows")
                shape = (codes.size(0), codes.size(1) * 8 // bits)
                words = codes.flatten().view(torch.int32)
                codes = unpack_indices(PackedTensor(words, shape, bits, shape[0] * shape[1])).byte()
            tensors[name] = _decode(
                codes,
                packed.get_tensor(_PREFIX + name + ".scales"),
                packed.get_tensor(_PREFIX + name + ".signs"),
                centroids,
            )
        original = json.loads(metadata.get("source_metadata", "null"))
        if original is not None and (
            not isinstance(original, dict)
            or any(not isinstance(value, str) for value in original.values())
        ):
            raise ValueError("invalid original vision metadata")
        _write(tensors, original, destination)
