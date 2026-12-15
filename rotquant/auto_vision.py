"""Fit the Qwen3.5 vision tower directly into a multimodal packed checkpoint."""

from __future__ import annotations

import hashlib
import math

import torch
from torch import nn

from ._internal import get_parent
from .linear import QuantLinear
from .pack import PackedTensor
from .quantize import QuantConfig, QuantizedWeight, Quantizer
from .rotate import RandomizedHadamard
from .vision_packing import _CHUNK_VALUES, _GROUP, _LINEAR


def _targets(model, *, meta=False):
    config = getattr(model, "config", None)
    depth = getattr(getattr(config, "vision_config", None), "depth", None)
    if getattr(config, "model_type", None) != "qwen3_5" or type(depth) is not int or depth < 1:
        raise ValueError("vision packing requires a Qwen3.5 multimodal model")
    layers = {
        path: layer for path, layer in model.named_modules() if _LINEAR.fullmatch(path + ".weight")
    }
    if len(layers) != depth * 4 + 2 or any(
        type(layer) is not nn.Linear or not layer.weight.is_floating_point()
        for layer in layers.values()
    ):
        raise ValueError("expected the complete dense Qwen3.5 vision tower and merger")
    devices = {layer.weight.device for layer in layers.values()}
    if len(devices) != 1 or (next(iter(devices)).type == "meta") != meta:
        raise ValueError("vision projections must be loaded on one device")
    return layers


def _mlp_layers(layers, count):
    names = [name for name in sorted(layers) if ".mlp.linear_fc" in name]
    if not 0 < count <= len(names):
        raise ValueError("unsupported W3 projection count")
    if len({layers[k].weight.numel() for k in names}) != 1:
        raise ValueError("mixed vision requires equal-sized MLP projections")
    return names


def vision_estimate(model, bits, *, w3_mlps=0):
    """Mirror the independently word-padded matrices and one shared FP32 table."""
    targets = _targets(model, meta=True)
    layers = targets.values()
    dense = sum(layer.weight.nbytes for layer in layers)
    codes = sum(4 * ((layer.weight.numel() * bits + 31) // 32) for layer in layers)
    scales = sum(2 * layer.out_features * math.ceil(layer.in_features / _GROUP) for layer in layers)
    signs = sum(layer.in_features for layer in layers)
    if w3_mlps:
        if bits != 4:
            raise ValueError("mixed vision requires W4")
        names = _mlp_layers(targets, w3_mlps)
        n = targets[names[0]].weight.numel()
        codes -= w3_mlps * 4 * (math.ceil(4 * n / 32) - math.ceil(3 * n / 32))
        codes += 4 * 8  # One additional W3 codebook.
    return {
        "matrices": len(layers),
        "bits": bits,
        "replaced_bytes": dense,
        **({"w3_count": w3_mlps} if w3_mlps else {}),
        "packed_bytes": codes + scales + signs + 4 * (1 << bits),
    }


def _fit(layer, quantizer, seed, device, check):
    """Match the sidecar's row chunks, keeping the quantizer's native packed words."""
    rows, width = layer.weight.shape
    bits = quantizer.cfg.bits
    rotation = RandomizedHadamard(width, block=_GROUP, seed=seed, device=device)
    # A tiny tower can have a partial last group. Only the final chunk may
    # have a partial storage word, so intermediate chunks end on word boundaries.
    period = 32 // math.gcd(32, width * bits)
    step = max(1, _CHUNK_VALUES // (width * period)) * period
    words, scales = [], []
    for chunk in layer.weight.split(step):
        check()
        rotated = rotation.rotate_weight(chunk.to(device=device, dtype=torch.float32))
        block = quantizer.quantize_weight(rotated)
        words.append(block.packed.data)
        scales.append(block.scales)
    packed = PackedTensor(torch.cat(words), (rows * width,), bits, rows * width)
    weight = QuantizedWeight(packed, torch.cat(scales), quantizer.codebook, _GROUP, rows, width)
    return QuantLinear(weight, rotation, layer.bias, fallback_dtype=layer.weight.dtype).eval()


@torch.no_grad()
def fit_vision(model, bits, seed, check, progress, *, w3_mlps=0):
    """Replace only vision attention, MLP and merger linears after a complete fit.

    Add qweight_bytes to the post-fit _Patcher.dense total. That total already
    includes the stored signs and biases. Both weight totals exclude biases.
    """
    if type(bits) is not int or bits not in (4, 5, 6, 8):
        raise ValueError("expected a vision width of 4, 5, 6 or 8")
    check()
    layers = _targets(model)
    target = next(iter(layers.values())).weight.device
    device = target if target.type == "cuda" else torch.device("cpu")
    quantizer = Quantizer(
        QuantConfig(bits=bits, group_size=_GROUP, scale="rms" if bits == 8 else "mse_search")
    )
    quantizer.codebook = quantizer.codebook.to(device)
    book = quantizer.codebook.to(target) if target != device else quantizer.codebook
    result = {}
    codes = scales = signs = 0
    for i, (path, layer) in enumerate(sorted(layers.items()), 1):
        digest = hashlib.sha256(f"{seed}:{path}.weight".encode()).digest()
        packed = _fit(layer, quantizer, int.from_bytes(digest[:8], "little"), device, check)
        if target != device:
            packed.to(device=target)
            packed.qweight.codebook = book
        result[path] = packed
        codes += packed.qweight.packed.data.nbytes
        scales += packed.qweight.scales.nbytes
        signs += packed.act_rotation.signs.nbytes
        if i % 16 == 0 or i == len(layers):
            progress(f"Vision W{bits} on {device} · {i}/{len(layers)} projections")

    mixed = {}
    book_bytes = book.centroids.nbytes
    if w3_mlps:
        if bits != 4:
            raise ValueError("mixed vision requires W4")
        mixed = _w3_mlps(layers, result, seed, device, check, w3_mlps)
        for path, packed in mixed.items():
            codes += packed.qweight.packed.data.nbytes - result[path].qweight.packed.data.nbytes
            result[path] = packed.to(device=target) if target != device else packed
        book_bytes += 4 * 8
    check()
    for path, packed in result.items():
        parent, attr = get_parent(model, path)
        setattr(parent, attr, packed)
    qweight_bytes = codes + scales + book_bytes
    return {
        "bits": bits,
        "seed": seed,
        "device": str(device),
        "matrices": len(layers),
        "quantized_weights": sum(layer.weight.numel() for layer in layers.values()),
        "original_bytes": sum(layer.weight.nbytes for layer in layers.values()),
        "packed_bytes": qweight_bytes + signs,
        "qweight_bytes": qweight_bytes,
        "code_bytes": codes,
        "scale_bytes": scales,
        "codebook_bytes": book_bytes,
        **({"w3_mlps": sorted(mixed)} if mixed else {}),
        "rotation_bytes": signs,
    }


def _w3_mlps(layers, result, seed, device, check, count):
    """Rank equal-cost MLP downgrades by the extra relative weight error."""
    candidates = []
    quantizer = Quantizer(QuantConfig(bits=3, group_size=_GROUP, scale="mse_search"))
    quantizer.codebook = quantizer.codebook.to(device)
    for path in _mlp_layers(layers, count):
        layer = layers[path]
        digest = hashlib.sha256(f"{seed}:{path}.weight".encode()).digest()
        trial = _fit(layer, quantizer, int.from_bytes(digest[:8], "little"), device, check)
        target = trial.act_rotation.rotate_weight(
            layer.weight.to(device=device, dtype=torch.float32)
        )
        delta = (trial.qweight.dequantize() - target).square().sum() - (
            result[path].qweight.dequantize().to(device) - target
        ).square().sum()
        cost = (delta / target.square().sum().clamp_min(1e-30)).item()
        candidates.append((cost, path, trial))
    return {path: layer for _, path, layer in sorted(candidates)[:count]}
