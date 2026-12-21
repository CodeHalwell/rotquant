"""Refit the existing FP16 scale of each Qwen4 GGML IQ block on CPU.

Each output row fits all of its 256-column blocks jointly. The ridge penalty
anchors multipliers at one and scales with the mean diagonal of the row's
Gram matrix. No integer code, sub-block scale, sign or layout changes.
"""

from __future__ import annotations

import math
import sys

import torch
from torch.nn import functional as F

from . import qwen4_iq as iq

_SHIFTS = torch.arange(0, 16, 4, dtype=torch.int32)


def _scales(blocks, kind):
    if kind == "IQ1_M":
        # ggml dequantize_row_iq1_m stores successive nibbles in the top
        # four bits of each of the final four little-endian uint16 words.
        nibbles = blocks[..., 49::2].int() >> 4
        bits = (nibbles << _SHIFTS).sum(-1, dtype=torch.int32).short()
        return bits.view(torch.float16).float()
    return blocks[..., :2].view(torch.float16).squeeze(-1).float()


def _write(blocks, kind, old, factors):
    # Bound the actual stored scales, including half-precision rounding at
    # the endpoints. A zero block stays zero, including for an empty design.
    lo, hi = old * 0.5, (old * 1.5).clamp_max(65504)
    rounded = (old * factors.clamp(0.5, 1.5)).clamp_max(65504).half()
    bits = rounded.view(torch.int16)
    bits.add_((rounded < lo).short()).sub_((rounded > hi).short())
    if kind == "IQ1_M":
        fields = blocks[..., 49::2]
        fields.bitwise_and_(15).bitwise_or_(((bits.int()[..., None] >> _SHIFTS) << 4).byte())
    else:
        blocks[..., :2].copy_(rounded.contiguous().view(torch.uint8).view(*old.shape, 2))


def _matrix(tensor, shape, name):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.layout != torch.strided
        or tensor.device.type != "cpu"
        or not tensor.is_floating_point()
        or tensor.shape != shape
    ):
        raise ValueError(f"Expected CPU floating {name} with shape {shape}")
    x = tensor.float()
    if x.numel() and not all(torch.isfinite(v) for v in torch.aminmax(x)):
        raise ValueError(f"Non-finite {name}")
    return x


def _solve(x, y, weight, ridge):
    rows, width = weight.shape
    blocks = width // 256
    # Batches of GEMMs over the block axis first, followed by tiny batched
    # systems over output rows. No Python loop over tokens or rows.
    features = x.reshape(len(x), blocks, 256).permute(1, 2, 0)
    weights = weight.reshape(rows, blocks, 256).transpose(0, 1)
    design = weights.bmm(features).transpose(0, 1).contiguous()
    residual = y.T - design.sum(1)
    rhs = design.bmm(residual[..., None])
    gram = design.bmm(design.transpose(1, 2))
    diag = gram.diagonal(dim1=1, dim2=2)
    diag.add_(diag.mean(1, keepdim=True).clamp_min(1e-20) * ridge)
    delta, info = torch.linalg.solve_ex(gram, rhs)
    if info.any() or not torch.isfinite(delta).all():
        raise ValueError("Invalid scale repair system")
    return 1 + delta.squeeze(-1)


@torch.no_grad()
def fit_projection(packed, kind, inputs, targets, *, ridge=0.5, threads=1, decoded=None):
    """Return fresh packed uint8 rows after a bounded scale-only ridge fit.

    Pass [samples, width] student inputs and [samples, rows] teacher targets
    for one expert. For down, feed hidden states from the repaired gate/up
    and the original BF16 expert's outputs on the same tokens. Supply the
    FP32 decode of these packed rows as `decoded` to reuse an existing decode.
    `threads` applies only to the optional native decoder.
    """
    iq._check(packed, kind, threads, packed=True)
    if (
        sys.byteorder != "little"
        or packed.ndim != 2
        or not isinstance(inputs, torch.Tensor)
        or inputs.ndim != 2
        or type(ridge) not in (float, int)
        or not math.isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError("Expected a single IQ matrix, 2D inputs and a positive finite ridge")
    rows = packed.shape[0]
    layout = iq.BLOCK_BYTES[kind]
    width = packed.shape[1] // layout * 256
    x = _matrix(inputs, (len(inputs), width), "inputs")
    y = _matrix(targets, (len(inputs), rows), "targets")
    out = packed.clone(memory_format=torch.contiguous_format)
    blocks = out.view(rows, -1, layout)
    old = _scales(blocks, kind)
    if not torch.isfinite(old).all() or (old < 0).any():
        raise ValueError("Invalid IQ block scales")
    if not len(x):
        return out
    if decoded is None:
        decoded = iq.dequantize(out, kind, threads=threads)
    elif not isinstance(decoded, torch.Tensor) or decoded.dtype != torch.float32:
        raise ValueError("Expected decoded FP32 weights")
    weight = _matrix(decoded, (rows, width), "decoded weights")
    with torch.autocast(device_type="cpu", enabled=False):
        factors = _solve(x, y, weight, ridge)
    _write(blocks, kind, old, factors)
    return out


@torch.no_grad()
def fit(weights, packed, kind, inputs, *, ridge=0.5, threads=4, teacher_inputs=None):
    """Fit one original projection, optionally with different teacher activations."""
    iq._check(packed, kind, threads, packed=True)
    if packed.ndim != 2 or not isinstance(inputs, torch.Tensor) or inputs.ndim != 2:
        raise ValueError("Expected 2D inputs and a single IQ matrix")
    width = packed.shape[1] // iq.BLOCK_BYTES[kind] * 256
    w = _matrix(weights, (len(packed), width), "weights")
    x = _matrix(
        inputs if teacher_inputs is None else teacher_inputs,
        (len(inputs), width),
        "teacher inputs",
    )
    with torch.autocast(device_type="cpu", enabled=False):
        target = F.linear(x, w)
    return fit_projection(packed, kind, inputs, target, ridge=ridge, threads=threads)
