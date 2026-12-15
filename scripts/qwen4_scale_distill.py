"""Teacher-guided FP16 scale refinement for fixed Qwen4 expert symbols."""

from __future__ import annotations

import math

import torch

from rotquant.moe_fit_cuda import PAYLOAD

GROUP = 128
STEPS = 5


def _validate(x, target, weights, restored, packed, ridge):
    if type(ridge) not in (float, int) or not math.isfinite(ridge) or ridge < 0:
        raise ValueError("Expected a finite nonnegative ridge")
    tensors = (x, target, weights, restored, packed)
    if any(not isinstance(t, torch.Tensor) or t.layout != torch.strided for t in tensors):
        raise ValueError("Expected strided tensors")
    if any(t.dtype != torch.float32 for t in tensors[:-1]) or packed.dtype != torch.uint8:
        raise ValueError(
            "Expected FP32 activations, targets, weights, reconstruction and uint8 pages"
        )
    if any(t.device != x.device for t in tensors):
        raise ValueError("All tensors must be on the same device")
    if restored.ndim != 3 or not restored.numel() or restored.size(2) % GROUP:
        raise ValueError("Expected nonempty [batch, out, in] with complete 128-wide groups")
    batch, rows, width = restored.shape
    if x.ndim != 3 or x.size(0) != batch or x.size(2) != width:
        raise ValueError("Expected activations [batch, samples, in]")
    if target.shape != (*x.shape[:2], rows) or weights.shape != x.shape[:2]:
        raise ValueError("Invalid teacher target or sample weight shape")
    groups = rows * (width // GROUP)
    if packed.shape not in [(batch, groups * (2 + n)) for n in PAYLOAD.values()]:
        raise ValueError("Expected packed expert matrices with FP16 scales followed by codes")


def _pcg(normal, rhs):
    """Solve many independent tiny systems with a fixed number of device-only steps."""
    inv = normal.diagonal(dim1=-2, dim2=-1).clamp_min(1e-20).reciprocal()
    residual = rhs
    direction = residual * inv
    energy = (residual * direction).sum(-1, keepdim=True)
    result = torch.zeros_like(rhs)
    for _ in range(min(STEPS, rhs.size(-1))):
        product = torch.bmm(normal, direction.unsqueeze(-1)).squeeze(-1)
        step = energy / (direction * product).sum(-1, keepdim=True).clamp_min(1e-30)
        result.addcmul_(step, direction)
        residual = torch.addcmul(residual, step, product, value=-1)
        scaled = residual * inv
        updated = (residual * scaled).sum(-1, keepdim=True)
        direction = torch.addcmul(scaled, updated / energy.clamp_min(1e-30), direction)
        energy = updated
    return result


def _correction(x, residual, weights, restored, ridge):
    batch, rows, width = restored.shape
    groups = width // GROUP
    inputs = x.unflatten(-1, (groups, GROUP))
    blocks = restored.unflatten(-1, (groups, GROUP))
    # Normalising per expert scales both the data and the penalty equally.
    importance = weights / weights.sum(1, keepdim=True).clamp_min(1e-30)
    power = (inputs.square().mean(-1) * importance.unsqueeze(-1)).sum(1)
    norm = torch.linalg.vector_norm(blocks, dim=-1).square()
    penalty = power[:, None] * norm * ridge

    # Contract 128 elements per group, avoiding a [B, out, samples, in] product.
    design = torch.einsum("bngd,bogd->bong", inputs, blocks).contiguous()
    weighted_t = (design * importance[:, None, :, None]).flatten(0, 1).transpose(1, 2)
    normal = torch.bmm(weighted_t, design.flatten(0, 1))
    rhs = torch.bmm(weighted_t, residual.transpose(1, 2).reshape(batch * rows, -1, 1))
    normal.diagonal(dim1=-2, dim2=-1).add_(penalty.flatten(0, 1)).add_(1e-20)
    return _pcg(normal, rhs.squeeze(-1)).view(batch, rows, groups)


def _round(old, delta):
    # An FP16 endpoint can round one representable value outside the gain interval.
    raw = old.float()
    candidate = (raw * (1 + delta).clamp(0.5, 1.5)).clamp(2**-24, 65504).half()
    outside = (candidate.float() > raw * 1.5) | (candidate.float() < raw * 0.5)
    candidate = torch.where(outside, torch.nextafter(candidate, old), candidate)
    usable = (old > 0) & torch.isfinite(old) & torch.isfinite(delta)
    return torch.where(usable, candidate, old)


def _loss(residual, weights):
    return (residual.square() * weights.unsqueeze(-1)).sum(1)


@torch.no_grad()
def distill(x, target, weights, restored, packed, *, ridge=0.25):
    """Refine each output row's 128-wide projection scales without changing symbols.

    x [B,N,in], target [B,N,out], nonnegative importance [B,N], and restored
    [B,out,in] are FP32. packed uses the uint8 layout of moe_fit_cuda.fit.
    The ridge shrinks gains towards one in proportion to weighted local input
    power times reconstructed group energy. Gains are bounded to [0.5, 1.5].
    Keep a row only on a strict improvement in weighted FP32 projection error
    after FP16 rounding. Empty, invalid or zero-mass experts retain their fit.

    The returned FP32 weights rescale the original reconstruction. Replaying
    the inverse FWHT with the new scales can differ by FP32 rounding.
    """
    _validate(x, target, weights, restored, packed, ridge)
    with torch.autocast(x.device.type, enabled=False):
        return _distill(x, target, weights, restored, packed, ridge)


def _distill(x, target, weights, restored, packed, ridge):
    result = packed.contiguous().clone()
    if not x.size(1):
        return result, restored.clone()
    batch, rows, width = restored.shape
    groups = width // GROUP
    end = 2 * rows * groups
    old = result[:, :end].view(torch.float16).view(batch, rows, groups)
    residual = target - torch.bmm(x, restored.transpose(1, 2))
    delta = _correction(x, residual, weights, restored, ridge)
    candidate = _round(old, delta)
    gain = torch.where(candidate == old, 1.0, candidate.float() / old.float())
    updated = (restored.unflatten(-1, (groups, GROUP)) * gain.unsqueeze(-1)).view_as(restored)
    trial = target - torch.bmm(x, updated.transpose(1, 2))
    valid = ((weights >= 0) & torch.isfinite(weights)).all(1, keepdim=True)
    keep = valid & (_loss(trial, weights) < _loss(residual, weights))
    old.copy_(torch.where(keep.unsqueeze(-1), candidate, old))
    return result, torch.where(keep.unsqueeze(-1), updated, restored)
