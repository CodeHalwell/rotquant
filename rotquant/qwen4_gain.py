"""Small calibration-only corrections for packed Qwen4 routed expert mixtures."""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from . import qwen4_qat as qat


def dispatch(x, ids, scores, gate_up, down):
    """Return weighted expert outputs in the router's original slot order."""
    order = ids.flatten().argsort(stable=True)
    counts = torch.bincount(ids.flatten(), minlength=len(down)).tolist()
    out = x.new_empty((ids.numel(), x.shape[-1]))
    for e, slots in enumerate(order.split(counts)):
        if len(slots):
            gate, up = F.linear(x[slots // ids.shape[1]], gate_up[e].float()).chunk(2, -1)
            out[slots] = F.linear(F.silu(gate) * up, down[e].float())
    return out.view(*ids.shape, -1) * scores.unsqueeze(-1)


def fit(ids, weighted, target, experts, *, damping=0.25):
    """Fit one gain per expert, regularising towards the packed outputs.

    The local Gram includes co-routed experts. Never form a dense
    [tokens, all experts, hidden] tensor. One cold expert costs one identity
    coefficient. Target is the routed branch alone, excluding shared FFN.
    """
    if (
        ids.ndim != 2
        or ids.dtype != torch.long
        or not ids.numel()
        or weighted.ndim != 3
        or weighted.shape[:2] != ids.shape
        or target.shape != (len(ids), weighted.shape[-1])
        or not (ids >= 0).all()
        or not (ids < experts).all()
        or (ids.sort(1).values.diff(dim=1) == 0).any()
        or not (0 < damping <= 10)
    ):
        raise ValueError("Invalid calibration routes or ridge strength")
    residual = target - weighted.sum(1)
    gram = weighted.bmm(weighted.transpose(1, 2)).double()
    rhs = weighted.bmm(residual[..., None]).double()
    if not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
        raise ValueError("Non-finite calibration data")
    keys = ids[:, :, None] * experts + ids[:, None, :]
    matrix = (
        gram.new_zeros(experts**2)
        .scatter_add_(0, keys.flatten(), gram.flatten())
        .view(experts, experts)
    )
    vec = rhs.new_zeros(experts).scatter_add_(0, ids.flatten(), rhs.flatten())
    power = matrix.diagonal().mean()
    if not power > 0:
        raise ValueError("Zero calibration energy")
    matrix.diagonal().add_(power * damping)
    return (1 + torch.linalg.solve(matrix, vec)).clamp(0.5, 2.0).float()


def fold(frame, gain):
    """Scale a down projection in its original frame, then verify FP16 and checksum."""
    rows, width, group, _ = qat._verify(frame)
    if not 0.5 <= gain <= 2:
        raise ValueError("Invalid gain")
    offset = qat._HEADER.size + (rows + 7) // 8 + (width + 7) // 8 + group
    buffer = bytearray(frame[: -qat._DIGEST])
    scales = np.frombuffer(buffer, dtype="<f2", count=rows * (width // group), offset=offset)
    values = scales.astype(np.float32) * float(gain)
    if np.any(values > np.finfo(np.float16).max):
        raise ValueError("Gain overflow")
    scales[:] = values
    result = bytes(buffer) + hashlib.sha256(buffer).digest()
    qat._verify(result)
    return result
