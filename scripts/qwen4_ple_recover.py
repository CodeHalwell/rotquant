"""Fit shared or per-head linear corrections to compressed Qwen4 n-gram rows."""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise

import torch

_WIDTH = 128
_HEADS = 16
_ROWS = 128 * 1_250_028
# Exact ngram_heads_offsets from Qwen4-35B-A3B layer 1. Hash ranges use
# successive prime lengths, independent of the 128 equal-width storage shards.
_STARTS = (
    0,
    10_000_019,
    20_000_098,
    30_000_201,
    40_000_322,
    50_000_461,
    60_000_602,
    70_000_771,
    80_000_960,
    90_001_183,
    100_001_412,
    110_001_659,
    120_001_912,
    130_002_173,
    140_002_444,
    150_002_747,
)


@lru_cache(maxsize=8)
def _boundaries(device):
    return torch.tensor(_STARTS[1:], device=device, dtype=torch.long)


def _validate(row_ids, packed, teacher, groups):
    if type(groups) is not int or groups not in (1, _HEADS):
        raise ValueError("Expected one shared map or 16 head maps")
    tensors = (row_ids, packed, teacher)
    if any(t.device.type != "cpu" or t.layout != torch.strided for t in tensors):
        raise ValueError("Expected strided CPU calibration tensors")
    if row_ids.dtype != torch.long or row_ids.ndim != 1:
        raise ValueError("Expected a vector of int64 n-gram row IDs")
    if len(row_ids) and (row_ids[0] < 0 or row_ids[-1] >= _ROWS or (row_ids.diff() <= 0).any()):
        raise ValueError("Expected sorted unique global n-gram row IDs in range")
    for t in (packed, teacher):
        if t.shape != (len(row_ids), _WIDTH) or t.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Expected BF16 or FP32 n-gram rows of width 128")
        if not t.isfinite().all():
            raise ValueError("Non-finite n-gram row")


def _solve(packed, teacher):
    # Fit X Δ ≈ Y - X, equivalent to a ridge prior centred on the identity.
    gram = torch.zeros((_WIDTH, _WIDTH), device="cpu", dtype=torch.float64)
    rhs = torch.zeros_like(gram)
    for start in range(0, len(packed), 4096):
        x = packed[start : start + 4096].double()
        error = teacher[start : start + 4096].double().sub_(x)
        gram.addmm_(x.T, x)
        rhs.addmm_(x.T, error)
    penalty = 0.25 * gram.diagonal().mean()
    if penalty == 0:
        return rhs
    gram.diagonal().add_(penalty)
    return torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))


@torch.no_grad()
def fit(
    row_ids: torch.Tensor,
    packed: torch.Tensor,
    teacher: torch.Tensor,
    *,
    groups: int = 16,
) -> torch.Tensor:
    """Fit on sorted unique training rows. Return CPU FP16 residual maps [groups,128,128]."""
    _validate(row_ids, packed, teacher, groups)
    splits = [0, len(row_ids)]
    if groups == _HEADS:
        splits[1:1] = torch.searchsorted(row_ids.contiguous(), _boundaries(row_ids.device)).tolist()
    result = torch.zeros((groups, _WIDTH, _WIDTH), device="cpu", dtype=torch.float16)
    for i, (start, stop) in enumerate(pairwise(splits)):
        if stop > start:
            result[i] = _solve(packed[start:stop], teacher[start:stop])
    if not result.isfinite().all():
        raise ValueError("N-gram correction exceeds the FP16 range")
    return result


def _residual(ids, rows, matrices):
    heads = torch.bucketize(ids.contiguous(), _boundaries(ids.device), right=True)
    if ids.ndim and ids.size(-1) == _HEADS and ids.numel() <= 2048:
        if ids.device.type == "cpu":
            expected = torch.arange(_HEADS, device="cpu").expand_as(ids)
            if torch.equal(heads, expected):
                by_head = rows.view(-1, _HEADS, _WIDTH).transpose(0, 1)
                return torch.bmm(by_head, matrices).transpose(0, 1).reshape_as(rows)
        # Avoid synchronizing a GPU predicate to choose the ordered fast path.
        # Score all heads in parallel (at most 16 MiB) and gather by real ID,
        # including repeated or shuffled heads in a 16-column request.
        results = torch.bmm(rows.expand(_HEADS, -1, -1), matrices)
        index = heads.reshape(1, -1, 1).expand(1, -1, _WIDTH)
        return results.gather(0, index).squeeze(0)
    # The largest per-row matrix gather is 256 * 128 * 128 * 4 = 16 MiB.
    result = torch.empty_like(rows)
    flat = heads.reshape(-1)
    for start in range(0, len(rows), 256):
        part = slice(start, start + 256)
        maps = matrices.index_select(0, flat[part])
        result[part] = torch.bmm(rows[part, None], maps).squeeze(1)
    return result


def apply(ids: torch.Tensor, packed: torch.Tensor, matrices: torch.Tensor) -> torch.Tensor:
    """Add the learned residual to decoded rows using pre-expanded device FP32 maps."""
    if ids.dtype not in (torch.int32, torch.int64) or packed.shape != (*ids.shape, _WIDTH):
        raise ValueError("Expected integer IDs and one 128-wide vector per ID")
    if matrices.shape not in ((1, _WIDTH, _WIDTH), (_HEADS, _WIDTH, _WIDTH)):
        raise ValueError("Expected one shared map or 16 head maps")
    if matrices.dtype != torch.float32 or not packed.is_floating_point():
        raise ValueError("Expected floating-point rows and FP32 maps")
    if ids.device != packed.device or ids.device != matrices.device:
        raise ValueError("Lookup tensors must use one device")
    with torch.autocast(packed.device.type, enabled=False):
        rows = packed.float().reshape(-1, _WIDTH)
        if not ids.numel():
            return rows.view_as(packed)
        delta = rows @ matrices[0] if len(matrices) == 1 else _residual(ids, rows, matrices)
        return (rows + delta).view_as(packed)
