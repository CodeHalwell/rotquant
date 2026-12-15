"""Reduced-rank ridge correction conditioned on the eight Qwen4 expert routes."""

from __future__ import annotations

import math

import torch

_EXPERTS = 256
_WIDTH = 2048
_TOP_K = 8


def _validate(ids, scores, errors, rank, ridge):
    if type(rank) is not int or not 1 <= rank <= _EXPERTS:
        raise ValueError("Expected rank in [1, 256]")
    if type(ridge) not in (float, int) or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected a finite positive ridge")
    tensors = (ids, scores, errors)
    if any(not isinstance(t, torch.Tensor) or t.layout != torch.strided for t in tensors):
        raise ValueError("Expected strided route and error tensors")
    if any(t.device != ids.device for t in tensors):
        raise ValueError("Expected all inputs on one device")
    if ids.dtype != torch.long or ids.ndim != 2 or ids.shape[1] != _TOP_K or not len(ids):
        raise ValueError("Expected nonempty int64 expert IDs [tokens, 8]")
    if scores.dtype != torch.float32 or scores.shape != ids.shape:
        raise ValueError("Expected FP32 scores [tokens, 8]")
    if errors.dtype != torch.float32 or errors.shape != (len(ids), _WIDTH):
        raise ValueError("Expected FP32 errors [tokens, 2048]")


def _check_values(ids, scores, errors):
    ordered = ids.sort(dim=1).values
    if (ordered[:, 0] < 0).any() or (ordered[:, -1] >= _EXPERTS).any():
        raise ValueError("Expert ID outside [0, 255]")
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError("Duplicate expert ID within a route")
    if not errors.isfinite().all() or not scores.isfinite().all():
        raise ValueError("Expected finite scores and errors")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Expected route probabilities in [0, 1]")


def _solve(normal, rhs, rank, ridge):
    # An unused expert has a zero design column and a zero ridge optimum.
    # Keep the exported dimensions even if fewer than rank experts were routed.
    active = normal.diagonal() > 0
    coeff = normal.new_zeros((_EXPERTS, rank))
    basis = rhs.new_zeros((rank, _WIDTH))
    count = min(rank, int(active.sum()))
    if not count:
        return coeff, basis
    normal = normal[active][:, active]
    rhs = rhs[active]

    # Complete the square in Z = Lᵀ C B. The only rank-dependent term
    # is ||Z - U||², so project U onto its leading left singular vectors.
    normal.diagonal().add_(ridge)
    lower = torch.linalg.cholesky(normal)
    u = torch.linalg.solve_triangular(lower, rhs, upper=False)
    # A direct SVD avoids squaring the condition number of sparse traces.
    vectors, singular, _ = torch.linalg.svd(u, full_matrices=False)
    top = vectors[:, :count]
    # Rank-deficient calibration traces have arbitrary null-space directions.
    # Preserve the original squared-singular-value cutoff and exact zero slots.
    cutoff = singular[0].square() * _EXPERTS * torch.finfo(singular.dtype).eps
    top[:, singular[:count].square() <= cutoff] = 0
    coeff[active, :count] = torch.linalg.solve_triangular(lower.T, top, upper=True)
    basis[:count] = top.T @ u
    return coeff, basis


def _balance(coeff, basis):
    # Equalise the two peak magnitudes per component without changing C @ B.
    # Fix each singular vector's arbitrary sign before exporting the factors.
    peak = coeff.abs().amax(0)
    pivot = basis.gather(1, basis.abs().argmax(1, keepdim=True)).flatten()
    scale = torch.where(peak > 0, (pivot.abs() / peak).sqrt() * pivot.sign(), 1.0)
    left = (coeff * scale).half().contiguous()
    right = (basis / scale[:, None]).half().contiguous()
    if not left.isfinite().all() or not right.isfinite().all():
        raise ValueError("Residual factors exceed the FP16 range")
    return left, right


@torch.no_grad()
def fit(
    ids: torch.Tensor,
    scores: torch.Tensor,
    errors: torch.Tensor,
    *,
    rank: int = 9,
    ridge: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit source-minus-student errors on teacher routes, returning two FP16 tensors.

    For the sparse score matrix P, minimise ||P C B - errors||² + ridge ||C B||²
    before half rounding. C is [256, rank] and B is [rank, 2048].
    """
    _validate(ids, scores, errors, rank, ridge)
    _check_values(ids, scores, errors)
    p = torch.zeros((len(ids), _EXPERTS), dtype=torch.float64, device=ids.device)
    p.scatter_(1, ids, scores.double())
    # Reduce the token dimension on the input device. Factor only small FP64
    # systems on CPU, avoiding any dependency on CUDA decomposition support.
    normal, rhs = (p.T @ p).cpu(), (p.T @ errors.double()).cpu()
    coeff, basis = _balance(*_solve(normal, rhs, rank, ridge))
    return coeff.to(ids.device), basis.to(ids.device)


def apply(
    ids: torch.Tensor, scores: torch.Tensor, coefficients: torch.Tensor, basis: torch.Tensor
) -> torch.Tensor:
    """Apply pre-expanded FP32 factors to the runtime's current top-eight routes."""
    with torch.autocast(scores.device.type, enabled=False):
        mixture = (coefficients[ids] * scores.unsqueeze(-1)).sum(1)
        return mixture @ basis
