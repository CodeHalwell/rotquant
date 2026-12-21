"""Fit a four-row Qwen4 logit adjustment from student predictions alone.

Counts and target IDs must come from training data. The model's global logit
multiplier precedes both fitting and inference. Each position depends only on
its own unadjusted distribution. No fitted coefficients are built in.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import minimize

# Keep each vocabulary-sized temporary under 32 MiB (FP64 CDF).
_TILE = 1 << 22
WIDTH = 4


def features(counts: np.ndarray, tokens: list[str], first_special: int) -> torch.Tensor:
    """Return a [vocabulary, 15] FP32 matrix, with reserved IDs entirely zero."""
    if (
        not isinstance(counts, np.ndarray)
        or np.ma.isMaskedArray(counts)
        or counts.ndim != 1
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or not isinstance(tokens, (list, tuple))
        or len(tokens) != len(counts)
        or not all(isinstance(t, str) for t in tokens)
        or type(first_special) is not int
        or not 0 < first_special <= len(counts)
    ):
        raise ValueError(
            "Expected nonnegative integer training counts, token strings and a vocabulary boundary"
        )
    words = [s.lstrip("Ġ") for s in tokens]
    space = np.asarray([s.startswith("Ġ") for s in tokens])
    upper = np.asarray([s[:1].isupper() for s in words])
    ascii_word = np.asarray([s.isascii() for s in words])
    unseen = counts == 0
    # Keep the two continuous columns on a similar scale to the indicators.
    columns = (
        np.ones(len(tokens)),
        (np.log(0.3 + counts) - 3.0) / 4.0,
        unseen,
        counts <= 2,
        space,
        upper,
        ascii_word,
        [s.isalpha() for s in words],
        [s[:1].isdigit() for s in words],
        ["Ċ" in s for s in tokens],
        ['"' in s or "'" in s for s in tokens],
        [min(15, len(s)) / 8 for s in words],
        space & upper,
        unseen & upper,
        unseen & ~ascii_word,
    )
    result = np.stack(columns, axis=1).astype(np.float32)
    result[first_special:] = 0
    return torch.from_numpy(result)


def _check(x: torch.Tensor, dtype: torch.dtype, ndim: int, label: str) -> None:
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_cpu
        or x.layout != torch.strided
        or x.dtype != dtype
        or x.ndim != ndim
        or not x.numel()
        or not all(torch.isfinite(v) for v in torch.aminmax(x.detach()))
    ):
        raise ValueError(f"Expected a nonempty finite CPU {dtype} {label} with {ndim} dimensions")


@torch.no_grad()
def apply(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Adjust scaled FP32 logits [T,V] using only the stored FP16 matrix [4,V]."""
    _check(z, torch.float32, 2, "logits")
    _check(w, torch.float16, 2, "weights")
    if w.shape != (WIDTH, z.shape[1]):
        raise ValueError("Expected one column of four weights per vocabulary entry")
    bias, log_gain, prob_gain, concentration_gain = w.float().unbind()
    result = torch.empty_like(z, memory_format=torch.contiguous_format)
    tile = max(1, _TILE // z.shape[1])
    for logits, out in zip(z.split(tile), result.split(tile), strict=True):
        p = logits.softmax(-1)
        out.copy_(logits).add_(bias)
        out.add_(p.log().clamp_min_(-10.0).mul_(log_gain))
        out.add_(p * prob_gain)
        out.add_(p.square_().sum(1, keepdim=True) * concentration_gain)
    return result


@torch.no_grad()
def prepare(
    z: torch.Tensor, targets: torch.Tensor, features: torch.Tensor, seed: int = 17, draws: int = 64
) -> torch.Tensor:
    """Return [T,draws,4*F] sampled-minus-target rows, flattened in adjustment order.

    A sample is selected independently within each stratum of the unadjusted
    student CDF. A true token can also be sampled, giving a zero difference.
    Concatenate calls along the position axis to fit a whole training split.
    """
    _check(z, torch.float32, 2, "logits")
    _check(targets, torch.long, 1, "target IDs")
    _check(features, torch.float32, 2, "features")
    n, v = z.shape
    if (
        features.shape[0] != v
        or targets.shape != (n,)
        or targets.min() < 0
        or targets.max() >= v
        or type(seed) is not int
        or seed < 0
        or type(draws) is not int
        or draws < 2
    ):
        raise ValueError(
            "Expected matching vocabulary, valid targets, nonnegative seed and at least two draws"
        )
    rng = np.random.default_rng(seed)
    strata = np.arange(draws, dtype=np.float64)
    result = torch.empty((n, draws, WIDTH * features.shape[1]), dtype=torch.float32)
    tile = max(1, _TILE // max(v, (draws + 1) * result.shape[-1]))
    for start in range(0, n, tile):
        s = slice(start, start + tile)
        p = z[s].softmax(-1)
        q = torch.from_numpy((strata + rng.random((len(p), draws))) / draws)
        cdf = p.cumsum(1, dtype=torch.float64)
        # FP32 softmax rows can sum to slightly more or less than one.
        q.mul_(cdf[:, -1:])
        sampled = torch.searchsorted(cdf, q, right=True).clamp_max_(v - 1)
        del cdf
        ids = torch.cat((targets[s, None], sampled), dim=1)
        prob = p.gather(1, ids)
        concentration = p.square_().sum(1, keepdim=True)
        context = torch.stack(
            (
                torch.ones_like(prob),
                prob.log().clamp_min_(-10.0),
                prob,
                concentration.expand_as(prob),
            ),
            dim=-1,
        )
        values = (context.unsqueeze(-1) * features[ids].unsqueeze(-2)).flatten(2)
        torch.sub(values[:, 1:], values[:, :1], out=result[s])
        del p, values
    return result


def _objective(theta: np.ndarray, design: np.ndarray, ridge: float) -> tuple[float, np.ndarray]:
    """Sampled NLL change and its analytic gradient, including the L2 penalty."""
    n, draws, width = design.shape
    flat = design.reshape(-1, width)
    # FP32 matrix products, FP64 per-position log-mean-exp and scalar reductions.
    score = (flat @ theta.astype(np.float32)).reshape(n, draws).astype(np.float64)
    peak = score.max(1, keepdims=True)
    np.exp(score - peak, out=score)
    value = (np.log(score.mean(1)) + peak[:, 0]).mean()
    score /= score.sum(1, keepdims=True)
    grad = flat.T @ score.ravel().astype(np.float32)
    return float(value + ridge * (theta @ theta)), grad.astype(np.float64) / n + 2 * ridge * theta


def fit(design: torch.Tensor, features: torch.Tensor, ridge: float) -> torch.Tensor:
    """Fit shared coefficients and project them to a contiguous [4,V] FP16 matrix."""
    _check(design, torch.float32, 3, "design")
    _check(features, torch.float32, 2, "features")
    f = features.shape[1]
    if (
        design.shape[1] < 2
        or design.shape[2] != WIDTH * f
        or isinstance(ridge, (bool, np.bool_))
        or not isinstance(ridge, (float, int, np.floating))
        or not math.isfinite(ridge)
        or ridge < 0
    ):
        raise ValueError("Expected aligned design rows and a finite nonnegative ridge")
    data = design.detach().resolve_neg().contiguous().numpy()
    # Improve conditioning of the [-10,0] log-probability block without
    # changing the loss, coefficient bounds or exported parameterisation.
    units = np.ones(WIDTH * f)
    units[f : 2 * f] = 0.1

    def objective(x):
        value, grad = _objective(units * x, data, float(ridge))
        return value, grad * units

    iterations = 120
    result = minimize(
        objective,
        np.zeros(len(units)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-2 / u, 2 / u) for u in units],
        options={"maxiter": iterations, "ftol": 1e-10, "gtol": 1e-6, "maxls": 40},
    )
    if (
        (not result.success and result.nit != iterations)
        or not math.isfinite(result.fun)
        or result.fun > 1e-8
        or not np.isfinite(result.x).all()
    ):
        raise RuntimeError(f"Output calibration failed: {result.message}")
    coeff = torch.from_numpy((units * result.x).reshape(WIDTH, f))
    weights = (coeff @ features.detach().double().T).half().contiguous()
    _check(weights, torch.float16, 2, "projected weights")
    return weights
