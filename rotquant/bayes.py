"""Deterministic Bayesian search over a finite pool of feasible recipes.

Supply one numeric feature vector per recipe and one scalar loss per completed
trial, with lower values preferred. Use log coordinates for multiplicative
knobs and one-hot vectors for unordered choices. Keep the feature map and
seed fixed across a study. The caller owns constraints and measurement.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import ndtr

_MAX_FIT = 256
_BATCH = 1024
_JITTER = 1e-6


def _numeric(values: list, ndim: int) -> np.ndarray:
    # Check the original types before NumPy can promote a mixture of booleans
    # and numbers or silently parse strings as floating-point coordinates.
    # Bulk array conversion can drop masks and turn timestamps into integers.
    if ndim == 2:
        values = [list(v) if isinstance(v, np.ndarray) and v.ndim == 1 else v for v in values]
    raw = np.asarray(values, dtype=object)
    if raw.ndim != ndim or any(
        type(x) not in (int, float) and not (isinstance(x, np.generic) and x.dtype.kind in "iuf")
        for x in raw.flat
    ):
        raise ValueError("Expected real numeric coordinates and scalar losses")
    try:
        data = raw.astype(np.float64)
    except OverflowError as exc:
        raise ValueError("Coordinates and losses must fit in float64") from exc
    if not np.isfinite(data).all():
        raise ValueError("Coordinates and losses must be finite")
    return data


def _pool(points: Mapping[str, Sequence[float]], observed: Mapping[str, float]):
    if (
        not isinstance(points, Mapping)
        or not points
        or any(not isinstance(k, str) or not k.strip() for k in points)
    ):
        raise ValueError("Provide a nonempty pool with nonblank string IDs")
    if not isinstance(observed, Mapping) or any(k not in points for k in observed):
        raise ValueError("Observed IDs must belong to the candidate pool")
    ids = sorted(points)
    x = _numeric([points[k] for k in ids], 2)
    if not x.shape[1] or len(set(map(tuple, x))) != len(ids):
        raise ValueError("Each candidate needs a unique, nonempty vector")
    seen = [i for i, key in enumerate(ids) if key in observed]
    losses = _numeric([observed[ids[i]] for i in seen], 1)
    return ids, x, np.asarray(seen, dtype=int), losses


def validate(points: Mapping[str, Sequence[float]], observed: Mapping[str, float]) -> None:
    """Check the complete study, including completed or subsequently excluded recipes."""
    _pool(points, observed)


def _unit(values: np.ndarray) -> np.ndarray:
    # Scale before subtracting extremes, since max - min can overflow.
    magnitude = np.abs(values).max(axis=0)
    scaled = values / np.where(magnitude > 0, magnitude, 1.0)
    shifted = scaled - scaled.min(axis=0)
    span = shifted.max(axis=0)
    return shifted / np.where(span > 0, span, 1.0)


def _matern(distances: np.ndarray, length: float) -> np.ndarray:
    r = distances * (np.sqrt(5.0) / length)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def _fit(x: np.ndarray, y: np.ndarray):
    """Choose an isotropic Matérn-5/2 length by marginal likelihood."""
    distances = cdist(x, x)
    # Express lengths as fractions of the unit box diagonal, so the prior
    # range tracks the number of active dimensions. A small grid avoids an
    # unstable continuous hyperparameter fit on the first few observations.
    best = None
    for fraction in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
        length = fraction * np.sqrt(x.shape[1])
        covariance = _matern(distances, length)
        covariance.flat[:: len(y) + 1] += _JITTER
        factor = np.linalg.cholesky(covariance)
        alpha = cho_solve((factor, True), y, check_finite=False)
        score = 0.5 * y.dot(alpha) + np.log(factor.diagonal()).sum()
        if best is None or score < best[0]:
            best = score, length, factor, alpha
    return best[1:]


def _integer(value):
    # NumPy registers timedelta64 as an Integral, including missing durations.
    return isinstance(value, Integral) and not isinstance(value, (bool, np.timedelta64))


def _next(points, observed, seed, initial):
    if not _integer(seed) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    ids, x, seen, y = _pool(points, observed)
    if len(seen) == len(ids):
        raise ValueError("Candidate pool is exhausted")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(ids))
    available = np.ones(len(ids), dtype=bool)
    available[seen] = False
    remaining = order[available[order]]
    if initial is None or len(y) < initial or len(remaining) == 1:
        return ids[remaining[0]]

    # Bound the cubic fit for long studies. The best observed recipe always
    # participates. All previously tried recipes remain ineligible.
    if len(y) > _MAX_FIT:
        incumbent = int(y.argmin())
        sample = rng.permutation(len(y))
        keep = np.r_[incumbent, sample[sample != incumbent][: _MAX_FIT - 1]]
        seen, y = seen[keep], y[keep]
    if y.max() == y.min():
        return ids[remaining[0]]
    x = _unit(x[:, x.max(axis=0) != x.min(axis=0)])
    y = _unit(y)
    y = (y - y.mean()) / y.std()
    train = x[seen]
    length, factor, alpha = _fit(train, y)
    winner = remaining[0]
    best = -np.inf
    for start in range(0, len(remaining), _BATCH):
        batch = remaining[start : start + _BATCH]
        kernel = _matern(cdist(train, x[batch]), length)
        projected = solve_triangular(factor, kernel, lower=True, check_finite=False)
        variance = 1.0 - np.einsum("ij,ij->j", projected, projected)
        std = np.sqrt(variance.clip(min=0.0))
        improvement = y.min() - alpha @ kernel
        z = improvement / np.maximum(std, np.finfo(float).eps)
        ei = improvement * ndtr(z) + std * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        index = int(ei.argmax())
        if ei[index] > best:
            winner, best = batch[index], ei[index]
    return ids[winner]


def suggest(
    points: Mapping[str, Sequence[float]],
    observed: Mapping[str, float],
    *,
    seed: int = 0,
    initial: int = 5,
) -> str:
    """Choose one unmeasured recipe by expected improvement in scalar loss.

    Until `initial` measurements or while all losses are equal, use the same
    order as `random_suggest`. The GP uses up to 256 observations including the
    incumbent. Scoring is batched, with ties broken by the seeded order.
    """
    if not _integer(initial) or initial < 1:
        raise ValueError("Expected a positive integer initial count")
    return _next(points, observed, seed, initial)


def random_suggest(
    points: Mapping[str, Sequence[float]], observed: Mapping[str, float], *, seed: int = 0
) -> str:
    """Choose the next unmeasured recipe from a seeded permutation without replacement."""
    return _next(points, observed, seed, None)
