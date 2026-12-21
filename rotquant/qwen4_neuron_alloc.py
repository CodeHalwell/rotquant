"""Budgeted, joint gate/up/down residual choices for Qwen4 SwiGLU neurons."""

import numpy as np
import torch
from torch.nn import functional as F

NEURONS, WIDTH = 512, 2048
_SHAPES = ((NEURONS, WIDTH), (NEURONS, WIDTH), (WIDTH, NEURONS))
_BITS = np.arange(4)


def _check(t, shape, device):
    if (
        not isinstance(t, torch.Tensor)
        or t.layout != torch.strided
        or t.dtype != torch.float32
        or t.device != device
        or t.shape != shape
        or not torch.isfinite(t).all()
    ):
        raise ValueError(f"Expected finite FP32 tensor of shape {shape} on {device}")


@torch.no_grad()
def losses(x, coeff, true, quant, corrected):
    """Return [512, 8] weighted SSE, excluding cross terms between neurons.

    Each tuple contains complete matrices, including any applied correction.
    The mask bits are gate=1, up=2 and down=4. Pass the final weights in
    coeff, e.g. squared dispatch scores. Their sum is preserved.
    """
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not len(x):
        raise ValueError("Expected a nonempty matrix of expert inputs")
    _check(x, (len(x), WIDTH), x.device)
    _check(coeff, (len(x),), x.device)
    if (coeff < 0).any() or not (coeff > 0).any():
        raise ValueError("Expected nonnegative coefficients with positive mass")
    for group in (true, quant, corrected):
        if not isinstance(group, (tuple, list)) or len(group) != 3:
            raise ValueError("Expected gate, up and down matrices")
        for weight, shape in zip(group, _SHAPES, strict=True):
            _check(weight, shape, x.device)

    # Keep the model's FP32 forward arithmetic, then reduce in double to
    # avoid cancellation when an upgrade nearly matches the teacher.
    ht = (F.silu(F.linear(x, true[0])) * F.linear(x, true[1])).double()
    dt = true[2].double()
    weighted = coeff.double()[:, None]
    constant = (weighted * ht.square()).sum(0) * dt.square().sum(0)
    gate = [F.silu(F.linear(x, w[0])) for w in (quant, corrected)]
    up = [F.linear(x, w[1]) for w in (quant, corrected)]
    result = torch.empty(NEURONS, 8, device=x.device, dtype=torch.float32)
    for bit, w in enumerate((quant, corrected)):
        d = w[2].double()
        norm = d.square().sum(0)
        cross = (d * dt).sum(0)
        for a in range(4):
            h = (gate[a & 1] * up[a >> 1]).double()
            square = (weighted * h.square()).sum(0) * norm
            mixed = (weighted * (h * ht)).sum(0) * cross
            result[:, a + 4 * bit] = (square - 2 * mixed + constant).clamp_min(0)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite neuron loss")
    return result


def _options(costs):
    """Keep the best mask per popcount, dropping all dominated upgrades."""
    values = costs.detach().to(device="cpu", dtype=torch.float64).resolve_neg().numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite nonnegative losses")
    masks = np.empty((*values.shape[:2], 4), dtype=np.int64)
    for k, options in enumerate(([0], [1, 2, 4], [3, 5, 6], [7])):
        masks[..., k] = np.asarray(options)[values[..., options].argmin(-1)]
    gain = values[..., :1] - np.take_along_axis(values, masks, axis=-1)
    dominated = gain[..., 1:] <= np.maximum.accumulate(gain, axis=-1)[..., :-1]
    gain[..., 1:][dominated] = -np.inf
    return gain, masks


def _frontier(gain, limit):
    """Exact gains by budget for a small batch of multiple-choice problems."""
    dp = np.full((len(gain), limit + 1), -np.inf)
    dp[:, 0] = 0
    back = np.zeros((gain.shape[1], *dp.shape), dtype=np.uint8)
    for j in range(gain.shape[1]):
        before = dp.copy()
        for k in (1, 2, 3):
            value = before[:, :-k] + gain[:, j, k, None]
            better = value > dp[:, k:]
            back[j, :, k:][better] = k
            np.maximum(dp[:, k:], value, out=dp[:, k:])
    return dp, back


def _paths(back, targets):
    left = targets.copy()
    paths = np.empty((*targets.shape, len(back)), dtype=np.uint8)
    experts = np.arange(len(targets))[:, None]
    for j in reversed(range(len(back))):
        step = back[j, experts, left]
        paths[:, :, j] = step
        left -= step
    return paths


def _floor_paths(gain, floor):
    """Best choices at floor, floor+1 and floor+2 units per specialist.

    When the unconstrained solution falls below the floor at a given price,
    replacing any more expensive choice by its unconstrained optimum saves
    at most three units. Thus a constrained optimum exists in this range.
    """
    limit = min(3 * NEURONS, int(floor.max()) + 2)
    targets = np.minimum(floor[:, None] + np.arange(3), limit)
    scores = np.empty_like(targets, dtype=np.float64)
    paths = np.empty((*targets.shape, NEURONS), dtype=np.uint8)
    # Bound traceback memory even for a floor near the full expert cost.
    for start in range(0, len(gain), 8):
        batch = slice(start, start + 8)
        dp, back = _frontier(gain[batch], limit)
        scores[batch] = np.take_along_axis(dp, targets[batch], axis=1)
        paths[batch] = _paths(back, targets[batch])
    return targets, scores, paths


def _fill(gain, choice, left):
    """Resolve price ties and integer slack with the best affordable steps."""
    g = gain.reshape(-1, 4)
    picks = choice.reshape(-1)
    while left:
        extra = _BITS - picks[:, None]
        delta = g - g[np.arange(len(picks)), picks, None]
        rate = np.full_like(g, -np.inf)
        np.divide(delta, extra, out=rate, where=(extra > 0) & (extra <= left))
        best = rate.argmax(1)
        rows = np.flatnonzero(best)
        if not len(rows):
            break
        order = rows[np.argsort(-rate[rows, best[rows]], kind="stable")]
        spent = np.cumsum(best[order] - picks[order])
        count = np.searchsorted(spent, left, side="right")
        rows = order[:count]
        picks[rows] = best[rows]
        left -= spent[count - 1]


def _repair(gain, choice, price, capacity, experts, floor):
    """Exchange borderline singles for better pairs or triples at the cutoff."""
    ranked = np.sort(gain - price * _BITS, axis=2)
    margin = (ranked[..., -1] - ranked[..., -2]).ravel()
    rows = np.argsort(margin, kind="stable")[:48]
    rows = rows[np.isfinite(margin[rows])]
    before = choice.flat[rows]
    limit = min(3 * len(rows), capacity - choice.sum() + before.sum())
    dp, back = _frontier(gain.reshape(-1, 4)[rows][None], limit)
    choice.flat[rows] = _paths(back, dp.argmax(1, keepdims=True))[0, 0]
    if (choice[experts].sum(1) < floor).any():
        choice.flat[rows] = before


def allocate(costs, capacity: int, protect: set[int], reserve: int = 64, *, repair=True):
    """Choose [experts, 512] int64 masks under a total popcount budget.

    A protected expert gets at least reserve useful upgrades, or all of its
    beneficial upgrades if fewer exist. Infeasible joint floors raise. The
    price relaxation is approximate for indivisible multi-bit corrections.
    """
    if (
        not isinstance(costs, torch.Tensor)
        or costs.layout != torch.strided
        or costs.dtype not in (torch.float32, torch.float64)
        or costs.ndim != 3
        or not len(costs)
        or costs.shape[1:] != (NEURONS, 8)
        or type(capacity) is not int
        or capacity < 0
        or type(reserve) is not int
        or reserve < 0
        or not isinstance(protect, set)
        or any(type(i) is not int or not 0 <= i < len(costs) for i in protect)
    ):
        raise ValueError("Invalid loss grid, capacity or specialist reservation")
    gain, masks = _options(costs)
    choice = gain.argmax(-1)
    spent = choice.sum(1)
    if spent.sum() > capacity:
        experts = np.array(sorted(protect), dtype=np.int64)
        floor = np.minimum(spent[experts], min(reserve, 3 * NEURONS))
        if floor.sum() > capacity:
            raise ValueError("Infeasible specialist reservation")
        # Normalise once to keep extreme finite costs safe during pricing.
        gain /= gain.max()
        if floor.any():
            targets, scores, paths = _floor_paths(gain[experts], floor)
            if np.where(np.isfinite(scores), targets, 3 * NEURONS + 1).min(1).sum() > capacity:
                raise ValueError("Infeasible specialist reservation")

        def priced(price):
            pick = (gain - price * _BITS).argmax(-1)
            need = np.flatnonzero(pick[experts].sum(1) < floor)
            if len(need):
                index = (scores[need] - price * targets[need]).argmax(1)
                pick[experts[need]] = paths[need, index]
            return pick

        # A price above the total gain of an expert enforces the cheapest
        # feasible specialist floors, even for joint-only choices.
        lo, hi = 0.0, float(NEURONS + 1 if floor.any() else 2)
        choice = priced(hi)
        for _ in range(48):
            mid = (lo + hi) / 2
            trial = priced(mid)
            used = trial.sum()
            if used <= capacity:
                choice, hi = trial, mid
                if used == capacity:
                    break
            else:
                lo = mid
        if choice.sum() < capacity:
            _fill(gain, choice, capacity - choice.sum())
            if repair:
                _repair(gain, choice, hi, capacity, experts, floor)
    result = np.take_along_axis(masks, choice[..., None], axis=2)[..., 0]
    return torch.from_numpy(result).to(device=costs.device)
