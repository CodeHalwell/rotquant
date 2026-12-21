"""Paired development screens with equal-budget Bayesian and random batches.

Supply a feasible recipe pool and per-document mean NLLs. Pin the source,
window order, scoring protocol and group boundaries before measuring anything.
Only the caller can verify those identities. Never include verification scores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from . import bayes

_ARMS = ("bayes", "random")


def _positive(n):
    return type(n) is int and n > 0


def _score(row, reference, group_size):
    paired = row - reference
    grouped = paired.reshape(-1, group_size).mean(axis=1)
    delta = float(paired.mean())
    doc_se = float(paired.std(ddof=1) / np.sqrt(len(paired)))
    group_se = float(grouped.std(ddof=1) / np.sqrt(len(grouped)))
    robust = delta
    if delta < 0:
        # A single winning group can cancel its own penalty to within one ulp.
        robust = min(0.0, delta + max(doc_se, group_se)) if (grouped < 0).sum() >= 2 else 0.0
    return {
        "nll": float(row.mean()),
        "delta": delta,
        "group_deltas": grouped.tolist(),
        "document_se": doc_se,
        "group_se": group_se,
        "robust_delta": robust,
    }


def _batches(groups, scores, baseline):
    if groups is None:
        return {}
    if not isinstance(groups, Mapping) or set(groups) != set(_ARMS):
        raise ValueError("Expected both Bayesian and random batches")
    for keys in groups.values():
        if (
            not isinstance(keys, (list, tuple))
            or not keys
            or any(not isinstance(k, str) or k not in scores or k == baseline for k in keys)
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("Expected distinct scored proposals per arm, excluding the baseline")
    if len(groups["bayes"]) != len(groups["random"]):
        raise ValueError("Expected equal query budgets")
    return {arm: list(groups[arm]) for arm in _ARMS}


def review(
    losses: Mapping[str, Sequence[float]],
    *,
    baseline: str,
    split: str,
    group_size: int,
    window_tokens: int,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> dict:
    """Compare aligned development losses in at least two equal, consecutive groups.

    Each row contains a mean NLL per document over exactly `window_tokens`
    scored tokens. Negative deltas improve on the baseline. Shrink gains by
    the larger of the paired document and group standard errors, stopping at
    zero. A gain needs two improving groups to count. This ranking heuristic
    makes no statistical acceptance claim.

    For a head-to-head comparison, supply the returned proposal groups and
    only their measurements plus the shared history. Review pooled follow-ups
    separately without groups.
    """
    if not isinstance(split, str) or split != "development":
        raise ValueError("Expected a development screen")
    if (
        not isinstance(losses, Mapping)
        or not isinstance(baseline, str)
        or baseline not in losses
        or any(not isinstance(k, str) or not k.strip() for k in losses)
        or not _positive(group_size)
        or not _positive(window_tokens)
    ):
        raise ValueError("Expected scored baseline, recipe IDs and positive group and window sizes")
    ids = sorted(losses)
    rows = bayes._numeric([losses[k] for k in ids], 2)
    documents = rows.shape[1]
    if documents < 2 * group_size or documents % group_size or (rows < 0).any():
        raise ValueError("Expected nonnegative NLLs for at least two complete development groups")
    reference = rows[ids.index(baseline)]
    try:
        with np.errstate(over="raise", invalid="raise"):
            scores = {
                k: _score(row, reference, group_size) for k, row in zip(ids, rows, strict=True)
            }
    except FloatingPointError as exc:
        raise ValueError("Development loss statistics overflowed") from exc
    batches = _batches(groups, scores, baseline)
    shared = set(ids).difference(*batches.values())

    def leader(keys):
        return min(keys, key=lambda k: (scores[k]["robust_delta"], k != baseline, k))

    return {
        "split": split,
        "baseline": baseline,
        "documents": documents,
        "group_size": group_size,
        "window_tokens": window_tokens,
        "scored_tokens": window_tokens * documents,
        "scores": scores,
        "groups": batches,
        "shared": sorted(shared),
        "leaders": {arm: leader(shared.union(keys)) for arm, keys in batches.items()},
        "selected": leader(ids),
        "quality_passed": None,
        "promoted": False,
    }


def propose_batch(
    points: Mapping[str, Sequence[float]],
    losses: Mapping[str, Sequence[float]],
    *,
    baseline: str,
    split: str,
    group_size: int,
    window_tokens: int,
    count: int = 4,
    seed: int = 17,
    initial: int = 5,
) -> dict[str, list[str]]:
    """Propose exactly `count` queries per arm from the same measured history.

    Score the union once. Both arms use seeded random proposals until the
    batch starts with at least `initial` real observations. Within a guided
    batch, temporarily assign pending proposals the best observed loss to
    avoid duplicate queries. Only measured losses enter the next batch.
    """
    data = review(
        losses, baseline=baseline, split=split, group_size=group_size, window_tokens=window_tokens
    )
    observed = {k: row["robust_delta"] for k, row in data["scores"].items()}
    bayes.validate(points, observed)
    if (
        not _positive(count)
        or count > len(points) - len(observed)
        or not _positive(initial)
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Expected a feasible batch size, positive initial count and valid seed")
    batches = {}
    for arm in _ARMS:
        pending = observed.copy()
        batch = []
        for _ in range(count):
            if arm == "bayes" and len(observed) >= initial:
                key = bayes.suggest(points, pending, seed=seed, initial=initial)
            else:
                key = bayes.random_suggest(points, pending, seed=seed)
            batch.append(key)
            pending[key] = min(observed.values())
        batches[arm] = batch
    return batches
