"""Choose one compression experiment from comparable development measurements."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping, Sequence

from . import bayes

_IDENTITY = ("source_sha256", "dev_sha256", "scored_tokens")
_REQUIRED = {"split", *_IDENTITY, "artifact_bytes", "nll"}
_METRICS = {"teacher_kl", "top1_agreement", "top8_overlap"}


def _positive(value):
    return type(value) is int and value > 0


def _measurement(row):
    if (
        not isinstance(row, Mapping)
        or not _REQUIRED <= row.keys() <= _REQUIRED | _METRICS
        or not isinstance(row["split"], str)
        or row["split"] != "development"
    ):
        raise ValueError("expected only development measurements and their identities")
    for key in ("source_sha256", "dev_sha256"):
        if not isinstance(row[key], str) or not re.fullmatch(r"[0-9a-f]{64}", row[key]):
            raise ValueError(f"invalid {key}")
    if not _positive(row["artifact_bytes"]) or not _positive(row["scored_tokens"]):
        raise ValueError("expected measured artifact bytes and scored token count")
    for key in {"nll"} | (_METRICS & row.keys()):
        value = row[key]
        limit = 1 if key in {"top1_agreement", "top8_overlap"} else sys.float_info.max
        if type(value) not in (int, float) or not 0 <= value <= limit:
            raise ValueError(f"invalid development {key}")
    return dict(row)


def propose_search(
    points: Mapping[str, Sequence[float]],
    projected_bytes: Mapping[str, int],
    observations: Mapping[str, Mapping],
    *,
    max_bytes: int,
    seed: int = 0,
    initial: int = 5,
    method: str = "bayes",
) -> dict:
    """Minimise development mean next-token NLL under a complete model byte cap.

    Provide one numeric vector and one byte estimate per candidate ID. Each
    observed ID needs split="development", source_sha256, dev_sha256 (exact
    scored windows and evaluation protocol), scored_tokens, artifact_bytes and
    nll. Optional teacher_kl, top1_agreement and top8_overlap are diagnostic.

    Use the same candidate IDs and coordinates on each call. Estimates screen
    unevaluated points only. Measured overshoots stay in the history but cannot
    lead, train the surrogate or be retried. The frontier lists distinct
    feasible (bytes, NLL) pairs in ascending size. A null next_id means no
    unmeasured candidate fits the projected cap. No model or data is loaded.
    """
    if not isinstance(method, str) or method not in ("bayes", "random"):
        raise ValueError("expected bayes or random search")
    if type(seed) is not int or seed < 0 or not _positive(initial):
        raise ValueError("expected nonnegative seed and positive initial count")
    if (
        not isinstance(points, Mapping)
        or not isinstance(projected_bytes, Mapping)
        or points.keys() != projected_bytes.keys()
        or not _positive(max_bytes)
        or not all(map(_positive, projected_bytes.values()))
    ):
        raise ValueError("expected a positive budget and projected bytes for every candidate")
    if not isinstance(observations, Mapping):
        raise TypeError("expected development observations by candidate ID")
    measured = {key: _measurement(row) for key, row in observations.items()}
    if len({tuple(row[k] for k in _IDENTITY) for row in measured.values()}) > 1:
        raise ValueError("source, scored development windows or token count changed")
    bayes.validate(points, {k: row["nll"] for k, row in measured.items()})
    losses = {k: row["nll"] for k, row in measured.items() if row["artifact_bytes"] <= max_bytes}
    pending = {k for k, size in projected_bytes.items() if k not in measured and size <= max_bytes}
    proposal = None
    if pending:
        pool = {k: points[k] for k in sorted(pending | losses.keys())}
        if method == "bayes":
            proposal = bayes.suggest(pool, losses, seed=seed, initial=initial)
        else:
            proposal = bayes.random_suggest(pool, losses, seed=seed)

    frontier = []
    for k in sorted(losses, key=lambda i: (measured[i]["artifact_bytes"], losses[i], i)):
        if not frontier or losses[k] < losses[frontier[-1]]:
            frontier.append(k)
    return {
        "format": "rotquant-development-search-v1",
        "status": "development_only",
        "method": method,
        "seed": seed,
        "initial": initial,
        "max_bytes": max_bytes,
        "next_id": proposal,
        "next_projected_bytes": projected_bytes[proposal] if proposal is not None else None,
        "leader": frontier[-1] if frontier else None,
        "frontier": frontier,
        "measured": measured,
        "quality_passed": None,
        "promoted": False,
    }
