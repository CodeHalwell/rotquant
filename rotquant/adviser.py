"""Selection-only experiment policy. No access to teacher or confirmation results."""

from __future__ import annotations

import math


def advise(observation):
    """Propose the next bounded experiment from a public development observation."""
    metrics = observation.get("development") or {}
    widths = [b for b in observation.get("bits", ()) if type(b) is int]
    delta, kl = metrics.get("increase"), metrics.get("decision_kl")
    limit = observation.get("tolerance", 0.02)
    kl_limit = observation.get("decision_kl_limit", 0.01)
    if (
        any(
            type(x) not in (int, float) or not math.isfinite(x)
            for x in (limit, kl_limit, *(v for v in (delta, kl) if v is not None))
        )
        or limit <= 0
        or kl_limit < 0
        or any(not 1 <= width <= 8 for width in widths)
    ):
        raise ValueError("invalid development measurement")
    if not widths:
        return {"action": "inspect", "reason": "No scalar widths to vary"}
    low, high = min(widths), max(widths)
    if delta is None and kl is None:
        return {"action": "inspect", "reason": "No measured development score"}
    if delta is not None:
        improve_quality = delta >= limit * 0.75
    else:
        improve_quality = kl > kl_limit
    if improve_quality:
        action, reason = "recover", "Protect sensitive projections and reduce prediction drift"
        proposed = sorted({*widths, min(8, high + 1)})
    else:
        action, reason = "shrink", "Try smaller projections within the development quality margin"
        proposed = sorted({max(1, low - 1), *widths})
    if proposed == sorted(widths):
        action, reason = "refine", "Search additional rotations at the precision boundary"
    return {"action": action, "reason": reason, "bits": proposed}


def observe(report):
    """Extract only measurements that were available before the candidate was locked."""
    settings = report["settings"]
    choice = report.get("selection")
    if not choice and report.get("trials"):
        choice = min(report["trials"], key=lambda x: x["increase"])
    return {
        "architecture": report.get("architecture"),
        "bits": list(settings["bits"]),
        "tolerance": settings["max_ppl_increase"],
        "bytes": report.get("export", {}).get("artifact_bytes"),
        "development": {
            "increase": choice.get("increase") if choice else None,
            "tokens": choice.get("selection", {}).get("tokens") if choice else None,
        },
    }
