"""Bounded, selection-only feedback loop for mixed-precision compression."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

from . import auto, sdk
from .auto_search import fingerprint

TIERS = {f"RQ{b}": b for b in (1, 2, 3, 4, 5, 6, 8)}
_FIELDS = ("bits", "rotation_trials", "refine_sites", "method", "refit", "max_bytes")


def frontier(trials):
    """Return trial numbers with distinct, nondominated measured size and PPL."""
    eligible = [
        t
        for t in trials
        if t["status"] == "development_only"
        and ("repetition" not in t or t["repetition"].get("passed") is True)
        and type(t["bytes"]) is int
        and t["bytes"] > 0
        and type(t["increase"]) in (int, float)
        and math.isfinite(t["increase"])
    ]
    result, best = [], math.inf
    for trial in sorted(eligible, key=lambda t: (t["bytes"], t["increase"])):
        if trial["increase"] < best:
            result.append(trial["number"])
            best = trial["increase"]
    return result


def _knobs(cfg):
    values = asdict(cfg)
    values["bits"] = list(cfg.bits)
    return {k: values[k] for k in _FIELDS}


def _validate_choice(baseline, knobs, proposal, tier):
    """Keep the agent inside the caller's resource, data and quality constraints."""
    if not isinstance(proposal, dict) or proposal.keys() - set(_FIELDS):
        raise ValueError("unexpected agent field")
    values = {**knobs, **proposal}
    if not isinstance(values["bits"], list) or type(values["refit"]) is not bool:
        raise ValueError("invalid agent settings")
    if baseline.max_bytes is not None and (
        type(values["max_bytes"]) is not int or values["max_bytes"] > baseline.max_bytes
    ):
        raise ValueError("agent cannot raise the original byte budget")
    values["bits"] = tuple(values["bits"])
    cfg = replace(baseline, **values)
    if TIERS[tier] not in cfg.bits:
        raise ValueError("agent must retain the requested tier width")
    if cfg.rotation_trials > max(16, baseline.rotation_trials) or cfg.refine_sites > max(
        64, baseline.refine_sites
    ):
        raise ValueError("agent exceeded refinement bounds")
    return cfg


def _next(context):
    """Choose a new neighbour from the best observed point for this tier."""
    trials = context["trials"]
    local = [t for t in trials if t["tier"] == context["tier"]]
    if local[-1].get("repetition", {}).get("status") == "inconclusive":
        return {
            "reason": "Check the coding reference and generation cap before tuning",
            "stop": True,
        }
    tolerance = context["tolerance"]
    viable = [
        t
        for t in local
        if t["status"] == "development_only" and t["bytes"] and t["increase"] is not None
    ]
    passing = [
        t
        for t in viable
        if t["passes_selection"] and t["increase"] < tolerance and t["within_budget"]
    ]
    if passing:
        anchor = min(passing, key=lambda t: (t["bytes"], t["increase"]))
    elif viable:
        anchor = min(viable, key=lambda t: (t["increase"], t["bytes"]))
    else:
        anchor = local[-1]
    base = anchor["settings"]
    failed_coding = anchor.get("repetition", {}).get("passed") is False
    widths = sorted(w for w in base["bits"] if isinstance(w, int))
    prior = {fingerprint(t["settings"]) for t in trials}
    candidates = []
    if widths:
        lo, hi = min(widths), max(widths)
        cheaper = sorted({max(1, lo - 1), *widths})
        safer = sorted({min(8, hi + 1), *widths})
        if "ternary" in base["bits"]:
            cheaper.append("ternary")
            safer.append("ternary")
        if not failed_coding and (passing or not viable or not anchor["within_budget"]):
            candidates.append(("Test a lower width for insensitive layers", {"bits": cheaper}))
        if not passing:
            reason = (
                "Raise precision and retry failed coding prompts"
                if failed_coding
                else "Protect sensitive layers at higher precision"
            )
            candidates.append((reason, {"bits": safer}))
    candidates.extend(
        [
            (
                "Fit more sign rotations on sensitive projections",
                {
                    "rotation_trials": min(16, max(2, base["rotation_trials"] * 2)),
                    "refine_sites": min(64, max(2, base["refine_sites"] * 2)),
                },
            ),
            ("Measure activation-aware scale refitting", {"refit": True}),
            ("Test Hessian compensation on the same windows", {"method": "gptq", "refit": False}),
        ]
    )
    if passing and widths and len(widths) > 1:
        candidates.insert(
            1,
            (
                "Reduce the byte cap while keeping the quality target",
                {"max_bytes": max(1, int(anchor["bytes"] * 0.985))},
            ),
        )
    for why, change in candidates:
        updated = {**base, **change}
        if fingerprint(updated) not in prior:
            return {"reason": why, "settings": updated}
    return {"reason": "No untested neighbours remain", "stop": True}


def _bayes_pool(base, width):
    """Finite recipe neighbourhood anchored to the first trial in this tier."""
    prefix = ["ternary"] if "ternary" in base["bits"] else []
    rotations, sites = base["rotation_trials"], base["refine_sites"]
    stronger = min(16, max(2, rotations * 2)), min(64, max(2, sites * 2))
    levels = {(rotations, sites), (max(rotations, stronger[0]), max(sites, stronger[1]))}
    widths = [[width]]
    if width > 1:
        widths.append([width - 1, width])
    if width < 8:
        widths.append([width, width + 1])
    pool = {}
    for bits, (trials, count), method in product(widths, sorted(levels), ("rtn", "gptq")):
        for refit in (False, True) if count else (base["refit"],):
            settings = {
                **base,
                "bits": prefix + bits,
                "rotation_trials": trials,
                "refine_sites": count,
                "method": method,
                "refit": refit,
            }
            point = [
                int(width - 1 in bits),
                int(width + 1 in bits),
                math.log2(trials),
                math.log1p(count),
                int(method == "gptq"),
                int(refit),
            ]
            pool[fingerprint(settings)] = (settings, point)
    return pool


def bayesian_agent(context):
    """Propose one legal study recipe using development log PPL ratios."""
    from . import bayes

    trials, tier = context["trials"], context["tier"]
    local = [t for t in trials if t["tier"] == tier]
    coding = local[-1].get("repetition", {})
    if coding.get("status") == "inconclusive":
        return {"stop": True, "reason": "Check the coding reference and generation cap first"}
    if not context["remaining_rounds"]:
        return {"stop": True, "reason": "Reached the tier's experiment limit"}

    width = TIERS[tier]
    base = local[0]["settings"]
    pool = _bayes_pool(base, width)
    tried = {fingerprint(t["settings"]) for t in trials}
    observed = {}
    for t in local:
        key = fingerprint(t["settings"])
        increase = t["increase"]
        if (
            key in pool
            and t["status"] == "development_only"
            and t["within_budget"] is True
            and type(t["bytes"]) is int
            and t["bytes"] > 0
            and (base["max_bytes"] is None or t["bytes"] <= base["max_bytes"])
            and ("repetition" not in t or t["repetition"].get("passed") is True)
            and type(increase) in (int, float)
            and math.isfinite(increase)
            and increase > -1
        ):
            observed[key] = math.log1p(increase)

    # Retain useful past observations but never suggest a duplicate, even
    # across tiers. After a coding failure try the higher width where possible.
    retry = coding.get("passed") is False
    points = {
        key: point
        for key, (cfg, point) in pool.items()
        if key in observed
        or (
            key not in tried
            and (not retry or (width - 1 not in cfg["bits"] and min(width + 1, 8) in cfg["bits"]))
        )
    }
    if len(points) == len(observed):
        return {"stop": True, "reason": "No untested eligible Bayesian recipes remain"}
    key = bayes.suggest(points, observed, seed=0, initial=3)
    if len(points) == len(observed) + 1:
        reason = "Try the only remaining eligible recipe"
    elif len(observed) < 3 or len(set(observed.values())) == 1:
        reason = "Sample a seeded recipe to gather development evidence"
    else:
        reason = f"Maximise expected improvement over {len(observed)} development log PPL ratios"
    return {"settings": pool[key][0], "reason": reason}


@dataclass(frozen=True)
class _CommandAgent:
    executable: Path
    timeout: float

    def __call__(self, request, *, remaining=math.inf):
        proc = subprocess.run(
            [str(self.executable)],
            input=json.dumps(request, allow_nan=False),
            text=True,
            capture_output=True,
            timeout=min(self.timeout, remaining),
            check=True,
        )
        return json.loads(proc.stdout, object_pairs_hook=sdk._object)


def command_agent(executable, timeout=90):
    """A trusted local agent program. JSON on stdin and stdout, no shell evaluation."""
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("agent timeout must be finite and positive")
    return _CommandAgent(Path(executable).resolve(strict=True), timeout)


def _measurement(report, settings, tier, number, relative):
    from .auto_repetition import summary

    selected = report.get("selection") or min(
        report.get("trials", ()), key=lambda t: t["increase"], default={}
    )
    size = report.get("export", {}).get("artifact_bytes")
    repetition = selected.get("selection", {}).get("repetition")
    coding = summary(repetition) if repetition is not None else None
    if report.get("repetition", {}).get("status") == "inconclusive":
        coding = {"status": "inconclusive", "passed": False}
    return {
        "number": number,
        "tier": tier,
        "report": str(relative / "report.json"),
        "settings": _knobs(settings),
        "status": report["status"],
        "recipe": selected.get("recipe"),
        "selection_id": report.get("selection_id"),
        "bytes": size,
        "estimated_bytes": selected.get("estimated_bytes"),
        "passes_selection": selected.get("passes_selection", False)
        and (coding is None or coding.get("passed") is True),
        **({"repetition": coding} if coding is not None else {}),
        "within_budget": size is not None
        and (settings.max_bytes is None or size <= settings.max_bytes),
        "increase": selected.get("increase"),
        "tokens": selected.get("selection", {}).get("tokens"),
        "widths": {str(k): v for k, v in selected.get("widths", {}).items()},
        "advice": report.get("agent"),
    }


def run_study(
    recipe,
    *,
    tiers=tuple(TIERS),
    rounds=3,
    agent=None,
    confirm=False,
    output_root=None,
    model=None,
    cache_dir=None,
    data=None,
    holdout_data=None,
    holdout_ledger=None,
    offline=False,
    progress=lambda message: None,
):
    """Explore bounded tiers, then optionally confirm one preselected finalist per tier."""
    tiers = tuple(tiers)
    if not tiers or len(set(tiers)) != len(tiers) or not set(tiers) <= TIERS.keys():
        raise ValueError("expected distinct supported RQ tiers")
    if type(rounds) is not int or not 1 <= rounds <= 32:
        raise ValueError("rounds must be between 1 and 32 per tier")
    if type(confirm) is not bool:
        raise ValueError("confirm must be boolean")
    raw, opts, base = sdk._load(
        recipe,
        {
            "model": model,
            "output_root": output_root,
            "cache_dir": cache_dir,
            "data": data,
            "holdout_data": holdout_data,
            "holdout_ledger": holdout_ledger,
            "offline": offline,
            "smoke": False,
            "plan_only": False,
            "regression_only": False,
        },
        development_only=not confirm,
    )
    if any(opts[x] for x in ("smoke", "plan_only", "regression_only")) or base.reuse_text:
        raise ValueError("studies require a searchable recipe and independent data")
    if confirm and (
        not opts["holdout_data"] or (len(tiers) > 1 and not Path(opts["holdout_data"]).is_dir())
    ):
        raise ValueError(
            "supply a fresh confirmation file or a directory of batches for multiple tiers"
        )
    output = Path(opts["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="study-", dir=output))
    (root / "recipe.json").write_bytes(raw)
    study = {
        "format": "rotquant-study-v1",
        "model": opts["model"],
        "output_dir": str(root),
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "tiers": list(tiers),
        "rounds": rounds,
        "trials": [],
        "frontier": [],
        "finalists": [],
        "confirmations": [],
        "qualified": False,
        "status": "running",
    }
    trials = study["trials"]
    if agent is bayesian_agent:
        study["adviser"] = "bayes"
    started = time.monotonic()

    def save():
        study["seconds"] = time.monotonic() - started
        auto._write(root / "study.json", study)

    def remaining():
        return base.compute_budget - (time.monotonic() - started)

    common = {
        "cache_dir": opts["cache_dir"],
        "local_files_only": opts["offline"],
        "progress": progress,
    }
    try:
        plan = auto.compress(
            opts["model"],
            settings=base,
            revision=opts["revision"],
            plan_only=True,
            output_dir=root / "plan",
            **common,
        )
        if plan["status"] != "planned":
            study.update(status=plan["status"], reason=plan.get("reason"))
            return study
        revision = plan.get("revision") or opts["revision"]
        if not Path(opts["model"]).is_absolute() and not re.fullmatch(
            "[a-f0-9]{40}", revision or ""
        ):
            raise ValueError("missing immutable source revision")
        study["revision"] = revision
        common.update(revision=revision, data=opts["data"], holdout_ledger=opts["holdout_ledger"])
        base = replace(base, history=False)
        auto._write(
            root / "effective.json", {**opts, "revision": revision, "settings": asdict(base)}
        )
        seen = set()
        for tier in tiers:
            cfg = replace(base, bits=(TIERS[tier],))
            for iteration in range(rounds):
                if remaining() <= 0:
                    study.update(status="budget_exhausted")
                    return study
                key = fingerprint(_knobs(cfg))
                if key in seen:
                    break
                seen.add(key)
                index = len(trials)
                relative = Path(f"{index:03d}-{tier}")
                progress(f"{tier} · experiment {iteration + 1}/{rounds}")
                report = auto.compress(
                    opts["model"],
                    output_dir=root / relative,
                    development_only=True,
                    settings=replace(cfg, compute_budget=remaining()),
                    **common,
                )
                if report.get("source_hash"):
                    for field, value in (
                        ("source_hash", report["source_hash"]),
                        ("selection_digest", report["dataset"]["splits"]["selection"]["digest"]),
                        (
                            "calibration_digest",
                            report["dataset"]["splits"]["calibration"]["digest"],
                        ),
                    ):
                        if study.setdefault(field, value) != value:
                            raise ValueError("study source or development windows changed")
                    digest = report.get("repetition", {}).get("digest")
                    if digest and study.setdefault("repetition_digest", digest) != digest:
                        raise ValueError("study coding prompts or decoding policy changed")
                trial = _measurement(report, cfg, tier, index, relative)
                trial["report_sha256"] = hashlib.sha256(
                    (root / trial["report"]).read_bytes()
                ).hexdigest()
                trials.append(trial)
                study["frontier"] = frontier(trials)
                request = {
                    "format": "rotquant-agent-v1",
                    "tier": tier,
                    "tolerance": base.max_ppl_increase,
                    "frontier": study["frontier"],
                    "trials": trials,
                    "remaining_rounds": rounds - iteration - 1,
                }
                auto._write(root / relative / "observation.json", request)
                save()
                # Hand out detached JSON. Callers cannot mutate the record through a callback.
                observation = json.loads(json.dumps(request, allow_nan=False))
                if isinstance(agent, _CommandAgent):
                    left = remaining()
                    if left <= 0:
                        study["status"] = "budget_exhausted"
                        return study
                    try:
                        decision = agent(observation, remaining=left)
                    except subprocess.TimeoutExpired:
                        if remaining() > 0:
                            raise
                        study["status"] = "budget_exhausted"
                        return study
                else:
                    decision = (agent or _next)(observation)
                if (
                    not isinstance(decision, dict)
                    or decision.keys() - {"stop", "settings", "reason"}
                    or not isinstance(decision.get("reason"), str)
                    or not decision["reason"].strip()
                    or type(decision.get("stop", False)) is not bool
                    or (decision.get("stop") and "settings" in decision)
                ):
                    raise ValueError("invalid agent response")
                auto._write(root / relative / "proposal.json", decision)
                if report["status"] == "budget_exhausted" or remaining() <= 0:
                    study["status"] = "budget_exhausted"
                    return study
                if decision.get("stop"):
                    break
                cfg = _validate_choice(base, _knobs(cfg), decision.get("settings"), tier)
        # Every choice is frozen before any confirmation data is opened.
        selected = []
        for tier in tiers:
            eligible = [
                t
                for t in trials
                if t["tier"] == tier
                and t["status"] == "development_only"
                and t["within_budget"]
                and t["passes_selection"]
                and t["increase"] < base.max_ppl_increase
            ]
            if eligible:
                order = (
                    ("increase", "bytes") if base.objective == "quality" else ("bytes", "increase")
                )
                selected.append(min(eligible, key=lambda t: tuple(t[k] for k in order)))
        study["finalists"] = [t["number"] for t in selected]
        save()
        if not confirm:
            study.update(status="development_only")
            return study
        for t in selected:
            if remaining() <= 0:
                study["status"] = "budget_exhausted"
                return study
            path = Path("confirm-" + t["tier"])
            cfg = _validate_choice(base, {}, t["settings"], t["tier"])
            if not re.fullmatch("[a-f0-9]{64}", t.get("selection_id") or ""):
                raise ValueError("missing locked selection identity")
            result = auto.compress(
                opts["model"],
                output_dir=root / path,
                settings=replace(cfg, compute_budget=remaining()),
                holdout_data=opts["holdout_data"],
                expected_selection=t["selection_id"],
                keep_rejected=opts["keep_rejected"],
                **common,
            )
            if result["qualified"] and (
                result["status"] != "passed"
                or result.get("selection_id") != t["selection_id"]
                or result.get("export", {}).get("artifact_bytes") != t["bytes"]
                or result.get("holdout", {}).get("fresh") is not True
            ):
                raise ValueError("confirmation does not match the fresh locked selection")
            study["confirmations"].append(
                {
                    "tier": t["tier"],
                    "number": t["number"],
                    "status": result["status"],
                    "qualified": result["qualified"],
                    "selection_id": result.get("selection_id"),
                    "report": str(path / "report.json"),
                    "report_sha256": hashlib.sha256(
                        (root / path / "report.json").read_bytes()
                    ).hexdigest(),
                }
            )
            save()
            if result["status"] == "budget_exhausted":
                study["status"] = "budget_exhausted"
                return study
            if result.get("holdout", {}).get("status") == "exhausted":
                break
        study["qualified"] = len(study["confirmations"]) == len(tiers) and all(
            r["qualified"] for r in study["confirmations"]
        )
        study["status"] = "passed" if study["qualified"] else "incomplete"
        return study
    except Exception as exc:
        study.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rotquant study", description=__doc__)
    parser.add_argument("recipe", type=Path)
    for k in ("model", "output-root", "cache-dir", "data", "holdout-data", "holdout-ledger"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--tiers", default=",".join(TIERS))
    parser.add_argument("--rounds", type=int, default=3)
    planner = parser.add_mutually_exclusive_group()
    planner.add_argument("--bayes", action="store_true", help="use the local Bayesian adviser")
    planner.add_argument(
        "--agent", type=Path, help="trusted local JSON experiment planner executable"
    )
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = vars(parser.parse_args(argv))
    args["tiers"] = args["tiers"].split(",")
    try:
        if args.pop("bayes"):
            args["agent"] = bayesian_agent
        elif args["agent"]:
            args["agent"] = command_agent(args["agent"])
        result = run_study(**args, progress=lambda s: print(s, file=sys.stderr, flush=True))
    except (
        ImportError,
        ValueError,
        OSError,
        RuntimeError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"study failed · {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0 if result["status"] in {"passed", "development_only"} else 2
