"""Direct Qwen4 text compression in a RotQuant source checkout.

The family-specific scripts are loaded only when explicitly requested. Neither
planning nor training promotes a model or touches the confirmation ledger.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_BUDGET = 11_000_000_000


def _path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("expected a nonempty local path")
    return Path(value).expanduser()


def _plan(audit, cache, budget, mode):
    from scripts import qwen4_source_budget as planner

    if (audit is None) == (cache is None):
        raise ValueError("provide exactly one audit or cache directory")
    specs = planner.inventory(
        audit=None if audit is None else _path(audit).resolve(strict=True),
        cache=None if cache is None else _path(cache).resolve(strict=True),
    )
    return planner.plan(specs, budget=budget, mode=mode)


def _target(budget):
    return {
        "target": {
            "max_artifact_bytes": budget,
            "ppl_relative_increase_lt": 0.02,
            "requires_fresh_holdout": True,
        },
        "quality_passed": None,
        "promoted": False,
    }


def plan_qwen4_source(
    *,
    audit: str | Path | None = None,
    cache: str | Path | None = None,
    budget: int = DEFAULT_BUDGET,
    mode: str = "sign",
) -> dict:
    """Size the 40-layer text package from pinned local headers or cache metadata.

    This does no network access or weight reads. Budget is in decimal bytes.
    The returned estimate includes the n-gram table and a framing allowance.
    """
    plan = _plan(audit, cache, budget, mode)
    return {**plan, **_target(budget)}


def plan_qwen4_matched(cache: str | Path) -> dict:
    """Estimate the direct IQ research package from local BF16/DF11 metadata only.

    No model weights are read or downloaded. The projection covers the base
    package before the optional QAT overlay and fitted gains.
    """
    from scripts import qwen4_matched as mixed

    plan = mixed.plan(_path(cache).resolve(strict=True))
    return {
        **plan,
        **_target(mixed.CAP),
        "status": "estimate",
        "research_only": True,
        "split": "development",
        "artifact_bytes": None,
    }


def run_qwen4_matched(
    cache: str | Path,
    diagnostic_cache: str | Path | None = None,
    records: str | Path | None = None,
    probe: str | Path | None = None,
    base: str | Path | None = None,
    output: str | Path | None = None,
    *,
    threads: int = 4,
    queries: int = 3,
) -> dict:
    """Run the CPU research study from pinned local inputs in a new directory.

    Start with run_qwen4_matched(cache, records=development_json, output=new_dir).
    The full BF16/DF11 cache supplies the teacher. Optionally reuse a diagnostic
    cache or trellis probe, or add the trial11 comparison. The study searches
    48 development windows and checks the frozen export on 16 more. It downloads
    nothing and never promotes a model. Threads control native codecs only.
    """
    if records is None or output is None:
        raise ValueError("both records and output are required")
    from scripts import qwen4_matched_study as study

    dest = _path(output)
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(dest)
    dest = dest.resolve()
    digest = study.run(
        _path(cache),
        None if diagnostic_cache is None else _path(diagnostic_cache),
        _path(records),
        None if probe is None else _path(probe),
        None if base is None else _path(base),
        dest,
        threads=threads,
        queries=queries,
    )
    path = dest / "summary.json"
    study._pin(path, digest)
    result = study.tr._read(path)
    model = dest / "study" / "frozen"
    comparison = dest / "check" / "comparison.json"
    if (
        result.get("format") != "qwen4-matched-study-v1"
        or result.get("source") != study.tr.SOURCE
        or result.get("records") != study.mixed.stream.RECORDS
        or result.get("split") != "development"
        or result.get("threads") != threads
        or result.get("queries_per_arm") != queries
        or result.get("quality_passed", False) is not None
        or result.get("promoted") is not False
        or model.is_symlink()
        or type(result.get("artifact_bytes")) is not int
        or not 0 < result["artifact_bytes"] <= study.mixed.CAP
        or result["artifact_bytes"] != study.tr._bytes(model)
    ):
        raise ValueError("inconsistent matched research receipt")
    study._pin(model / "manifest.json", result["frozen_sha256"])
    study._pin(comparison, result["comparison_sha256"])
    return {
        **result,
        **_target(study.mixed.CAP),
        "status": "research",
        "research_only": True,
        "summary_sha256": digest,
        "output": str(dest),
        "model_path": str(model),
        "comparison_path": str(comparison),
    }


def review_qwen4_adaptive(search: str | Path, *, sha256: str) -> dict:
    """Reproduce the initial choice and propose two new trajectories using only development."""
    from scripts import qwen4_adaptive_refine as refine

    study = refine.study
    path = _path(search)
    if path.parts[-2:] != ("study", "search.json") or path.parent.is_symlink():
        raise ValueError("Expected an adaptive study/search.json")
    refine.comparison._pin(path, sha256)
    data = refine.tr._read(path)
    expected = {
        "format": "qwen4-adaptive-search-v1",
        "source": refine.tr.SOURCE,
        "records": refine.build.mixed.stream.RECORDS,
        "windows": [study.FIRST, study.STOP],
        "settings": {k: list(v) for k, v in study.PROFILES.items()},
        "scales": list(study.SCALES),
        "promoted": False,
        "quality_passed": None,
        **study.OPTIONS,
    }
    if (
        not isinstance(data, dict)
        or data.keys()
        != set(expected)
        | {
            "format",
            "plan_sha256",
            "teacher_sha256",
            "threads",
            "manifest_sha256",
            "replay_sha256",
            "overlay_sha256",
            "branch",
            "profile",
            "router_probe",
            "search",
            "baseline",
            "vs_raw",
        }
        or any(data[k] != v for k, v in expected.items())
        or data["teacher_sha256"] != refine.comparison.C4_STATES
    ):
        raise ValueError("Expected the adaptive development search")
    sweeps = data["search"]["sweeps"]
    report, name, profile = study.select(sweeps)
    if (
        data["search"] != {**report, "sweeps": sweeps}
        or data["branch"] != name
        or data["profile"] != profile
    ):
        raise ValueError("Inconsistent adaptive search selection")
    return {
        "search_sha256": sha256,
        "split": "development",
        "windows": data["windows"],
        "profile": profile,
        "proposals": refine.proposals(sweeps),
        "scales": list(study.SCALES),
        **_target(refine.build.mixed.CAP),
    }


# Canonical subset of qwen4_projection_check.BASELINE shared by all three writers.
# The baseline's "candidate" becomes "direct" in each transfer comparison.
_TRANSFER_CONTROLS = "21f7134c7ab5895c6aa06c4a534c1e87ed9c872ec43f2bb80e2e010b3c2e59d4"


def _transfer_context(report, check):
    """Recreate the exact pre-replay receipt and check its control scores."""
    import hashlib
    import json
    import re

    def pin(value):
        return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)

    def gain(value):
        return type(value) in (float, int) and 0.5 <= value <= 1.5

    exchange = report["format"] == "qwen4-iq-exchange-comparison-v1"
    context = {k: v for k, v in report.items() if k not in ("c4", "domains", "frozen_sha256")}
    fields = {
        "format",
        "source",
        "split",
        "selection",
        "quality_passed",
        "promoted",
        "inputs",
        "manifest_sha256",
        "baseline_sha256",
    }
    fields.update({"export_sha256"} if exchange else {"packages", "threads"})
    manifest = context["manifest_sha256"]
    if (
        context.keys() != fields
        or context["baseline_sha256"] != check.BASELINE
        or not pin(manifest)
        or manifest == check.tiers.DIRECT
        or (exchange and not pin(context["export_sha256"]))
    ):
        raise ValueError("Expected a frozen development comparison")
    if not exchange:
        packages = context["packages"]
        candidate = packages["candidate"]
        size = candidate["artifact_bytes"]
        profile = candidate["profile"]
        if (
            type(context["threads"]) is not int
            or not 1 <= context["threads"] <= 64
            or packages.keys() != {"candidate", "direct"}
            or type(packages["direct"]["artifact_bytes"]) is not int
            or packages["direct"]
            != {
                "manifest_sha256": check.tiers.DIRECT,
                "artifact_bytes": 11_990_368_069,
                "profile": [0.85, 0.925, 1.025, 0.85, 0.925, 1.025, 0.97],
            }
            or candidate["manifest_sha256"] != manifest
            or type(size) is not int
            or size <= 0
            or not isinstance(profile, list)
            or len(profile) != 7
            or not all(map(gain, profile))
        ):
            raise ValueError("Invalid development packages")
        common = {"manifest_sha256", "artifact_bytes", "profile"}
        if context["format"] == "qwen4-projection-comparison-v1":
            if (
                candidate.keys() != common | {"budget_bytes", "corrections", "ple_gain"}
                or type(candidate["budget_bytes"]) is not int
                or candidate["budget_bytes"] != check.mixed.CAP
                or size > check.mixed.CAP
                or type(candidate["corrections"]) is not int
                or candidate["corrections"] < 0
                or not gain(candidate["ple_gain"])
            ):
                raise ValueError("Invalid projection package")
        elif (
            candidate.keys() != common | {"stream_bytes", "base_stream_bytes", "residual_experts"}
            or any(type(candidate[k]) is not int for k in candidate.keys() - common)
            or not 0 < candidate["base_stream_bytes"] < candidate["stream_bytes"] <= check.mixed.CAP
            or not 0 < candidate["residual_experts"] <= 40 * 256
            or size <= packages["direct"]["artifact_bytes"]
            or profile != packages["direct"]["profile"]
        ):
            raise ValueError("Invalid entropy-budget package")
    frozen = (json.dumps(context, indent=2, allow_nan=False) + "\n").encode()
    controls = {"inputs": context["inputs"]}
    for key in ("c4", "domains"):
        arms = report[key]["arms"]
        controls[key] = [arms["bf16"], arms["direct"]]
    if (
        hashlib.sha256(frozen).hexdigest() != report["frozen_sha256"]
        or hashlib.sha256(json.dumps(controls, sort_keys=True).encode()).hexdigest()
        != _TRANSFER_CONTROLS
    ):
        raise ValueError("Changed comparison inputs, frozen receipt or reference arms")


def _transfer_match(value, expected):
    """Only fields emitted by the scorer are allowed, including inside a nested summary."""
    import math

    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and value.keys() == expected.keys()
            and all(_transfer_match(value[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(value, list)
            and len(value) == len(expected)
            and all(_transfer_match(a, b) for a, b in zip(value, expected, strict=True))
        )
    if isinstance(expected, float):
        return (
            type(value) in (int, float)
            and math.isfinite(value)
            and math.isclose(value, expected, abs_tol=1e-12)
        )
    return type(value) is type(expected) and value == expected


def _transfer_suite(report, key, n, length, check):
    import math

    exchange = report["format"] == "qwen4-iq-exchange-comparison-v1"
    names = {"bf16", "direct", "candidate"}
    pairs = ["candidate_vs_bf16", "candidate_vs_direct"]
    if exchange:
        names.add("unscaled")
        pairs.extend(["unscaled_vs_bf16", "candidate_vs_unscaled"])
    else:
        pairs.append("direct_vs_bf16")
    suite = report[key]
    arms = suite["arms"]
    if not isinstance(arms, dict) or arms.keys() != names:
        raise ValueError("Invalid development arms")
    for arm in arms.values():
        expected = {}
        for metric in ("nll", "teacher_kl", "top1_agreement", "top8_overlap"):
            routes = metric == "top8_overlap"
            field = "top8_by_layer" if routes else "per_document_" + metric
            values = arm[field]
            if (
                not isinstance(values, list)
                or len(values) != (40 if routes else n)
                or any(type(v) not in (float, int) or not 0 <= v < math.inf for v in values)
                or (metric.startswith("top") and max(values) > 1)
            ):
                raise ValueError("Invalid per-document development scores")
            expected[field] = values
            expected[metric] = math.fsum(values) / len(values)
        expected["ppl"] = math.exp(expected["nll"])
        if not _transfer_match(arm, expected):
            raise ValueError("Inconsistent development arm scores or perplexity")
    settings = check.adaptive.paired.study.BOOTSTRAP
    expected = {
        **report["inputs"][key],
        "documents": n,
        "scored_tokens": n * length,
        "paired_document_bootstrap": settings,
        "arms": arms,
    }
    if not exchange:
        expected["window_length"] = length + 1
    if key == "domains":
        expected["by_domain"] = check.domains._breakdown(suite, expected["domains"])
    for pair in pairs:
        a, b = pair.split("_vs_")
        expected[pair] = check.tiers._against_direct(arms[a], arms[b], settings)
    if not _transfer_match(suite, expected):
        raise ValueError("Changed comparison inputs or inconsistent development summary")
    return arms["candidate"]["per_document_nll"], arms["direct"]["per_document_nll"]


def review_qwen4_transfer(comparison: str | Path, *, sha256: str) -> dict:
    """Review exchange, entropy-budget or projection regressions against adaptive IQ.

    This diagnostic never chooses a model or consumes confirmation data.
    It compares each domain separately so pooled C4 wins cannot mask regressions.
    """
    import hashlib
    import json
    import math

    from scripts import qwen4_projection_check as check

    def unique_fields(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate development comparison fields")
        # The decoder visits every nested object before any scoring code runs.
        if data.get("split", "development") != "development" or any(
            k in data for k in ("lock_sha256", "reservation", "confirmed_below_2_percent")
        ):
            raise ValueError("Changed comparison inputs, expected a frozen development comparison")
        return data

    path = _path(comparison)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a development comparison file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Wrong comparison digest")
    report = json.loads(raw, object_pairs_hook=unique_fields)
    if (
        not isinstance(report, dict)
        or report.get("format")
        not in (
            "qwen4-iq-exchange-comparison-v1",
            "qwen4-budget-comparison-v1",
            "qwen4-projection-comparison-v1",
        )
        or report.get("split") != "development"
        or report.get("source") != check.tr.SOURCE
        or report.get("selection") is not False
        or report.get("quality_passed", False) is not None
        or report.get("promoted") is not False
    ):
        raise ValueError("Expected a frozen development comparison")
    try:
        _transfer_context(report, check)
        rows = {
            k: _transfer_suite(report, k, n, length, check)
            for k, n, length in (("c4", 32, 127), ("domains", 25, 89))
        }
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError("Malformed frozen development comparison") from error
    changes = {}
    for key, (a, b) in rows.items():
        delta = [v - w for v, w in zip(a, b, strict=True)]
        changes[key] = 100 * math.expm1(math.fsum(delta) / len(delta))
        if key == "domains":
            for i, domain in enumerate(check.domains.DOMAINS):
                changes[domain] = 100 * math.expm1(math.fsum(delta[i * 5 : i * 5 + 5]) / 5)
    worst = max(check.domains.DOMAINS, key=changes.__getitem__)
    return {
        "comparison_sha256": sha256,
        "split": "development",
        "ppl_change_vs_adaptive_percent": changes,
        "regressions": [k for k, v in changes.items() if v > 0],
        "worst_domain": worst,
        "c4_gain_with_domain_loss": changes["c4"] < 0 < changes[worst],
        "quality_passed": None,
        "promoted": False,
    }


def refine_qwen4_adaptive(
    cache: str | Path,
    *,
    run: str | Path,
    parent: str | Path,
    records: str | Path,
    output: str | Path,
    export_sha256: str,
    residual_sha256: str,
    threads: int = 4,
) -> dict:
    """Replay the paired proposals and residual, freeze, then compare on reserved development."""
    from scripts import qwen4_adaptive_refine as refine

    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Expected one to 64 CPU threads")
    cache, run, parent, records, output = map(_path, (cache, run, parent, records, output))
    if any(
        p.is_symlink() for p in (cache, run, parent, records, output)
    ) or output.resolve().is_relative_to(cache.resolve()):
        raise ValueError("Expected local inputs and a separate output directory")
    check = refine.comparison
    tr = refine.tr
    check._pin(cache / "sources.json", tr.SOURCE)
    check._pin(records, refine.build.mixed.stream.RECORDS)
    check._pin(run / "study/export.json", export_sha256)
    check._pin(run / "residual/report.json", residual_sha256)
    search_pin = tr._read(run / "study/export.json")["search_sha256"]
    plan = review_qwen4_adaptive(run / "study/search.json", sha256=search_pin)
    digest = refine.refine(run, parent, records, output, export_sha256, residual_sha256, threads)
    check._pin(output / "study/export.json", digest)
    export = tr._read(output / "study/export.json")
    check._pin(output / "study/search.json", export["search_sha256"])
    chosen = tr._read(output / "study/search.json")
    if (
        chosen["followup"]["candidates"] != plan["proposals"]
        or export["promoted"] is not False
        or export["quality_passed"] is not None
    ):
        raise ValueError("Inconsistent adaptive refinement")
    measured = check.compare(
        output, export["manifest_sha256"], parent, cache, records, output / "check", threads=threads
    )
    check._pin(output / "check/comparison.json", measured)
    result = tr._read(output / "check/comparison.json")
    if (
        result["split"] != "development"
        or result["promoted"] is not False
        or result["quality_passed"] is not None
        or result["packages"]["candidate"]["manifest_sha256"] != export["manifest_sha256"]
    ):
        raise ValueError("Inconsistent development comparison")
    summary = {
        "format": "qwen4-adaptive-study-v1",
        "source": tr.SOURCE,
        "split": "development",
        "search_sha256": search_pin,
        "residual_sha256": residual_sha256,
        "refinement_sha256": export["search_sha256"],
        "export_sha256": digest,
        "manifest_sha256": export["manifest_sha256"],
        "artifact_bytes": export["artifact_bytes"],
        "profile": chosen["profile"],
        "use_residual": chosen["use_residual"],
        "comparison_sha256": measured,
        "c4": result["c4"]["candidate_vs_bf16"],
        "domains": result["domains"]["candidate_vs_bf16"],
        **_target(refine.build.mixed.CAP),
    }
    return {**summary, "summary_sha256": refine.trace.write(output / "summary.json", summary)}


def review_qwen4_matched(search: str | Path, *, sha256: str) -> dict:
    """Replay only the pinned 48-window development search, without opening a model.

    Settings are final-layer router, routed and shared multipliers. Each measured
    score uses its chosen logit scale. The selected search profile can still lose
    to raw IQ, in which case branch and profile describe the neutral fallback.
    """
    import json
    import re

    from scripts import qwen4_matched_search as runner

    path = _path(search)
    if (
        path.parts[-2:] != ("study", "search.json")
        or path.parent.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 2**20
    ):
        raise ValueError("expected a local study/search.json receipt")
    raw = path.read_bytes()
    if not isinstance(sha256, str) or runner.tr.prep._sha(raw) != sha256:
        raise ValueError("wrong matched search digest")
    data = json.loads(raw, object_pairs_hook=runner.tr.budgeter.audit_model._unique)
    contract = {
        "format": "qwen4-matched-search-v1",
        "source": runner.tr.SOURCE,
        "records": runner.mixed.stream.RECORDS,
        "windows": [0, runner.N],
        "promoted": False,
        "quality_passed": None,
    }
    pins = ("manifest_sha256", "replay_sha256", "overlay_sha256")
    fields = {*contract, *pins, "control_nll", "prefix", "search", "vs_raw", "branch", "profile"}
    if (
        not isinstance(data, dict)
        or set(data) != fields
        or any(data[k] != v for k, v in contract.items())
    ):
        raise ValueError("expected the matched development search")
    controls = data.get("control_nll")
    labels = set(runner.replay.LABELS)
    if not isinstance(controls, dict) or set(controls) not in (labels, labels | {"qat"}):
        raise ValueError("unexpected development controls")
    for key in pins:
        pin = data[key]
        optional = key == "overlay_sha256" and pin is None and "qat" not in controls
        if not optional and (not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin)):
            raise ValueError(f"invalid {key}")
        contract[key] = pin
    for key in ("prefix", "search", "vs_raw"):
        row = data.get(key)
        if (
            not isinstance(row, dict)
            or row.get("split") != "development"
            or row.get("documents") != runner.N
            or row.get("promoted") is not False
            or row.get("quality_passed", False) is not None
        ):
            raise ValueError("expected only development measurements")

    try:
        prefix = runner.choose_prefix(controls)
        branch = prefix["selected"]
        saved = data["search"]
        result = runner.search(
            lambda k, _: saved["sweeps"][k],
            controls[branch],
            queries=saved["queries_per_arm"],
            verbose=False,
        )
        selected = result["selected"]
        scores = result["sweeps"][selected][str(result["scales"][selected])]
        final = runner.bo.review(
            {"raw": controls[runner.replay.BASE], "selected": scores},
            baseline="raw",
            **runner.OPTIONS,
        )
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete or invalid development measurements") from exc

    chosen = final["selected"] == "selected"
    expected = {
        **contract,
        "control_nll": controls,
        "prefix": prefix,
        "search": result,
        "vs_raw": final,
        "branch": branch if chosen else runner.replay.BASE,
        "profile": result["profile"] if chosen else [1.0] * 4,
    }
    # JSON comparison distinguishes booleans from numeric settings such as 1.0.
    if json.dumps(data, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError("inconsistent matched settings, proposals, scores or selection")
    return {
        "search_sha256": sha256,
        "manifest_sha256": contract["manifest_sha256"],
        "split": result["split"],
        "windows": contract["windows"],
        "scored_tokens": result["scored_tokens"],
        "observed": len(result["scores"]),
        "search_branch": branch,
        "leaders": result["leaders"],
        "selected": selected,
        "settings": result["settings"],
        "scores": {
            k: {
                "nll": v["nll"],
                "robust_delta": v["robust_delta"],
                "logit_scale": result["scales"][k],
            }
            for k, v in result["scores"].items()
        },
        "branch": expected["branch"],
        "profile": expected["profile"],
        "kept_search_profile": chosen,
        "robust_delta_vs_raw": final["scores"]["selected"]["robust_delta"],
        "next_experiments": [
            {"id": k, "settings": settings, "status": "unmeasured"}
            for k, settings in result["next_experiments"].items()
        ],
        "quality_passed": None,
        "promoted": False,
    }


def _validate_output(runner, dest, plan, result, extra=None):
    """A finished training call alone cannot establish size or quality."""
    if (
        not isinstance(result, dict)
        or result.get("format") != "rotquant-qwen4-source-training-v1"
        or result.get("model") != "model"
        or result.get("layers") != 40
        or result.get("budget") != plan["budget_bytes"]
        or result.get("quality_passed", False) is not None
        or runner._read(dest / "training.json") != result
    ):
        raise ValueError("inconsistent source training receipt")
    model = dest / "model"
    if model.is_symlink() or not model.is_dir():
        raise ValueError("missing source model directory")
    size = runner._bytes(model)
    if (
        size <= 0
        or result.get("artifact_bytes") != size
        or result.get("within_budget") is not (size <= plan["budget_bytes"])
    ):
        raise ValueError("measured source model bytes differ from training receipt")
    if result["within_budget"]:
        manifest = runner.verify(model, result["manifest_sha256"])
    else:
        # Retain a measured overshoot for the next budget decision. It cannot
        # be loaded as a candidate by the runtime verifier.
        path = model / "manifest.json"
        if runner.sha(path) != result["manifest_sha256"]:
            raise ValueError("source training manifest mismatch")
        manifest = runner._read(path)
    if manifest["plan"] != plan:
        raise ValueError("source training changed the requested plan")
    for key in ("refinement", "allocation", "allocation_sha256"):
        if manifest.get(key) != (extra or {}).get(key):
            raise ValueError("source training changed the requested expert settings")


def train_qwen4_source(
    cache: str | Path,
    output: str | Path,
    *,
    budget: int = DEFAULT_BUDGET,
    mode: str = "sign",
    steps: int = 4,
    batch_size: int = 8,
    seed: int = 0,
    learn_rotation: bool = True,
    compare_rotations: bool = False,
    resume: bool = False,
    allocation: str | Path | None = None,
    allocation_sha256: str | None = None,
    refinement_rounds: int = 0,
    refinement_moves: int = 8,
) -> dict:
    """Fit a new candidate on the local CUDA runtime, using the original BF16 cache.

    Supply a new output path. Resume only an interrupted run with the same
    source and settings. The returned size is measured on the completed package.
    Development error does not qualify a candidate for the release catalogue.
    Set learn_rotation=False for a matched Hadamard-only training control.
    Set compare_rotations=True to fit both arms and select per expert.
    Supply the allocation path and digest together for layer-specific row counts.
    Positive refinement_rounds enable hard-code and scale refinement after fixed QAT.
    """
    from scripts import qwen4_source_train as runner

    source = _path(cache).resolve(strict=True)
    dest = _path(output)
    if type(learn_rotation) is not bool:
        raise ValueError("learn_rotation must be boolean")
    if type(compare_rotations) is not bool or (compare_rotations and not learn_rotation):
        raise ValueError("compare_rotations requires a boolean and enabled rotation learning")
    if type(resume) is not bool or dest.is_symlink():
        raise ValueError("expected a boolean resume flag and a direct output path")
    dest = dest.resolve()
    if source.is_relative_to(dest) or dest.is_relative_to(source):
        raise ValueError("keep the source and output separate")
    if not resume and dest.exists():
        raise FileExistsError(dest)
    if resume and (not dest.is_dir() or (dest / "model" / "manifest.json").exists()):
        raise ValueError("expected an interrupted run to resume")
    plan = _plan(None, source, budget, mode)
    requested = runner._options(
        plan, allocation, allocation_sha256, refinement_rounds, refinement_moves
    )
    extra = {}
    if allocation is not None:
        extra.update(allocation=allocation, allocation_sha256=allocation_sha256)
    if refinement_rounds:
        extra.update(refinement_rounds=refinement_rounds, refinement_moves=refinement_moves)
    result = runner.train(
        source,
        dest,
        budget=budget,
        mode=mode,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        learn_rotation=learn_rotation,
        compare_rotations=compare_rotations,
        resume=resume,
        **extra,
    )
    _validate_output(runner, dest, plan, result, requested)
    return {
        **result,
        **_target(budget),
        "status": "candidate" if result["within_budget"] else "over_budget",
        "output": str(dest),
        "model_path": str(dest / "model"),
    }


def review_qwen4_source(run: str | Path, *, manifest_sha256: str) -> dict:
    """Review an in-budget package for the next experiment, using development data only.

    Only counters from the externally pinned model manifest can enter the
    report. Never read neighbouring holdout scores, generated text or training
    logs into an agent prompt.
    """
    import math

    from scripts import qwen4_source_train as runner

    model = _path(run) / "model"
    if model.is_symlink():
        raise ValueError("expected a direct model directory")
    manifest = runner.verify(model, manifest_sha256)
    if "gain_profile" in manifest:
        raise ValueError("A gain profile needs a separate packed development comparison")
    layers = manifest["layers"]
    if len(layers) != 40:
        raise ValueError("incomplete Qwen4 development measurements")
    for i, layer in enumerate(layers):
        if layer["index"] != i or layer["experts"] != 256:
            raise ValueError("unexpected Qwen4 expert count or order")
        for field in ("fixed_nmse", "selected_nmse"):
            x = layer[field]
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError("invalid development NMSE")
        for field, limit in (
            ("no_train_routes", 256),
            ("no_dev_routes", 256),
            ("fallbacks", 256),
            ("trained_projections", 512),
            ("nonzero_rotations", 512),
        ):
            x = layer[field]
            if type(x) is not int or not 0 <= x <= limit:
                raise ValueError("invalid expert measurement count")

    def total(key):
        return sum(row[key] for row in layers)

    fixed, selected = (total(k) / len(layers) for k in ("fixed_nmse", "selected_nmse"))
    worst = sorted(layers, key=lambda row: -row["selected_nmse"])[:5]
    suggested = []
    gains = {}
    if "recovery" in manifest:
        stats = [row["gain_calibration"] for row in layers]
        for stat in stats:
            if any(
                type(stat[k]) not in (int, float) or not math.isfinite(stat[k]) or stat[k] < 0
                for k in ("selection_before", "selection_after")
            ) or stat["accepted"] is not (stat["selection_after"] < stat["selection_before"]):
                raise ValueError("invalid gain selection")
        gains = {
            "gain_selection": {
                "metric": "Mean routed mixture NMSE on two selection windows",
                "layers_accepted": sum(s["accepted"] for s in stats),
                "before": sum(s["selection_before"] for s in stats) / len(stats),
                "selected": sum(min(s["selection_before"], s["selection_after"]) for s in stats)
                / len(stats),
            }
        }
        suggested.append(
            "Measure expert gain calibration and trellis coding separately and together "
            "on the same excluded development windows."
        )
    if total("no_train_routes") or total("no_dev_routes"):
        suggested.append(
            "Collect more disjoint calibration windows for under-routed experts. "
            "Compare routed-only errors and report coverage before accepting any change."
        )
    if total("nonzero_rotations"):
        suggested.append(
            "Compare fixed-rotation and learned-rotation QAT at equal bytes, steps and seed."
        )
    suggested.append(
        "Test moving ternary rows to the highest-error layers at constant total bytes. "
        "Rank with paired full-model development perplexity and unprotected coding replays."
    )
    return {
        "format": "rotquant-qwen4-development-review-v1",
        "manifest_sha256": manifest_sha256,
        "artifact_bytes": runner._bytes(model),
        **gains,
        "development": {
            "metric": ("Pre-gain " if gains else "")
            + "Mean expert output NMSE including non-dispatched calibration tokens",
            "fixed_nmse": fixed,
            "selected_nmse": selected,
            "reduction_percent": None if fixed == 0 else 100 * (1 - selected / fixed),
            "highest_error_layers": [row["index"] for row in worst],
            "fallbacks": total("fallbacks"),
            "trained_projections": total("trained_projections"),
            "nonzero_rotations": total("nonzero_rotations"),
        },
        "coverage": {
            "experts": total("experts"),
            "no_train_routes": total("no_train_routes"),
            "no_dev_routes": total("no_dev_routes"),
        },
        "next_experiments": suggested,
        "quality_passed": None,
        "promoted": False,
    }


def capture_qwen4_df11(
    metadata, tokenizer, output, *, workers=4, resume=False, reuse=None, wait=False
):
    """Capture pinned BF16 ranges, optionally reusing a local or still-staging source."""
    from scripts import qwen4_df11_direct as direct

    return direct.build(
        _path(metadata),
        _path(tokenizer),
        _path(output),
        workers=workers,
        resume=resume,
        reuse=None if reuse is None else _path(reuse),
        wait=wait,
    )


def pack_qwen4_df11(model, output, *, manifest_sha256, rans=False):
    """Apply DF11 to BF16 and optional rANS to other streams. Verify all files."""
    from scripts import qwen4_source_df11 as archive
    from scripts import qwen4_source_train as tr

    dest = _path(output)
    pin = archive.pack(_path(model), manifest_sha256, dest, rans=rans)
    path = dest / "receipt.json"
    if tr.sha(path) != pin:
        raise ValueError("DFloat11 receipt changed")
    return {**tr._read(path), "receipt_sha256": pin}


def recover_qwen4_source(
    cache,
    metadata,
    records,
    base,
    output,
    *,
    ple_sha256,
    manifest_sha256,
    fit_windows=22,
    fit_slots=64,
    steps=None,
    batch_size=4,
    refinement_rounds=0,
    refinement_moves=8,
    allocation=None,
    allocation_sha256=None,
    resume=False,
):
    """Calibrate a pinned direct model using the sparse 72-window diagnostic cache.

    With steps=None the original packed codes are held fixed. An integer refits
    from the BF16 teacher before jointly calibrating the routed outputs.
    """
    from scripts import qwen4_source_recover as runner

    return runner.recover(
        _path(cache),
        _path(metadata),
        _path(records),
        ple_sha256,
        _path(base),
        manifest_sha256,
        _path(output),
        fit_windows=fit_windows,
        fit_slots=fit_slots,
        steps=steps,
        batch_size=batch_size,
        refinement_rounds=refinement_rounds,
        refinement_moves=refinement_moves,
        allocation=allocation,
        allocation_sha256=allocation_sha256,
        resume=resume,
    )


def review_qwen4_gain_search(summary, *, sha256):
    """Return only reproducible development scores, the selection and the next batch."""
    from scripts import qwen4_gain_search as gains

    data = gains.read_selection(_path(summary), sha256)
    scores = data["scores"]
    grid = gains.pool()
    pending = gains.next_batch(data)
    selected = data["selected"]
    return {
        "search_sha256": sha256,
        "base": data["base"],
        "recovery": data["recovery"],
        "split": data["split"],
        "proxy": True,
        "observed": len(scores),
        "pooled_batches": len(data.get("followups", [])),
        "selected": selected,
        "profile": list(grid[selected]),
        "leaders": data["leaders"],
        "ppl": {k: v["ppl"] for k, v in scores.items()},
        "next_experiments": [{"id": k, "profile": list(grid[k])} for k in pending],
        "quality_passed": None,
        "promoted": False,
    }


def export_qwen4_gain_profile(base, recovery, output, *, summary, sha256):
    """Fold a frozen search winner into the pinned original model once."""
    from scripts import qwen4_gain_export, qwen4_gain_search

    data = qwen4_gain_search.read_selection(_path(summary), sha256)
    return qwen4_gain_export.export(
        _path(base),
        data["base"],
        _path(recovery),
        data["recovery"],
        qwen4_gain_search.pool()[data["selected"]],
        _path(output),
        selection=(_path(summary), sha256),
    )


def review_qwen4_interventions(summary, *, sha256):
    """Recompute paired development effects and return a bounded agent brief.

    Only the direct model, gains and sparse table interventions can enter
    the proposed comparison. BF16 substitutions diagnose sensitivity and
    cannot compete as deployable packages. Paired differences are the combined
    arm minus each named reference. A win means lower NLL on that document.
    """
    import json
    import math
    import re

    import torch

    from scripts import qwen4_source_interventions as study
    from scripts import qwen4_source_stream as stream
    from scripts import qwen4_source_train as tr

    path = _path(summary)
    if path.is_symlink() or path.stat().st_size > 2**20:
        raise ValueError("expected a small development summary")
    raw = path.read_bytes()
    if tr.prep._sha(raw) != sha256:
        raise ValueError("wrong intervention summary digest")
    data = json.loads(raw, object_pairs_hook=tr.budgeter.audit_model._unique)
    if not isinstance(data, dict) or data.get("format") != "qwen4-source-interventions-v1":
        raise ValueError("expected a development summary object")
    n, start = data.get("documents"), data.get("start")
    if (
        data.get("split") != "development"
        or data.get("source_sha256") != tr.SOURCE
        or data.get("dev_sha256") != stream.RECORDS
        or data.get("quality_passed", False) is not None
        or data.get("promoted") is not False
        or type(start) is not int
        or type(n) is not int
        or n < 2
        or start < 16
        or start + n > 64
        or type(data.get("scored_tokens")) is not int
        or data.get("scored_tokens") != n * 127
    ):
        raise ValueError("expected a disjoint Qwen4 development comparison")
    pins = ("manifest_sha256", "ple_sha256", "probe_sha256", "recovered_sha256")
    if "staging_pin" in data:
        pins += ("staging_pin",)
    for key in pins:
        if not isinstance(data.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", data[key]):
            raise ValueError(f"invalid or missing intervention pin {key}")
    if data["manifest_sha256"] == data["recovered_sha256"]:
        raise ValueError("expected distinct direct and recovered manifests")
    arms = study._arms(True, True)
    if not isinstance(data.get("arms"), dict) or set(data["arms"]) != set(arms):
        raise ValueError("expected the complete 12-arm study")
    scores, routes = {}, {}

    def vector(name, key, length, limit):
        arm = data["arms"][name]
        x = arm.get(key) if isinstance(arm, dict) else None
        if (
            not isinstance(x, list)
            or len(x) != length
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= limit
                for v in x
            )
        ):
            raise ValueError("invalid development measurements")
        return x

    for name in arms:
        scores[name] = list(
            zip(
                vector(name, "per_document_nll", n, 100),
                vector(name, "per_document_teacher_kl", n, 100),
                vector(name, "per_document_top1_agreement", n, 1),
                strict=True,
            )
        )
        routes[name] = vector(name, "top8_by_layer", 40, 1)
    if any(kl != 0 or top1 != 1 for _, kl, top1 in scores["bf16"]) or any(
        overlap != 1 for overlap in routes["bf16"]
    ):
        raise ValueError("invalid BF16 teacher self-comparison")
    computed = study._summarise(scores, routes)
    for key, value in computed.items():
        if data.get(key) != value:
            raise ValueError("inconsistent development summary")
    combined = "recovered_trellis_refined"
    choices = ["direct", "direct_trellis", "direct_trellis_refined", "recovered", combined]
    order = sorted(choices, key=lambda name: computed["arms"][name]["nll"])
    # A favourable interaction can coexist with worse absolute loss. Test the
    # combined arm directly against each alternative on matching documents.
    comparisons = {}
    for name in choices:
        if name == combined:
            continue
        delta = torch.tensor(
            [a[0] - b[0] for a, b in zip(scores[combined], scores[name], strict=True)],
            dtype=torch.float64,
        )
        paired = study._effect(delta)
        comparisons[name] = {
            "delta_nll": paired["mean"],
            "delta_nll_ci95": paired["ci95"],
            "ppl_change_percent": 100 * math.expm1(paired["mean"]),
            "ppl_change_percent_ci95": [100 * math.expm1(x) for x in paired["ci95"]],
            "wins": int((delta < 0).sum()),
            "losses": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
        }
    effect = computed["pairwise_nll"]["recovery_x_trellis_refined"]
    lo, hi = effect["ci95"]
    largest = max(computed["shapley_nll"], key=lambda k: computed["shapley_nll"][k]["mean"])
    return {
        "format": "qwen4-source-combination-review-v1",
        "summary_sha256": sha256,
        **{k: data[k] for k in pins},
        "start": start,
        "documents": n,
        "split": "development",
        "highest_loss_contribution": largest,
        "gain_table_interaction_nats": effect["mean"],
        "interaction_ci95": [lo, hi],
        "interaction": "synergistic" if hi < 0 else "antagonistic" if lo > 0 else "inconclusive",
        "combined_arm": combined,
        "paired_document_bootstrap": computed["paired_document_bootstrap"],
        "comparison_direction": (
            "Combined minus reference. Wins count documents with lower combined NLL."
        ),
        "paired_comparisons": comparisons,
        "ranking": [
            {
                "arm": name,
                "sparse_probe": "trellis" in name,
                **{
                    k: computed["arms"][name][k]
                    for k in ("ppl_change_percent", "teacher_kl", "top1_agreement", "top8_overlap")
                },
            }
            for name in order
        ],
        "next_experiments": [
            f"Recheck {order[0]} against {order[1]} on disjoint development documents.",
            f"Vary precision in {largest} while keeping total bytes fixed.",
            "Repack every table shard and measure complete checkpoint bytes before confirmation.",
        ],
        "quality_passed": None,
        "promoted": False,
    }
