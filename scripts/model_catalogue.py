"""Build a new offline catalogue from release receipts, optimisation studies and reports."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from scripts.qwen4_chat import RELEASES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research/results"
TIERS = ("RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ8")
QWEN = "Qwen/Qwen4-35B-A3B"
QWEN_SOURCE = "5754d54108838c66e904365697f25be902e804ec4d08b5725efd4df336cfe4cc"
SOURCE_BYTES = 111_036_131_864
WEIGHTS = 55_518_065_792
HISTORY = {
    "12gb": (
        "qwen4_blind_2026_12_14.json",
        "7556144ac9bd9605567743300a150984e1c0cceee9f3d7982580261225bda830",
    ),
    "15gb": (
        "qwen4_14998_report_2026_12_14.json",
        "b8a9f65a1636e18bec5d65d01c84e3d3610f54a7b015a418acc64d07b837a153",
    ),
}


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _read(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and expected != digest:
        raise ValueError(f"Changed receipt {path.name}")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    return data, digest


def _number(value, *, positive=False):
    valid = type(value) in (int, float) and math.isfinite(value)
    return valid and (not positive or value > 0)


def _count(value):
    return type(value) is int and value > 0


def _pct(value):
    if value is not None and not _number(value):
        raise ValueError("Invalid percent")
    return None if value is None else value / 100


def _row(model, tier, size, increase, *, status, cohort=None, **fields):
    if not isinstance(model, str) or not model.strip() or (tier is not None and tier not in TIERS):
        raise ValueError("Expected a model and valid RQ tier")
    if size is not None and not _count(size):
        raise ValueError("Expected positive integer package bytes")
    if increase is not None and (not _number(increase) or increase <= -1):
        raise ValueError("Invalid perplexity change")
    for key in ("upper_95", "top1", "kl"):
        if fields.get(key) is not None and not _number(fields[key]):
            raise ValueError(f"Invalid {key}")
    if fields.get("top1") is not None and not 0 <= fields["top1"] <= 1:
        raise ValueError("Invalid agreement fraction")
    if fields.get("kl") is not None and fields["kl"] < 0:
        raise ValueError("Negative KL")
    if os.path.isabs(model):
        model = Path(model).name
    row = dict(
        model=model,
        tier=tier,
        artifact_bytes=size,
        increase=increase,
        status=status,
        cohort=cohort,
        frontier=None,
        **fields,
    )
    if size and _count(row.get("parameters")):
        row["effective_bpw"] = size * 8 / row["parameters"]
    if size and _count(row.get("source_bytes")):
        row["compression_ratio"] = row["source_bytes"] / size
    return row


def _qwen(manifest, size, increase, tier=None, **fields):
    release = next((k for k, v in RELEASES.items() if v.manifest == manifest), None)
    if release:
        if size != {"12gb": 11_994_454_509, "15gb": 14_998_010_288}[release]:
            raise ValueError("Released size differs from its manifest")
        pin = RELEASES[release]
        fields.update(
            download=f"https://huggingface.co/{pin.repo}/tree/{pin.revision}",
            calibration=(
                "Router and expert scaling, English frequency prior, PLE adjustment and confidence head"
                if release == "12gb"
                else "Output multiplier 0.960709 folded into Q4_K scales"
            ),
            method="qwen4_blind.md" if release == "12gb" else "qwen4_14998_report.md",
        )
    return _row(
        QWEN,
        tier,
        size,
        increase,
        parameters=WEIGHTS,
        source_bytes=SOURCE_BYTES,
        manifest_sha256=manifest,
        scope="text including n-grams",
        **fields,
    )


def _historical(which, data):
    if which == "12gb":
        final = data["splits"]["final"]
        measurement = final["receipts"]["t4"]
        digest = measurement["manifest_sha256"]
        size = measurement["artifact_bytes"]
        q = final["comparisons"]["t4_vs_original"]
        ci = q["paired_bootstrap"]["ppl_change_percent_ci95"]
        increase = q["ppl_change_percent"]
        teacher, candidate = q["teacher_ppl"], q["ppl"]
        device = measurement["device"]
        peak = measurement["peak_allocated_bytes"]
    else:
        digest = data["manifest_sha256"]
        size = data["complete_text"]["deployed_bytes"]
        q = data["confirmation"]
        ci = q["paired_95_percent_interval_pct"]
        increase = q["change_percent"]
        teacher, candidate = q["original_ppl"], q["hybrid_ppl"]
        device, peak = "Apple Silicon · Metal", None
    if digest != RELEASES[which].manifest:
        raise ValueError("Unrecognised historical checkpoint")
    return _qwen(
        digest,
        size,
        _pct(increase),
        status="historical",
        device=device,
        eval_peak_bytes=peak,
        teacher_ppl=teacher,
        ppl=candidate,
        interval_95=list(map(_pct, ci)),
        documents=q["documents"],
        tokens=q["targets"],
    )


def _fresh(receipt, n):
    return (
        receipt.get("fresh") is True
        and receipt.get("status") == "fresh"
        and receipt.get("overlap_count") == 0
        and receipt.get("documents") == n
        and _sha(receipt.get("digest"))
    )


def _within(increase, upper, limit):
    return (
        all(_number(x) for x in (increase, upper, limit))
        and upper > -1
        and max(increase, upper) < limit
    )


def _fidelity(report, tier):
    candidate, teacher, q = (report[k] for k in ("candidate", "original", "quality"))
    docs, tokens = q["documents"], q["targets"]
    change, upper = _pct(q["ppl_change_percent"]), _pct(q.get("one_sided_upper_95_percent"))
    manifest = candidate["manifest_sha256"]
    lock = report.get("lock_sha256")
    confirmed = (
        docs == 512
        and tokens == teacher.get("targets") == docs * 127
        and all(_fresh(report.get(key, {}), docs) for key in ("reservation", "holdout"))
        and _sha(lock)
        and teacher.get("lock_sha256") == lock
        and _sha(teacher.get("manifest_sha256"))
        and teacher.get("source_sha256") == QWEN_SOURCE
        and report["holdout"].get("run_id") == lock
        and _sha(teacher.get("scores_sha256"))
        and _sha(manifest)
        and _sha(report.get("records_sha256"))
        and candidate.get("kind") in ("hybrid", "hybrid-teacher")
        and _count(candidate.get("artifact_bytes"))
        and candidate["artifact_bytes"] <= 15_000_000_000
        and q.get("paired_bootstrap", {}).get("unit") == "document"
        and q.get("paired_bootstrap", {}).get("draws") == 2000
        and _number(q.get("teacher_ppl"), positive=True)
        and _number(q.get("ppl"), positive=True)
        and _number(change)
        and math.isclose(q["ppl"] / q["teacher_ppl"] - 1, change, abs_tol=1e-7)
        and q.get("teacher_top_k") == 64
        and q.get("teacher_topk_tail_kl") is not None
        and q.get("top1_agreement") is not None
        and q.get("confirmed_below_2_percent") is True
        and _within(change, upper, 0.02)
    )
    status = "verified" if confirmed else "unconfirmed"
    controls = {}
    for name in ("uncalibrated", "stock"):
        control = report.get("controls", {}).get(name, {})
        controls[name] = {
            "status": control.get("status", "unknown"),
            "increase": _pct(control.get("quality", {}).get("ppl_change_percent")),
            "candidate_vs_control": _pct(
                control.get("candidate_vs_control", {}).get("ppl_change_percent")
            ),
        }
    return _qwen(
        manifest,
        candidate["artifact_bytes"],
        change,
        tier,
        status=status,
        upper_95=upper,
        documents=docs,
        tokens=tokens,
        teacher_ppl=q["teacher_ppl"],
        ppl=q["ppl"],
        top1=q.get("top1_agreement"),
        kl=q.get("teacher_topk_tail_kl"),
        kl_kind="Teacher top 64 plus pooled tail",
        controls=controls,
        records_sha256=report.get("records_sha256"),
        lock_sha256=lock,
        source_hash=teacher.get("source_sha256"),
        holdout_sha256=report.get("holdout", {}).get("digest"),
        device=teacher.get("device") if candidate["kind"] == "hybrid-teacher" else "Metal",
        eval_peak_bytes=report.get("candidate_timing", {}).get("peak_allocated_bytes"),
        scored_targets_per_second=report.get("candidate_timing", {}).get(
            "scored_targets_per_second"
        ),
    )


def _generic(report, tier):
    q, fidelity = report.get("paired_quality", {}), report.get("fidelity", {})
    export = report.get("export", {})
    size, manifest = export.get("artifact_bytes"), export.get("manifest_sha256")
    settings = report.get("settings", {})
    tokens, docs = q.get("tokens"), q.get("documents")
    holdout = report.get("holdout", {})
    delta, upper = q.get("increase"), q.get("upper_95")
    limit = settings.get("max_ppl_increase")
    held = [report.get("held_out", {}).get(k, {}) for k in ("test", "long_test")]
    verified = (
        report.get("evaluation_protocol") == "rotquant-confirmation-v1"
        and report.get("qualified") is True
        and report.get("status") == "passed"
        and report.get("smoke") is False
        and report.get("rejected") == []
        and _sha(manifest)
        and _sha(report.get("source_hash"))
        and _count(size)
        and (settings.get("max_bytes") is None or size <= settings["max_bytes"])
        and _count(docs)
        and docs >= 2
        and _fresh(holdout, docs)
        and _count(tokens)
        and tokens == fidelity.get("tokens")
        and q.get("method")
        == ("paired_document_t" if docs < 30 else "paired_document_bootstrap_2000_seed17")
        and all(_count(h.get("tokens")) for h in held)
        and sum(h.get("tokens", 0) for h in held) == tokens
        and q.get("passed") is True
        and _within(delta, upper, limit)
        and _within(delta, upper, 0.02)
        and all(
            h.get("passed") is True
            and _number(h.get("increase"))
            and h["increase"] < min(limit, 0.02)
            for h in held
        )
        and report.get("cache_fidelity", {}).get("passed") is True
        and fidelity.get("mean_teacher_kl") is not None
        and fidelity.get("top1_agreement") is not None
        and (
            settings.get("max_teacher_kl") is None
            or fidelity["mean_teacher_kl"] <= settings["max_teacher_kl"]
        )
        and (
            settings.get("min_top1_agreement") is None
            or fidelity["top1_agreement"] >= settings["min_top1_agreement"]
        )
    )
    env = report.get("environment", {})
    return _row(
        report["model"],
        tier,
        size,
        delta,
        status="verified" if verified else "unconfirmed",
        run_status=report.get("status"),
        manifest_sha256=manifest,
        parameters=report.get("parameters"),
        source_hash=report.get("source_hash"),
        selection_id=report.get("selection_id"),
        top1=fidelity.get("top1_agreement"),
        kl=fidelity.get("mean_teacher_kl"),
        kl_kind=fidelity.get("distribution"),
        upper_95=upper,
        confidence_method=q.get("method"),
        documents=docs,
        tokens=tokens,
        device=env.get("gpu") or env.get("device"),
        holdout_sha256=holdout.get("digest"),
        cache_policy=report.get("cache_plan", {}).get("policy"),
        projected_serving_bytes=report.get("estimated_serving_bytes"),
    )


def _special(report, tier):
    q, overlay = report["quality"], report["overlay"]
    if report.get("status") != "development_only" or not _count(overlay["bytes"]):
        raise ValueError("Expected completed development overlay")
    return _row(
        report["model"],
        tier,
        None,
        q.get("ppl_increase"),
        status="development",
        overlay_bytes=overlay["bytes"],
        estimate_bytes=overlay.get("estimated_payload_bytes"),
        requires_source=True,
        top1=q.get("top1_agreement"),
        bits=report["recipe"]["bits"],
        core_bits=report["recipe"].get("core_bits"),
        teacher_ppl=q.get("teacher_prompt_ppl"),
        ppl=q.get("prompt_ppl"),
        prompts_sha256=report.get("prompts_sha256"),
        overlay_sha256=overlay.get("manifest_sha256"),
        device=report.get("runtime", {}).get("gpu") or report.get("runtime", {}).get("device"),
        kl=q.get("decision_kl", q.get("teacher_top64_tail_kl")),
        kl_kind="Decision probabilities"
        if "decision_kl" in q
        else "Teacher top 64 plus pooled tail",
        tokens=q.get("tokens"),
        decisions=q.get("decisions"),
        revision=report.get("revision"),
    )


def _report(path, tier):
    obj, digest = _read(path)
    summary = None
    if "report" in obj and ("plan_report" in obj or "report_sha256" in obj):
        summary = obj
        path = path.parent / obj["report"]
        obj, digest = _read(path, obj.get("report_sha256"))
    if {"original", "candidate", "quality", "holdout"} <= obj.keys():
        row = _fidelity(obj, tier)
    elif tier is None:
        raise ValueError("Supply an explicit RQ tier")
    elif obj.get("format") == "rotquant-special-result-v1":
        row = _special(obj, tier)
    elif obj.get("protocol") == "rotquant-compress-v1":
        row = _generic(obj, tier)
        if summary:
            row["recipe_sha256"] = summary.get("recipe_sha256")
            if summary.get("qualified") is not True:
                row["status"] = "unconfirmed"
            if (
                summary.get("manifest_sha256", row["manifest_sha256"]) != row["manifest_sha256"]
                or summary.get("bytes", row["artifact_bytes"]) != row["artifact_bytes"]
            ):
                raise ValueError("Summary and export differ")
    else:
        raise ValueError(f"Unknown result format in {path.name}")
    return row, path, digest


def _inside(path, relative):
    child = (path.parent / relative).resolve()
    if not child.is_relative_to(path.parent.resolve()):
        raise ValueError("Receipt outside study")
    return child


def _development(path, obj, trial, digest):
    if trial.get("tier") not in TIERS:
        raise ValueError("Invalid study tier")
    report = {}
    receipt, sha = path, digest
    successful = trial.get("status") == "development_only"
    if trial.get("report"):
        receipt = _inside(path, trial["report"])
        report, sha = _read(receipt, trial.get("report_sha256"))
        if successful:
            split = report["dataset"]["splits"]
            selected = report["selection"]
            if (
                report.get("status") != trial["status"]
                or report.get("model") != obj["model"]
                or report["source_hash"] != obj["source_hash"]
                or split["selection"]["digest"] != obj["selection_digest"]
                or split["calibration"]["digest"] != obj["calibration_digest"]
                or report["export"]["artifact_bytes"] != trial.get("bytes")
                or report["selection_id"] != trial.get("selection_id")
                or selected["increase"] != trial.get("increase")
                or selected["selection"]["tokens"] != trial.get("tokens")
            ):
                raise ValueError("Development report differs from study")
    row = _row(
        obj["model"],
        trial["tier"],
        trial.get("bytes"),
        trial.get("increase"),
        status="development" if successful else "excluded",
        cohort=digest,
        tokens=trial.get("tokens"),
        estimate_bytes=trial.get("estimated_bytes"),
        run_status=trial.get("status"),
        recipe=trial.get("recipe"),
        selection_id=trial.get("selection_id"),
        trial=trial.get("number"),
        selection_digest=obj.get("selection_digest"),
        calibration_digest=obj.get("calibration_digest"),
        recipe_sha256=trial.get("recipe_sha256", obj.get("recipe_sha256")),
        source_hash=obj.get("source_hash"),
        parameters=report.get("parameters"),
        teacher_ppl=report.get("baseline", {}).get("selection", {}).get("ppl"),
        ppl=report.get("selection", {}).get("selection", {}).get("ppl"),
        manifest_sha256=report.get("export", {}).get("manifest_sha256"),
    )
    return row, receipt, sha


def _study(path):
    obj, digest = _read(path)
    if obj.get("format") != "rotquant-study-v1":
        raise ValueError("Expected a rotquant-study-v1 receipt")
    for trial in obj["trials"]:
        yield _development(path, obj, trial, digest)
    for item in obj.get("confirmations", []):
        report = _inside(path, item["report"])
        row, source, sha = _report(report, item["tier"])
        model = Path(obj["model"]).name if os.path.isabs(obj["model"]) else obj["model"]
        if (
            row["model"] != model
            or (row.get("source_hash") or row["status"] == "verified")
            and row.get("source_hash") != obj.get("source_hash")
        ):
            raise ValueError("Confirmation differs from study source")
        if item.get("report_sha256", sha) != sha or source != report:
            raise ValueError("Changed confirmation report")
        if "number" in item:
            number = item["number"]
            if type(number) is not int or not 0 <= number < len(obj["trials"]):
                raise ValueError("Missing finalist")
            trial = obj["trials"][number]
            if (
                item["tier"] != trial["tier"]
                or row["status"] == "verified"
                and (
                    item.get("qualified") is not True
                    or not _sha(trial.get("selection_id"))
                    or row["selection_id"] != trial["selection_id"]
                    or row["artifact_bytes"] != trial["bytes"]
                )
            ):
                raise ValueError("Changed selection at confirmation")
            row.update(trial=number, recipe_sha256=obj.get("recipe_sha256"))
        yield row, source, sha


def _frontiers(rows):
    """Only rank comparable, measured development exports within a study."""
    groups = defaultdict(list)
    for row in rows:
        if (
            row["cohort"]
            and row["run_status"] == "development_only"
            and row["artifact_bytes"]
            and row["increase"] is not None
            and _sha(row.get("source_hash"))
            and _sha(row.get("selection_digest"))
            and _count(row.get("tokens"))
        ):
            groups[(row["cohort"], row["tokens"])].append(row)
    for group in groups.values():
        if len(group) < 2:
            continue
        best = math.inf
        seen = {}
        for row in sorted(group, key=lambda r: (r["artifact_bytes"], r["increase"])):
            point = row["artifact_bytes"], row["increase"]
            if point in seen:
                row["duplicate_of"] = seen[point]
                continue
            seen[point] = row["id"]
            row["frontier"] = row["increase"] < best
            best = min(best, row["increase"])


def _text(value):
    value = html.escape(" ".join(str(value).split()))
    return re.sub(r"([\\|`*_{}\[\]()!#~])", lambda m: f"&#{ord(m[1])};", value)


def _link(path, directory):
    if not directory.is_relative_to(ROOT):
        return "https://github.com/CodeHalwell/rotquant/blob/main/" + quote(
            str(path.relative_to(ROOT))
        )
    return quote(os.path.relpath(path, directory))


def _fmt(value, spec="+.3%"):
    return "—" if value is None else format(value, spec)


def _interval(row):
    if row.get("interval_95"):
        return " to ".join(map(_fmt, row["interval_95"]))
    return "≤ " + _fmt(row["upper_95"]) if row.get("upper_95") is not None else "—"


def _card(row, folder):
    lines = [
        f"# {_text(row['model'])} · {_text(row['tier'] or 'Hybrid')} · {row['id']}",
        "",
        f"[Catalogue](../README.md) · **{row['status']}**",
        "",
    ]
    if row.get("download"):
        method = _link(ROOT / "docs" / row["method"], folder)
        guide = _link(ROOT / "docs/qwen4_quickstart.md", folder)
        lines.extend(
            [
                f"[Pinned release]({row['download']}) · [Method]({method}) · [Run on Apple Silicon]({guide})",
                "",
                (
                    f"{row['calibration']}. The complete text package includes all experts and n-gram rows. "
                    "Use the custom Metal runtime on Apple Silicon. Leave room for macOS, compute buffers and KV cache. "
                    "Minimum serving RAM is unknown."
                ),
                "",
            ]
        )
    if row.get("requires_source"):
        lines.extend(
            [
                "This expert overlay requires the source model. The payload estimate excludes runtime memory.",
                "",
            ]
        )
    lines.extend(
        [
            "| Measurement | Value |",
            "|---|---:|",
            f"| Complete bytes | {_fmt(row['artifact_bytes'], ',d')} |",
            f"| PPL change | {_fmt(row['increase'])} |",
            f"| {'Paired 95% interval' if row.get('interval_95') else 'One-sided 95% upper bound'} | {_interval(row)} |",
        ]
    )
    for key, title, spec in (
        ("parameters", "Source parameters", ",d"),
        ("source_bytes", "Source tensor bytes", ",d"),
        ("effective_bpw", "Effective bits per source parameter", ".4f"),
        ("compression_ratio", "Compression factor", ".3f"),
        ("overlay_bytes", "Overlay bytes only", ",d"),
        ("estimate_bytes", "Estimated payload bytes", ",d"),
        ("bits", "Expert bit setting", "d"),
        ("core_bits", "Core bit setting", "d"),
        ("teacher_ppl", "Teacher PPL", ".6f"),
        ("ppl", "Candidate PPL", ".6f"),
        ("documents", "Documents", ",d"),
        ("tokens", "Scored targets", ",d"),
        ("decisions", "Decisions", ",d"),
        ("kl", "KL (nats)", ".6f"),
        ("top1", "Top-1 agreement", ".3%"),
        ("eval_peak_bytes", "Evaluation peak allocated bytes", ",d"),
        ("projected_serving_bytes", "Projected serving bytes", ",d"),
        ("scored_targets_per_second", "Evaluation targets/s", ".2f"),
    ):
        if row.get(key) is not None:
            lines.append(f"| {title} | {_fmt(row[key], spec)} |")
    for key, title in (
        ("device", "Evaluation device"),
        ("kl_kind", "KL distribution"),
        ("run_status", "Original status"),
        ("trial", "Study trial"),
        ("duplicate_of", "Same point as card"),
        ("confidence_method", "Confidence method"),
        ("cache_policy", "Cache policy"),
    ):
        if row.get(key) is not None:
            lines.append(f"| {title} | {_text(row[key])} |")
    if row.get("controls"):
        lines.extend(
            [
                "",
                "| Control | Status | Control vs teacher | Candidate vs control |",
                "|---|---|---:|---:|",
            ]
        )
        for name, control in row["controls"].items():
            lines.append(
                f"| {name} | {_text(control['status'])} | {_fmt(control['increase'])} | {_fmt(control['candidate_vs_control'])} |"
            )
    lines.extend(["", "## Evidence", ""])
    receipt = row["receipt"]
    label = _text(receipt["name"])
    if receipt.get("path"):
        label = f"[{label}]({_link(ROOT / receipt['path'], folder)})"
    lines.extend([f"{label} · SHA-256 `{receipt['sha256']}`", ""])
    for key in (
        "manifest_sha256",
        "source_hash",
        "overlay_sha256",
        "recipe_sha256",
        "selection_digest",
        "calibration_digest",
        "selection_id",
        "records_sha256",
        "lock_sha256",
        "holdout_sha256",
        "prompts_sha256",
    ):
        if _sha(row.get(key)):
            lines.append(f"- {key} · `{row[key]}`")
    return "\n".join(lines) + "\n"


def _index(rows):
    lines = [
        "# RotQuant model catalogue",
        "",
        "[Machine-readable manifest](manifest.json) · [Individual measurements](cards/)",
        "",
        "| Card | Model | Tier | Evidence | GB | Effective bits/weight | PPL change | 95% interval or upper bound | Frontier |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        size = _fmt(r["artifact_bytes"] / 1e9 if r["artifact_bytes"] else None, ".6f")
        rank = {True: "Yes", False: "Dominated", None: "—"}[r["frontier"]]
        lines.append(
            f"| [{r['id']}]({r['card']}) | {_text(r['model'])} | {r['tier'] or '—'} | {r['status']} | {size} | {_fmt(r.get('effective_bpw'), '.3f')} | {_fmt(r['increase'])} | {_interval(r)} | {rank} |"
        )
    lines.extend(
        [
            "",
            "![Complete model size and relative perplexity change. Point numbers match the table.](frontier.svg)",
            "",
            (
                "Lower values are better on both axes. Decimal GB counts complete exports. "
                "Effective bits divide all package bits by all source parameters in scope. "
                "RQ labels describe recipe tiers. Missing values and incomparable trials use an em dash."
            ),
            "",
            (
                "Only trials with matching source, selection windows and target counts within one development study enter a frontier. "
                "Each verified row passed its own fresh confirmation with a one-sided 95% upper bound below +2%. "
                "Evaluation speed and memory describe the scoring workload."
            ),
            "",
        ]
    )
    if any(row["status"] == "historical" for row in rows):
        lines.extend(
            [
                (
                    "The historical Qwen4 results use separate English C4 samples and two-sided intervals. "
                    "The 12 GB interval crosses +2%. The 15 GB point estimate is lower than the teacher’s PPL, "
                    "and its interval includes zero. Neither historical score establishes a head-to-head win."
                ),
                "",
            ]
        )
    return "\n".join(lines)


def _plot(rows):
    points = [
        r
        for r in rows
        if r["status"] != "excluded" and r["artifact_bytes"] and r["increase"] is not None
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" viewBox="0 0 780 356">',
        '<title id="t">Complete package size and perplexity change</title>',
        '<desc id="d">Point labels correspond to card numbers in the adjacent table. Each point uses its own baseline. The dashed line marks +2%.</desc>',
        '<rect width="780" height="356" rx="12" fill="#f5f7fb"/>',
        '<g fill="#182b43" font-family="sans-serif" font-size="14">',
        '<text x="22" y="26">PPL change (%)</text>',
        '<text x="408" y="339" text-anchor="middle">Complete package (GB)</text>',
        '<text x="720" y="26" text-anchor="end" fill="#a44420">Dashed line · +2% limit</text>',
    ]
    xmax = max([1e-9] + [r["artifact_bytes"] / 1e9 for r in points]) * 1.08
    changes = [r["increase"] * 100 for r in points]
    changes.extend(v * 100 for r in points for v in r.get("interval_95", []))
    changes.extend(r["upper_95"] * 100 for r in points if r.get("upper_95") is not None)
    low, high = min([0, *changes]), max([2, *changes])

    def y(percent):
        return 270 - 208 * (percent - low) / (high - low)

    for i in range(5):
        x = 80 + 160 * i
        svg.append(f'<text x="{x}" y="310" text-anchor="middle">{i * xmax / 4:.3g}</text>')
    for value in sorted({low, 0, 2, high}):
        if value not in (0, 2) and min(abs(y(value) - y(q)) for q in (0, 2)) < 16:
            continue
        color = "#a44420" if value == 2 else "#a2adbd"
        dash = ' stroke-dasharray="6,5"' if value == 2 else ""
        svg.append(f'<text x="69" y="{y(value) + 5:.1f}" text-anchor="end">{value:.3g}</text>')
        svg.append(f'<path d="M80 {y(value):.1f}H720" stroke="{color}"{dash}/>')
    svg.append('<path d="M80 46V290H720" fill="none" stroke="#51647b"/>')
    if not points:
        svg.append(
            '<text x="390" y="170" text-anchor="middle">No complete exports with measured perplexity</text>'
        )
    labels = []
    for r in points:
        x, ypos = 80 + 640 * r["artifact_bytes"] / 1e9 / xmax, y(r["increase"] * 100)
        color = (
            "#05745b"
            if r["frontier"] is True
            else "#32599b"
            if r["frontier"] is None
            else "#7e8790"
        )
        interval = r.get("interval_95")
        if interval or r.get("upper_95") is not None:
            lower, upper = interval or (r["increase"], r["upper_95"])
            bottom, top = y(lower * 100), y(upper * 100)
            svg.append(
                f'<path d="M{x:.2f} {bottom:.2f}V{top:.2f}m-5 0h10M{x - 5:.2f} {bottom:.2f}h10" stroke="{color}" stroke-width="2" fill="none"/>'
            )
        svg.append(
            f'<circle cx="{x:.2f}" cy="{ypos:.2f}" r="6" fill="{color}"><title>Card {r["id"]}, {_fmt(r["increase"])}</title></circle>'
        )
        for offset in range(0, 224, 16):
            label_y = ypos + 5 + offset * (1 if ypos < 160 else -1)
            if 43 < label_y < 289 and all(
                abs(x - u) > 27 or abs(label_y - v) > 15 for u, v in labels
            ):
                labels.append((x, label_y))
                svg.append(
                    f'<text x="{x + 10:.2f}" y="{label_y:.2f}" stroke="#f5f7fb" stroke-width="4" paint-order="stroke">{r["id"]}</text>'
                )
                break
    return "\n".join([*svg, "</g></svg>", ""])


def generate(output, *, studies=(), reports=(), history=True):
    output = Path(output).absolute()
    if output.is_symlink():
        raise ValueError("Refusing output symlink")
    rows = []

    def add(row, path, digest):
        path = path.resolve()
        receipt = {"name": path.name, "sha256": digest}
        if path.is_relative_to(ROOT):
            receipt["path"] = path.relative_to(ROOT).as_posix()
        index = f"{len(rows) + 1:02d}"
        row.update(id=index, card=f"cards/{index}.md", receipt=receipt)
        rows.append(row)

    if history:
        for release, (name, digest) in HISTORY.items():
            path = RESULTS / name
            add(_historical(release, _read(path, digest)[0]), path, digest)
    for study in studies:
        for result in _study(Path(study)):
            add(*result)
    for spec in reports:
        tier, sep, path = str(spec).partition("=")
        add(*_report(Path(path if sep else spec), tier if sep else None))
    if not rows:
        raise ValueError("No measurements provided")
    _frontiers(rows)
    manifest = {"format": "rotquant-catalogue-v1", "tiers": list(TIERS), "rows": rows}
    encoded = json.dumps(manifest, allow_nan=False, sort_keys=True, indent=2) + "\n"
    files = {"README.md": _index(rows), "frontier.svg": _plot(rows)}
    files.update({r["card"]: _card(r, output / "cards") for r in rows})
    output.mkdir(parents=True, exist_ok=False)
    (output / "cards").mkdir()
    for name, content in files.items():
        (output / name).write_text(content, encoding="utf-8")
    (output / "manifest.json").write_text(encoded, encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--no-history", action="store_true", help="Omit pinned historical releases")
    parser.add_argument("--study", action="append", default=[], metavar="STUDY.JSON")
    parser.add_argument("--report", action="append", default=[], metavar="[RQn=]REPORT.JSON")
    args = parser.parse_args(argv)
    try:
        manifest = generate(
            args.output, studies=args.study, reports=args.report, history=not args.no_history
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(manifest['rows'])} measurements to {args.output}")


if __name__ == "__main__":
    main()
