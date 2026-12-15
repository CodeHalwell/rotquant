"""Paired task metrics, independent of model runtime. All rates are fractions."""

from __future__ import annotations

import math
import re
from collections import Counter
from statistics import fmean

from .statistics import bootstrap_mean_interval
from .suite_sources import SOURCES


def _normal(value):
    return " ".join(value.casefold().split())


def _anls(text, answer):
    """DocVQA normalised Levenshtein similarity with the 0.5 distance cutoff."""
    text, answer = text.lower().strip(), answer.lower().strip()
    width = max(len(text), len(answer))
    if not width or abs(len(text) - len(answer)) * 2 >= width:
        return 0.0
    prev = list(range(len(answer) + 1))
    for i, x in enumerate(text, 1):
        current = [i]
        for j, y in enumerate(answer, 1):
            current.append(min(current[-1] + 1, prev[j] + 1, prev[j - 1] + int(x != y)))
        prev = current
    return 1 - prev[-1] / width if 2 * prev[-1] < width else 0.0


def _distribution(row, options):
    values = row["probabilities"]
    if (
        not isinstance(values, list)
        or len(values) != len(options)
        or any(
            type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1 for v in values
        )
        or abs(math.fsum(values) - 1) > 1e-5
    ):
        raise ValueError("Invalid decision probabilities")
    total = math.fsum(values)
    return [v / total for v in values]


def _choice(text, options):
    keys = [_normal(word) for word in options]
    if text.isascii() and text.isdigit() and len(text) < 6 and 1 <= int(text) <= len(keys):
        return int(text) - 1
    if keys.count(text) == 1:
        return keys.index(text)
    return -1


def _grade(task, case, row):
    metric = SOURCES[task].metric
    expected = case["answer"]
    options = case.get("options")
    if type(row.get("truncated", False)) is not bool:
        raise ValueError("Invalid truncation flag")
    if metric.startswith("external_"):
        # Code is evaluated only by the caller's existing isolated benchmark runner.
        if type(row.get("passed")) is not bool or not re.fullmatch(
            "[0-9a-f]{64}", row.get("grader_sha256", "")
        ):
            raise ValueError("External grade and pinned grader SHA-256 required")
        return float(row["passed"] and not row.get("truncated")), None, None
    if ("text" in row) == ("probabilities" in row):
        raise ValueError("Provide exactly one prediction type per case")
    if "probabilities" in row:
        if not options or row.get("truncated"):
            raise ValueError("Expected a complete choice probability distribution")
        probs = _distribution(row, options)
        pred = probs.index(max(probs))
        return float(pred == expected), pred, probs
    raw = row["text"]
    if not isinstance(raw, str):
        raise TypeError("Expected a text prediction")
    if row.get("truncated"):
        return 0.0, -1, None
    text = _normal(raw)
    if options:
        pred = _choice(text, options)
        return float(pred == expected), pred, None
    if task in {"gsm8k", "cruxeval_o"}:
        from scripts.public_task_suite import score

        result = score({"benchmark": task, "answer": expected}, raw)
        return float(result["task_success"]), None, None
    gold = expected if isinstance(expected, list) else [expected]
    if metric == "anls":
        return max(_anls(raw, x) for x in gold), None, None
    if task == "math500":
        # Exact LaTeX comparison, preserving case and significant punctuation.
        return float(raw.strip() == expected.strip()), None, None
    return float(text in {_normal(x) for x in gold}), None, None


def _macro_f1(labels, preds):
    gold = Counter(labels)
    generated = Counter(preds)
    tp = Counter(y for y, p in zip(labels, preds) if y == p)
    classes = (set(gold) | set(generated)) - {-1}
    return fmean(2 * tp[y] / (gold[y] + generated[y]) for y in classes)


def _calibration(labels, probs):
    errors, brier = [0.0] * 10, []
    for y, p in zip(labels, probs):
        confidence = max(p)
        correct = p.index(confidence) == y
        errors[min(9, int(confidence * 10))] += confidence - float(correct)
        brier.append(math.fsum((q - (j == y)) ** 2 for j, q in enumerate(p)))
    return {"ece_10": sum(abs(x) for x in errors) / len(labels), "brier": fmean(brier)}


def compare(task, rows, teacher, candidate):
    """Use every frozen case exactly once. Do not average unrelated benchmarks."""
    metric = SOURCES[task].metric
    report = {"metric": metric, "count": len(rows)}
    if metric.startswith("external_"):
        graders = {
            group[r["id"]].get("grader_sha256") for group in (teacher, candidate) for r in rows
        }
        if len(graders) != 1:
            raise ValueError("Expected the same external grader for both models")
        report["grader_sha256"] = next(iter(graders))
    scores, choices, distributions = [], [], []
    for arm, items in (("teacher", teacher), ("candidate", candidate)):
        graded = [_grade(task, r, items[r["id"]]) for r in rows]
        values, preds, probs = zip(*graded)
        scores.append(values)
        choices.append(preds)
        distributions.append(probs)
        report[arm] = {
            "score": fmean(values),
            "truncated": sum(bool(items[r["id"]].get("truncated")) for r in rows),
        }
        if metric == "intent":
            labels = [r["answer"] for r in rows]
            report[arm].update(macro_f1=_macro_f1(labels, preds), observed_classes=len(set(labels)))
        if all(p is not None for p in probs):
            report[arm].update(_calibration([r["answer"] for r in rows], probs))
    deltas = [b - a for a, b in zip(*scores)]
    report.update(
        delta=fmean(deltas),
        delta_ci95=list(bootstrap_mean_interval(deltas)),
        worse_cases=sum(d < 0 for d in deltas),
        better_cases=sum(d > 0 for d in deltas),
    )
    if all("options" in r for r in rows):
        report["top1_agreement"] = fmean(a == b and a != -1 for a, b in zip(*choices))
    typed = [p is not None for arm in distributions for p in arm]
    if all(typed):
        # Exact KL is infinite when the student assigns zero to positive teacher mass.
        infinite = any(p > 0 and q == 0 for a, b in zip(*distributions) for p, q in zip(a, b))
        report["infinite_kl"] = infinite
        report["teacher_kl_nats"] = (
            None
            if infinite
            else max(
                0.0,
                fmean(
                    math.fsum(p * (math.log(p) - math.log(q)) for p, q in zip(a, b) if p > 0)
                    for a, b in zip(*distributions)
                ),
            )
        )
    elif any(typed):
        raise ValueError("Cannot mix typed and text predictions in a task")
    return report
