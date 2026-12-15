"""Regression-only precision comparison on the 56 previously scored Qwen4 C4 windows.

Call score(model, records_dir) on the loaded speed model outside timing. The CLI
takes the resulting JSON (or a speed report with a quality field) and checks it
against the original and corrected FP32 receipts, without loading either model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from scripts import qwen4_full_metrics as metrics
from scripts import qwen4_route_report as report
from scripts.audit_qwen4_moe import MODEL, REVISION
from scripts.optimise_qwen4_prefix import write
from scripts.qwen4_route_teacher import records

_REFERENCE = "6b09fd137fd2b56fe371fc5bbae4c818c3a7cec9feddcf93ec0f35854b08d2e4"
_CORRECTED = "2f7e522e8d8de47c842731a144d5af631c7f9af21002986b18528507601f29dd"
_RECORDS = "763de2cc420394fca57ec8246c3954565bcf1041206885613b3f24a98f7bb010"
_SCOPE = (
    "Regression on 56 previously evaluated C4 windows. The historical fresh32 split "
    "has already been inspected. Full-sequence teacher forcing, 127 targets per window."
)


def _hash(t):
    return hashlib.sha256(t.contiguous().numpy()).hexdigest()


def _checked_nll(nll):
    if (
        nll.dtype != torch.float32
        or nll.shape != (56, 127)
        or not torch.isfinite(nll).all()
        or (nll < 0).any()
    ):
        raise ValueError("Expected 56 by 127 finite nonnegative FP32 token losses")
    return nll


def _summary(nll):
    result = {}
    for name, (a, b) in report.SPLITS.items():
        loss = nll[a:b].double().mean().item()
        result[name] = {
            "documents": b - a,
            "targets": nll[a:b].numel(),
            "mean_nll": loss,
            "ppl": math.exp(loss),
        }
    return result


def _receipt(rows, ids, nll, dtype, device):
    return {
        "scope": _SCOPE,
        "model": MODEL,
        "revision": REVISION,
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "records_sha256": _RECORDS,
        "rows": rows,
        "input_ids": ids.tolist(),
        "input_ids_sha256": _hash(ids),
        "nll": nll.tolist(),
        "nll_sha256": _hash(nll),
        "splits": _summary(nll),
    }


@torch.inference_mode()
def score(model, records_dir):
    """Score only the pinned test rows. Each window starts with an empty context."""
    if model.training:
        raise ValueError("Expected an evaluation model")
    _, windows = records(Path(records_dir))
    # Match the serialization used by the teacher's write(reference/records.json).
    raw = (json.dumps(windows, indent=2, allow_nan=False) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != _RECORDS:
        raise ValueError("Unexpected regression records or order")
    head = model.lm_head.weight
    ids = torch.tensor([r["ids"] for r in windows], dtype=torch.long, device="cpu")
    losses = []
    with torch.autocast(head.device.type, enabled=False):
        for i, doc in enumerate(ids.to(head.device), start=1):
            logits, _ = metrics._forward(model, doc)
            loss = F.cross_entropy(logits[:-1], doc[1:], reduction="none")
            losses.append(loss.cpu())
            del logits
            if i % 8 == 0:
                print("quality windows", i, "of", len(ids), flush=True)
    nll = _checked_nll(torch.stack(losses))
    return _receipt([r["row"] for r in windows], ids, nll, head.dtype, head.device)


def _saved(path, digest, ids):
    report._verify(path, digest)
    # Avoid loading the separate multi-layer dispatch arrays for a loss check.
    with safe_open(path, framework="pt", device="cpu") as data:
        tokens = data.get_tensor("input_ids")
        if tokens.dtype != torch.long or not torch.equal(tokens, ids):
            raise ValueError(f"Mismatched token IDs in {path}")
        return _checked_nll(data.get_tensor("nll"))


def _prior(prior):
    ref, fixed = prior / "reference", prior / "measure-corrected"
    report._verify(ref / "reference.json", _REFERENCE)
    report._verify(fixed / "report.json", _CORRECTED)
    teacher = json.loads((ref / "reference.json").read_bytes())
    corrected = json.loads((fixed / "report.json").read_bytes())
    if (
        teacher["records_sha256"] != _RECORDS
        or corrected["records_sha256"] != _RECORDS
        or teacher["source_sha256"] != report.previous.SOURCE
        or corrected["source_sha256"] != report.previous.SOURCE
        or corrected["teacher_sha256"] != teacher["scores_sha256"]
    ):
        raise ValueError("Different teacher, source or records")
    rows, ids = report._windows(ref / "records.json", _RECORDS)
    original = _saved(ref / "reference.safetensors", teacher["scores_sha256"], ids)
    corrected_nll = _saved(fixed / "scores.safetensors", corrected["scores_sha256"], ids)
    return rows, ids, original, corrected_nll, corrected["manifest_sha256"]


def _candidate(result, rows, ids):
    if (
        result["model"] != MODEL
        or result["revision"] != REVISION
        or result["records_sha256"] != _RECORDS
        or result["rows"] != rows
        or result["input_ids"] != ids.tolist()
        or result["input_ids_sha256"] != _hash(ids)
    ):
        raise ValueError("Candidate model, rows or token IDs differ")
    nll = _checked_nll(torch.tensor(result["nll"], dtype=torch.float32, device="cpu"))
    if result["nll_sha256"] != _hash(nll) or not report.previous._matches(
        result["splits"], _summary(nll)
    ):
        raise ValueError("Candidate NLL digest or summaries differ")
    return nll


def compare(prior, candidate):
    """Pair every loss with each FP32 baseline, preserving original split boundaries."""
    rows, ids, teacher, corrected, manifest = _prior(Path(prior))
    raw = Path(candidate).read_bytes()
    run = json.loads(raw)
    result = run.get("quality", run)
    actual = _candidate(result, rows, ids)
    splits = {}
    for key, (a, b) in report.SPLITS.items():
        splits[key] = {
            "rows": rows[a:b],
            "vs_original": metrics._paired(teacher[a:b], actual[a:b]),
            "vs_corrected": metrics._paired(corrected[a:b], actual[a:b]),
        }
    return {
        "scope": _SCOPE,
        "direction": "Each percent change uses the named FP32 reference as denominator.",
        "original_report_sha256": _REFERENCE,
        "corrected_report_sha256": _CORRECTED,
        "corrected_manifest_sha256": manifest,
        "candidate_sha256": hashlib.sha256(raw).hexdigest(),
        "candidate_manifest_sha256": run.get("manifest_sha256"),
        "candidate_dtype": result["dtype"],
        "candidate_device": result["device"],
        "records_sha256": _RECORDS,
        "splits": splits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("prior", "candidate", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.prior, args.candidate)
    print("comparison", args.output, write(args.output, result), flush=True)


if __name__ == "__main__":
    main()
