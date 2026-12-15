"""Compare frozen Qwen4 trials offline. Only the 32 fresh C4 windows decide quality."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_confirm as confirm
from scripts import qwen4_fresh as fresh
from scripts import qwen4_full_metrics as metrics
from scripts import qwen4_small_compare as previous
from scripts.optimise_qwen4_prefix import sha, write

TRIALS = ("baseline", "routed", "distilled")
LIMIT_BYTES = 18_000_000_000
LIMIT_PERCENT = 2.0
SPLITS = {"old24": (0, 24), "fresh32": (24, 56), "pooled56": (0, 56)}


def _verify(path, digest):
    if path.is_symlink() or not path.is_file() or sha(path) != digest:
        raise ValueError(f"Checksum mismatch for {path}")


def _windows(path, digest):
    _verify(path, digest)
    records = json.loads(path.read_bytes())
    if (
        not isinstance(records, list)
        or len(records) != 56
        or not all(fresh._valid(r) and r["split"] == "test" for r in records)
        or len({r["row"] for r in records}) != 56
        or len({tuple(r["ids"]) for r in records}) != 56
    ):
        raise ValueError("Expected 56 distinct 128-token C4 test records")
    if (
        confirm._digest(records[:8]) != previous.TEST
        or confirm._digest(records[8:24]) != confirm.EXTRA
        or confirm._digest(records[24:]) != fresh.TEST
    ):
        raise ValueError("Wrong windows or order for the original, extra and fresh test splits")
    return [r["row"] for r in records], torch.tensor([r["ids"] for r in records])


def _scores(path, digest, tokens):
    _verify(path, digest)
    data = load_file(path, device="cpu")
    ids, scores = data["ids"], data["scores"]
    shape = (metrics._LAYERS, tokens.numel(), 8)
    if data["input_ids"].dtype != torch.long or not torch.equal(data["input_ids"], tokens):
        raise ValueError(f"Mismatched token IDs in {path}")
    nll = data["nll"]
    if (
        nll.dtype != torch.float32
        or nll.shape != tokens[:, 1:].shape
        or not torch.isfinite(nll).all()
        or (nll < 0).any()
    ):
        raise ValueError(f"Invalid per-target NLL in {path}")
    if (
        ids.shape != shape
        or ids.dtype != torch.long
        or ids.min() < 0
        or ids.max() >= 256
        or (ids.sort(-1).values.diff(dim=-1) == 0).any()
        or scores.shape != shape
        or scores.dtype != torch.float32
        or not torch.isfinite(scores).all()
        or (scores < 0).any()
        or not torch.allclose(scores.sum(-1), torch.ones_like(scores[..., 0]))
        or not torch.equal(scores.amax(-1), scores[..., 0])
    ):
        raise ValueError(f"Invalid top-eight routing in {path}")
    return data


def _trial(folder, tokens, reference):
    path = folder / "report.json"
    report = json.loads(path.read_bytes())
    for key in ("artifact_bytes", "resident_bytes"):
        if type(report[key]) is not int or report[key] <= 0:
            raise ValueError(f"Invalid {key} in {path}")
    if not isinstance(report["manifest_sha256"], str) or not re.fullmatch(
        "[0-9a-f]{64}", report["manifest_sha256"]
    ):
        raise ValueError(f"Invalid manifest hash in {path}")
    manifest = folder / "model/manifest.json"
    if manifest.exists():
        _verify(manifest, report["manifest_sha256"])
    if report.get("records_sha256", reference["records_sha256"]) != reference["records_sha256"]:
        raise ValueError(f"Different records in {path}")
    if report.get("source_sha256", previous.SOURCE) != previous.SOURCE:
        raise ValueError(f"Different Qwen4 text source in {path}")
    for phase in ("prefill", "decode"):
        value = report["timing"][f"median_{phase}_tokens_per_second"]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {phase} timing in {path}")
    info = {
        k: report[k]
        for k in ("artifact_bytes", "resident_bytes", "manifest_sha256", "scores_sha256", "timing")
    }
    info["report_sha256"] = sha(path)
    return info, _scores(folder / "scores.safetensors", report["scores_sha256"], tokens)


def _slice(data, start, end):
    width = data["input_ids"].shape[1]
    return {
        "nll": data["nll"][start:end],
        **{k: data[k][:, start * width : end * width] for k in ("ids", "scores")},
    }


def _drift_summary(source, trial):
    drift = metrics._drift(source, trial)
    del drift["layers"]
    return drift


def _set(rows, reference, models, start, end):
    teacher = _slice(reference, start, end)
    trials = {name: _slice(data, start, end) for name, data in models.items()}
    vs_teacher, routing, pairwise = {}, {}, {}
    for name, trial in trials.items():
        vs_teacher[name] = metrics._paired(teacher["nll"], trial["nll"])
        routing[name] = metrics._drift(teacher, trial)
        pairwise[name] = {}
        for other, base in trials.items():
            if other == name:
                continue
            pair = metrics._paired(base["nll"], trial["nll"])
            pairwise[name][other] = {
                **{k: pair[k] for k in ("delta_nll", "ppl_change_percent", "paired_bootstrap")},
                "routing": _drift_summary(base, trial),
            }
    nll = teacher["nll"].double().mean().item()
    return {
        "rows": rows[start:end],
        "documents": end - start,
        "targets": teacher["nll"].numel(),
        "teacher_nll": nll,
        "teacher_ppl": math.exp(nll),
        "vs_teacher": vs_teacher,
        "routing": routing,
        "pairwise": pairwise,
    }


def _document(reference, trial, i):
    before, after = _slice(reference, i, i + 1), _slice(trial, i, i + 1)
    delta = after["nll"].double() - before["nll"].double()
    result = metrics._paired(before["nll"], after["nll"])
    return {
        **{
            k: result[k]
            for k in (
                "targets",
                "teacher_ppl",
                "ppl",
                "teacher_nll",
                "nll",
                "delta_nll",
                "ppl_change_percent",
            )
        },
        "net_nats": delta.sum().item(),
        "confident_spikes": int(((before["nll"] < 0.5) & (delta > 2)).sum()),
        "routing": _drift_summary(before, after),
    }


def _gate(size, change):
    size_ok = size <= LIMIT_BYTES
    quality_ok = change < LIMIT_PERCENT
    return {"quality_passed": quality_ok, "size_passed": size_ok, "passed": size_ok and quality_ok}


@torch.inference_mode()
def compare(root, trials=TRIALS):
    root = Path(root)
    if (
        not trials
        or len(trials) != len(set(trials))
        or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in trials)
    ):
        raise ValueError("Expected unique trial subdirectory names")
    receipt = root / "reference.json"
    reference = json.loads(receipt.read_bytes())
    rows, tokens = _windows(root / "records.json", reference["records_sha256"])
    source = _scores(root / "reference.safetensors", reference["scores_sha256"], tokens)
    if reference.get("source_sha256", previous.SOURCE) != previous.SOURCE:
        raise ValueError("Different Qwen4 teacher text source")
    for key, losses in (("old_ppl", source["nll"][:24]), ("fresh_ppl", source["nll"][24:])):
        if key in reference and not math.isclose(
            reference[key], math.exp(losses.double().mean().item()), rel_tol=1e-10
        ):
            raise ValueError(f"Teacher {key} differs from per-token losses")
    info, models = {}, {}
    for name in trials:
        info[name], models[name] = _trial(root / name, tokens, reference)
    splits = {key: _set(rows, source, models, *bounds) for key, bounds in SPLITS.items()}
    for name, evidence in info.items():
        change = splits["fresh32"]["vs_teacher"][name]["ppl_change_percent"]
        evidence.update(_gate(evidence["artifact_bytes"], change))
    return {
        "protocol": "qwen4-routed-c4-v1",
        "reference": {
            "report_sha256": sha(receipt),
            "scores_sha256": reference["scores_sha256"],
            "records_sha256": reference["records_sha256"],
        },
        "criterion": {
            "split": "fresh32",
            "artifact_bytes_at_most": LIMIT_BYTES,
            "ppl_change_percent_strictly_below": LIMIT_PERCENT,
            "statistic": "point estimate",
        },
        "direction": "pairwise[candidate][reference] uses the second model as the denominator. "
        "Negative change favours the candidate. Routing mass also uses the second model as reference.",
        "trials": info,
        **splits,
        "focus": {
            str(row): {
                name: _document(source, data, rows.index(row)) for name, data in models.items()
            }
            for row in (869, 883)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", nargs="+", default=TRIALS)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    report = compare(args.root, args.trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("comparison", write(args.output, report), flush=True)


if __name__ == "__main__":
    main()
