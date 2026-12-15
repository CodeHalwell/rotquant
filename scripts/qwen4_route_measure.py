"""Reload a sealed Qwen4 routed model and score it before diagnostic interventions."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts import qwen4_full_metrics as metrics
from scripts import qwen4_route_report as report
from scripts.optimise_qwen4_prefix import sha, write
from scripts.optimise_qwen4_small import load_model
from scripts.qwen4_route_fit import NAMES, PRIOR, SOURCE, read
from scripts.qwen4_route_probe import probe
from scripts.qwen4_route_teacher import records


def inputs_for_trial(inputs, work, name):
    ref = work / "reference"
    metadata = read(ref / "reference.json")
    if metadata["source_sha256"] != SOURCE:
        raise ValueError("Source changed")
    _, tokens = report._windows(ref / "records.json", metadata["records_sha256"])
    teacher = report._scores(ref / "reference.safetensors", metadata["scores_sha256"], tokens)
    training, test = records(inputs)
    if not torch.equal(tokens, torch.tensor([r["ids"] for r in test])):
        raise ValueError("Teacher text mismatch")
    trial = work / name
    lock = read(trial / "lock.json", PRIOR if name == "baseline" else None)
    recipe = read(trial / "recipe.json", lock["recipe_sha256"])
    manifest = read(trial / "model/manifest.json", lock["manifest_sha256"])
    total = sum(f.stat().st_size for f in (trial / "model").rglob("*") if f.is_file())
    if total != lock["artifact_bytes"] or total > report.LIMIT_BYTES:
        raise ValueError("Invalid complete checkpoint size")
    if name in ("corrected", "joint", "recovered_table"):
        key = "route_residual" if name == "corrected" else "ple_recovery"
        spec = recipe[key]
        if spec != manifest[key] or spec["training_sha256"] != sha(ref / "training.json"):
            raise ValueError("Different calibration evidence for corrected checkpoint")
    elif name != "baseline" and recipe["recovery"]["statistics_sha256"] != metadata["fit_sha256"]:
        raise ValueError("Different calibration evidence")
    if recipe["source_sha256"] != SOURCE or manifest["source_sha256"] != SOURCE:
        raise ValueError("Weights differ from the teacher revision")
    return metadata, teacher, training, test, lock


def _compare(teacher, scored):
    comparisons = {}
    for name, (start, end) in report.SPLITS.items():
        source, target = [report._slice(d, start, end) for d in (teacher, scored)]
        quality = metrics._paired(source["nll"], target["nll"])
        drift = metrics._drift(source, target)
        comparisons[name] = {
            "quality": quality,
            "routing": {k: v for k, v in drift.items() if k != "layers"},
        }
        print(
            name, quality["ppl"], quality["ppl_change_percent"], drift["top8_overlap"], flush=True
        )
    return comparisons


def _save_probes(model, branches, work, test, teacher, scored, output):
    probes = probe(model, branches, work / "cache", test, teacher)
    for row in probes["rows"].values():
        actual = torch.tensor(row["controls"]["normal"]["nll"])
        expected = scored["nll"][row["index"]]
        if not torch.allclose(actual, expected, atol=5e-5, rtol=1e-5):
            raise ValueError("Probe replay does not match saved predictions")
    print("controls", write(output / "probe.json", probes), flush=True)


@torch.inference_mode()
def measure(work, inputs, name, output):
    metadata, teacher, training, test, lock = inputs_for_trial(inputs, work, name)
    output.mkdir(parents=True)
    before = torch.cuda.memory_allocated()
    model, branches, table = load_model(work / name / "model", lock["manifest_sha256"])
    allocated = torch.cuda.memory_allocated() - before
    print("resident", allocated, flush=True)
    docs = list(teacher["input_ids"].cuda())
    prompt = torch.tensor(training[0]["ids"], device="cuda")
    validation = [torch.tensor(r["ids"], device="cuda") for r in training[20:]]
    val, _ = metrics._score(model, validation, branches)
    val_ppl = math.exp(val["nll"].double().mean().item())
    write(output / "validation.json", {"ppl": val_ppl, "nll": val["nll"].tolist()})
    print("validation", val_ppl, flush=True)
    scored, tail = metrics._score(model, docs, branches)
    scored["input_ids"] = teacher["input_ids"].clone()
    path = output / "scores.safetensors"
    save_file({k: v.contiguous() for k, v in scored.items()}, path)
    result = {
        **lock,
        "lock_sha256": sha(work / name / "lock.json"),
        "records_sha256": metadata["records_sha256"],
        "source_sha256": SOURCE,
        "teacher_sha256": metadata["scores_sha256"],
        "scores_sha256": sha(path),
        "validation_sha256": sha(output / "validation.json"),
        "validation_ppl": val_ppl,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "resident_bytes": allocated,
        "offloaded_layers": sum(bool(b.host_nbytes) for b in branches),
        "offloaded_bytes": sum(b.host_nbytes for b in branches),
        "table_device_bytes": table.nbytes,
        "evaluation": _compare(teacher, scored),
        "parity": metrics._parity(model, docs[0], tail),
        "timing": metrics._timing(model, prompt),
        "cache": table.counters,
    }
    print("measured", write(output / "report.json", result), flush=True)
    _save_probes(model, branches, work, test, teacher, scored, output)


def assemble(work, output):
    """Link only immutable score receipts, with no model downloads for analysis."""
    output.mkdir(parents=True)
    for path in ("reference.json", "reference.safetensors", "records.json"):
        os.link(work / "reference" / path, output / path)
    for name in NAMES:
        dest = output / name
        dest.mkdir()
        for path in ("scores.safetensors", "report.json", "probe.json", "validation.json"):
            os.link(work / "measured" / name / path, dest / path)
    result = report.compare(output, NAMES)
    print("verified", write(output / "comparison.json", result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("."))
    parser.add_argument(
        "--name",
        choices=(*NAMES, "corrected", "joint", "recovered_table", "assemble"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.name == "assemble":
        assemble(args.work, args.output)
    else:
        measure(**vars(args))
