"""Choose the lowest validation perplexity without opening any test score files."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_route_fit import NAMES, PRIOR, SOURCE, read
from scripts.qwen4_route_teacher import TRAIN, WIDTH, records

LIMIT = 18_000_000_000


def _ppl(losses):
    nll = torch.as_tensor(losses, dtype=torch.float64)
    if nll.shape != (4, WIDTH - 1) or not nll.isfinite().all() or nll.min() < 0:
        raise ValueError("Expected four complete validation windows")
    return math.exp(nll.mean().item())


def _candidate(work, name):
    folder = work / "measured" / name
    path = folder / "validation.json"
    val = read(path)
    ppl = _ppl(val["nll"])
    if not math.isclose(ppl, val["ppl"], rel_tol=1e-10):
        raise ValueError("Inconsistent validation perplexity")
    lock = work / name / "lock.json"
    meta = read(lock, PRIOR if name == "baseline" else None)
    if not 0 < meta["artifact_bytes"] <= LIMIT:
        raise ValueError("Checkpoint exceeds 18 GB")
    recipe = read(work / name / "recipe.json", meta["recipe_sha256"])
    if recipe["source_sha256"] != SOURCE:
        raise ValueError("Source differs across candidates")
    if name != "baseline":
        digest = sha(work / "reference/training.json")
        if recipe["recovery"]["training_sha256"] != digest:
            raise ValueError("Calibration windows changed")
    return {
        "ppl": ppl,
        "validation_sha256": sha(path),
        "lock_sha256": sha(lock),
        "artifact_bytes": meta["artifact_bytes"],
    }


def select(work, inputs):
    training, _ = records(inputs)
    ref = work / "reference"
    if (
        read(ref / "training.json") != training[:TRAIN]
        or read(ref / "validation.json") != training[TRAIN:]
    ):
        raise ValueError("Calibration and validation splits changed")
    trials = {name: _candidate(work, name) for name in NAMES}
    return {
        "selection": "minimum mean validation NLL, baseline first on ties",
        "rows": [r["row"] for r in training[TRAIN:]],
        "targets": 4 * (WIDTH - 1),
        "teacher_ppl": _ppl(load_file(ref / "validation.safetensors")["nll"]),
        "trials": trials,
        "selected": min(trials, key=lambda n: trials[n]["ppl"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "inputs", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    decision = select(args.work, args.inputs)
    print(write(args.output, decision), decision["selected"], flush=True)
