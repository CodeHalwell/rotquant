"""Calibrate a per-precision RMS correction using only the eight fitting windows."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from rotquant.moe_fit_cuda import fit
from scripts.optimise_qwen4_prefix import sha, write
from scripts.optimise_qwen4_small import LOCK, load_model
from scripts.qwen4_full_metrics import _forward
from scripts.qwen4_small_fit import books

STRENGTHS = (0.0, 0.5, 1.0)
SEED = 51913


def calibration(baseline):
    path = baseline / "lock.json"
    if sha(path) != LOCK:
        raise ValueError("Expected frozen baseline")
    records = json.loads(path.read_bytes())["records"]
    rows = [r for r in records if r["split"] == "calibration"]
    if len(rows) != 8 or any(len(r["ids"]) != 128 for r in rows):
        raise ValueError("Expected eight calibration windows")
    return rows


def factors():
    """Estimate loss of RMS from the exact group codec on an isotropic Gaussian."""
    rng = torch.Generator().manual_seed(SEED)
    weights = torch.randn(8, 512, 2048, generator=rng).cuda()
    signs = torch.ones((8, 2048), dtype=torch.int8, device=weights.device)
    power = weights.square().sum(dtype=torch.float64)
    result = []
    for bits, book in books().items():
        _, restored = fit(weights, signs, bits, book.cuda())
        ratio = math.sqrt((power / restored.square().sum(dtype=torch.float64)).item())
        if not 1 <= ratio <= 1.25:
            raise ValueError("Unexpected codec RMS ratio")
        result.append(ratio)
    return result


def choose(trials):
    """Keep the control unless mean NLL and a majority of fitting windows improve."""
    if [t["strength"] for t in trials] != list(STRENGTHS):
        raise ValueError("Incomplete gain sweep")
    losses = torch.tensor([t["document_nll"] for t in trials], dtype=torch.float64)
    if losses.shape != (len(STRENGTHS), 8) or not losses.isfinite().all() or losses.min() < 0:
        raise ValueError("Invalid calibration losses")
    mean = losses.mean(1)
    wins = (losses < losses[0]).sum(1)
    eligible = (wins > 4) & (mean < mean[0])
    eligible[0] = True
    return int(mean.masked_fill(~eligible, torch.inf).argmin())


def sweep(model, branches, docs, ratios):
    from scripts.qwen4_small_runtime import set_book_gains

    trials = []
    for strength in STRENGTHS:
        gains = [1.0 + strength * (x - 1) for x in ratios]
        set_book_gains(branches, gains)
        losses = []
        for doc in docs:
            logits, _ = _forward(model, doc)
            loss = F.cross_entropy(logits[:-1], doc[1:], reduction="none")
            losses.append(loss.double().mean().item())
            del logits
        trials.append({"strength": strength, "gains": gains, "document_nll": losses})
        print("calibration", strength, math.exp(sum(losses) / len(losses)), flush=True)
    return trials


@torch.inference_mode()
def run(trial, lock_sha256, baseline, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if sha(trial / "lock.json") != lock_sha256:
        raise ValueError("Wrong candidate lock")
    lock = json.loads((trial / "lock.json").read_bytes())
    if lock["teacher_lock"] != LOCK:
        raise ValueError("Wrong reference")
    rows = calibration(baseline)
    docs = [torch.tensor(r["ids"], device="cuda") for r in rows]
    ratios = factors()
    model, branches, _ = load_model(trial / "model", lock["manifest_sha256"])
    trials = sweep(model, branches, docs, ratios)
    best = choose(trials)
    result = {
        "lock_sha256": lock_sha256,
        "teacher_lock": LOCK,
        "rows": [r["row"] for r in rows],
        "seed": SEED,
        "ratios": ratios,
        "trials": trials,
        "selected": best,
    }
    print("selected", best, write(output, result), flush=True)


def recover(trial, lock_sha256, baseline, output, confirm):
    """Run calibration separately. Reload and score only a selected new checkpoint."""
    from scripts.optimise_qwen4_small import measure
    from scripts.qwen4_small_fork import fork

    output.mkdir(parents=True)
    path = output / "calibration.json"
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "scripts.qwen4_small_recover",
            "--trial",
            trial,
            "--lock-sha256",
            lock_sha256,
            "--baseline",
            baseline,
            "--output",
            path,
        ],
        check=True,
    )
    record = json.loads(path.read_bytes())
    if record["lock_sha256"] != lock_sha256 or choose(record["trials"]) != record["selected"]:
        raise ValueError("Gain selection changed")
    if record["selected"] == 0:
        return
    dest = output / "adjusted"
    gains = record["trials"][record["selected"]]["gains"]
    digest = fork(trial, lock_sha256, dest, gains)
    print("sealed", digest, flush=True)
    measure(dest, baseline, output / "score", digest, confirm)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trial", "baseline", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--lock-sha256", required=True)
    p.add_argument("--confirm", type=Path, help="Seal and measure any selected adjustment")
    args = vars(p.parse_args())
    if args["confirm"]:
        recover(**args)
    else:
        args.pop("confirm")
        run(**args)
