"""Reproduce the optional English C4 prior on the previous 12 GB model.

Use only the 64 training windows. The fixed stratified draw estimates the
log-normalizer of a small output bias without storing a corpus of logits.
The temperature term is a nuisance variable. The exported profile retains
only the two rounded vocabulary coefficients, leaves reserved IDs untouched
and keeps the original output projection.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from scripts import qwen4_recovery_eval as evaluation
from scripts import qwen4_trellis_recover as recovery

MODEL = "07590afe157224e3fee169f237d8adbc21dcb7ed0c0e08c8c570e71ad14453de"
DRAWS = 512


def estimate(logp, ids, counts):
    if (
        logp.ndim != 2
        or ids.shape != logp.shape
        or not len(logp)
        or logp.shape[1] < 2
        or not np.isfinite(logp).all()
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(counts)
        or counts.ndim != 1
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
    ):
        raise ValueError("Invalid calibration statistics")
    features = np.stack(
        [
            logp,
            (np.log(0.3 + counts) - 3).astype(np.float32)[ids],
            (counts[ids] == 0).astype(np.float32),
        ],
        axis=2,
    )
    # Column 0 contains the true token, columns 1..N are draws from the student.
    delta = features[:, 1:, :] - features[:, :1, :]
    beta = np.zeros(3)
    ridge = 0.002
    for _ in range(5):
        scores = np.einsum("ijk,k->ij", delta, beta.astype(np.float32))
        weights = np.exp(scores - scores.max(1, keepdims=True))
        weights /= weights.sum(1, keepdims=True)
        mu = np.einsum("ijk,ij->ik", delta, weights)
        gradient = mu.mean(0, dtype=np.float64)
        moment = delta.reshape(-1, 3).T @ (weights[:, :, None] * delta).reshape(-1, 3)
        hessian = (moment - mu.T @ mu) / len(delta)
        beta -= np.linalg.solve(hessian + np.eye(3) * ridge, gradient + ridge * beta)
    return beta


@torch.inference_mode()
def collect(stream, ids, vocab):
    rng = np.random.default_rng(112)
    logits = torch.empty((ids.shape[1] - 1, vocab), dtype=torch.float32)
    buf = memoryview(logits.numpy()).cast("B")
    values, selected = [], []
    for row in ids:
        if stream.readinto(buf) != len(buf):
            raise ValueError("Incomplete native calibration logits")
        lp = logits.log_softmax(1)
        cdf = lp.exp().cumsum(1, dtype=torch.float64)
        draws = (np.arange(DRAWS) + rng.random((len(lp), DRAWS))) / DRAWS
        candidates = torch.searchsorted(cdf, torch.from_numpy(draws)).clamp_max_(vocab - 1)
        indices = torch.cat([row[1:, None], candidates], 1)
        selected.append(indices.numpy().astype(np.int32))
        values.append(lp.gather(1, indices).numpy())
    if stream.read(1):
        raise ValueError("Unexpected native calibration rows")
    return np.concatenate(values), np.concatenate(selected)


def fit(model, bridge, tokenizer, records, output):
    identity, env, body = evaluation._identity(model, MODEL, bridge, "hybrid")
    ids = evaluation._inputs(records, "train")
    counts = recovery.token_counts(records / "train/shard-prefix.bin", tokenizer)
    output.mkdir(parents=True)
    tokens = output / "tokens.bin"
    evaluation.stock._token_map(tokenizer, tokens)
    inputs = output / "ids.i64"
    inputs.write_bytes(ids.numpy().tobytes())
    cmd = [bridge, body, inputs, tokens, "99", "8", str(len(ids))]
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "RQ4_"))}
    with (
        (output / "native.log").open("xb") as log,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, env={**clean, **env}) as proc,
    ):
        values, selected = collect(proc.stdout, ids, recovery.VOCAB)
        if proc.wait():
            raise RuntimeError("Calibration bridge failed")
    params = estimate(values, selected, counts)
    report = {
        "parent": identity,
        "documents": len(ids),
        "targets": len(values),
        "draws": DRAWS,
        "seed": 112,
        "train_sha256": evaluation.data.RECORDS["train"],
        "prefix_sha256": recovery.freq.TRAIN_SHA,
        "nuisance_scale_delta": float(params[0]),
        "coefficients": params[1:].tolist(),
        "rounded": params[1:].round(4).tolist(),
    }
    (output / "fit.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "bridge", "tokenizer", "records", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    torch.set_num_threads(4)
    print(json.dumps(fit(**vars(parser.parse_args()))))
