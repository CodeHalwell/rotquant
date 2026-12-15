"""Fit a single inverse temperature on the 64 Qwen4 calibration windows.

The sealed parent is read-only. A fresh output directory gets a frozen fit,
a new GGUF and its receipt. Only the Q4_K output projection scales change.
Use qwen4_hybrid seal and the usual dev scorer to measure the rounded model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_hybrid_backbone as gguf
from scripts import qwen4_recovery_eval as evaluation
from scripts.optimise_qwen4_prefix import sha, write

BLOCK = 144  # Q4_K superblock of 256 weights
BOUNDS = (0.9, 1.1)


def _moments(logits, targets):
    """NLL, first and second derivatives w.r.t. the logit multiplier at one."""
    logp = logits.log_softmax(dim=1)
    target = logp.gather(1, targets[:, None])
    p = logp.exp()
    mean = (logp * p).sum(dim=1, keepdim=True)
    # Var(log p) = Var(logit). Centre first for highly confident predictions.
    var = logp.sub_(mean).square_().mul_(p).sum(dim=1)
    stats = torch.stack((-target[:, 0], (mean - target)[:, 0], var))
    if not stats.isfinite().all():
        raise ValueError("Non-finite calibration statistics")
    return stats.double().sum(dim=1)


@torch.inference_mode()
def _fit(stream, ids, vocab):
    logits = torch.empty((ids.shape[1] - 1, vocab), dtype=torch.float32)
    buf = memoryview(logits.numpy()).cast("B")
    sums = torch.zeros(3, dtype=torch.float64)
    for i, row in enumerate(ids, start=1):
        if stream.readinto(buf) != len(buf):
            raise RuntimeError(f"Incomplete logits for train document {i}")
        sums += _moments(logits, row[1:])
        if i % 8 == 0:
            print(f"Train documents {i}/{len(ids)}", flush=True)
    if stream.read(1):
        raise RuntimeError("Unexpected trailing logits")
    count = len(ids) * logits.shape[0]
    loss, grad, curvature = (sums / count).tolist()
    if not curvature > 0:
        raise ValueError("No temperature information")
    alpha = min(BOUNDS[1], max(BOUNDS[0], 1.0 - grad / curvature))
    return {
        "documents": len(ids),
        "targets": count,
        "nll": loss,
        "gradient": grad,
        "curvature": curvature,
        "bounds": BOUNDS,
        "logit_multiplier": alpha,
        "temperature": 1.0 / alpha,
    }


def _head(source):
    (head,) = (t for t in gguf._reader(source).tensors if t.name == "output.weight")
    shape = (2048, evaluation.stock.VOCAB)
    if (
        head.tensor_type.name != "Q4_K"
        or tuple(head.shape) != shape
        or head.n_bytes != math.prod(shape) // 256 * BLOCK
        or head.data_offset + head.n_bytes > source.stat().st_size
    ):
        raise ValueError("Unexpected Qwen4 Q4_K output projection")
    return int(head.data_offset), int(head.n_bytes)


def _scale(raw, alpha):
    # Both d * scale * q and dmin * min in each Q4_K block are linear in alpha.
    block = bytearray(raw)
    scales = np.ndarray((len(raw) // BLOCK, 2), dtype="<f2", buffer=block, strides=(BLOCK, 2))
    with np.errstate(over="raise", invalid="raise"):
        scales[:] = scales.astype(np.float32) * alpha
    if not np.isfinite(scales).all():
        raise ValueError("Invalid output block scales")
    return block


def _rewrite(source, output, digest, alpha):
    if not BOUNDS[0] <= alpha <= BOUNDS[1]:
        raise ValueError("Invalid calibration multiplier")
    gguf._fresh(output)
    offset, size = _head(source)
    length = source.stat().st_size
    before, after = hashlib.sha256(), hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / hybrid.GGUF
        cloned = gguf._clone(source, stage)
        with source.open("rb") as src, stage.open("r+b") as dst:
            header = src.read(min(offset, 12 << 20))
            pos = gguf._pin_offset(header)
            canonical = hashlib.sha256(
                header[:pos] + hybrid.BASE_TABLE.encode() + header[pos + 64 :]
            )
            before.update(header)
            after.update(header)
            if not cloned:
                dst.write(header)
            # Keep reads aligned to Q4_K blocks while streaming through the head.
            for begin, end, head in (
                (len(header), offset, False),
                (offset, offset + size, True),
                (offset + size, length, False),
            ):
                if not cloned or head:
                    dst.seek(begin)
                for start in range(begin, end, BLOCK * 32768):
                    n = min(end - start, BLOCK * 32768)
                    raw = src.read(n)
                    if len(raw) != n:
                        raise ValueError("Truncated GGUF")
                    before.update(raw)
                    new = _scale(raw, alpha) if head else raw
                    if not cloned or head:
                        dst.write(new)
                    after.update(new)
                    canonical.update(new)
            if src.read(1) or before.hexdigest() != digest:
                raise ValueError("Source GGUF changed during calibration")
        gguf._check(stage, after.hexdigest())
        os.link(stage, output)
    return {
        "sha256": after.hexdigest(),
        "canonical_sha256": canonical.hexdigest(),
        "bytes": length,
        "cloned": cloned,
        "output_offset": offset,
        "output_bytes": size,
    }


def calibrate(model, digest, records, bridge, tokenizer, output):
    if sys.byteorder != "little" or output.resolve().is_relative_to(model.resolve()):
        raise ValueError("Use little-endian inputs and a separate output directory")
    output.mkdir(parents=True)
    identity, extra, body = evaluation._identity(model, digest, bridge, "hybrid")
    ids = evaluation._inputs(records, "train")
    tokens, inputs = output / "tokens.bin", output / "ids.i64"
    evaluation.stock._token_map(tokenizer, tokens)
    inputs.write_bytes(ids.numpy().tobytes())
    cmd = [
        bridge,
        body,
        inputs,
        tokens,
        str(identity["gpu_layers"]),
        str(identity["threads"]),
        str(len(ids)),
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RQ4_", "LLAMA_ARG_"))}
    with (
        (output / "native.log").open("xb") as log,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, env={**env, **extra}) as proc,
    ):
        try:
            fit = _fit(proc.stdout, ids, evaluation.stock.VOCAB)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
        if proc.wait():
            raise RuntimeError("Native calibration failed. See native.log")
    fit.update(
        parent=identity,
        split="train",
        records_sha256=evaluation.data.RECORDS["train"],
        inputs_sha256=sha(inputs),
    )
    pin = write(output / "fit.json", fit)
    print("Train fit", pin, "multiplier", fit["logit_multiplier"], flush=True)
    result = _rewrite(body, output / hybrid.GGUF, identity["body_sha256"], fit["logit_multiplier"])
    result["fit_sha256"] = pin
    receipt = write(output / "receipt.json", result)
    print(json.dumps({**result, "receipt_sha256": receipt}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "records", "bridge", "tokenizer", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--digest", required=True)
    calibrate(**vars(cli.parse_args()))
