"""Reproduce the confidence-v1 coefficients using only the pinned C4 training prefix.

Run with --prefix .../train/shard-prefix.bin --tokenizer .../tokenizer.json
--model .../balanced --bridge .../score --output NEW_DIR. For a CPU-only replay
of the original training draws, replace --model and --bridge with --capture DIR.
Only files 02 through 21 of that capture belong to the fit.
"""

import argparse
import hashlib
import json
import os
import subprocess
import zlib
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load
from scipy.optimize import minimize

from scripts import qwen4_confidence as confidence
from scripts import qwen4_recovery_eval as evaluation
from scripts import qwen4_ten_frequency as freq
from scripts import qwen4_trellis_recover as recovery

BATCH = 32
WIDTH = 128
FIRST_BATCH = 2
CAPTURE_SHA = "4d3c35fa3ecb75eedaf28193343ef8184d87737b2b8fbd24bf221ba652bd90b7"


def _select(docs, urls, count):
    """Select distinct URLs, excluding any previously selected 13-token span."""
    seen, spans, selected = set(), set(), []
    for i, doc in enumerate(docs):
        if len(doc) < 512 or urls[i] in seen:
            continue
        row = doc[:WIDTH]
        grams = {row[j : j + 13].tobytes() for j in range(WIDTH - 12)}
        if grams.isdisjoint(spans):
            spans.update(grams)
            seen.add(urls[i])
            selected.append(row)
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError("Insufficient distinct calibration windows")
    exclude = {row.tobytes() for row in selected}
    kept = [doc for doc in docs if doc[:WIDTH].tobytes() not in exclude]
    if len(kept) != len(docs) - count:
        raise ValueError("Ambiguous calibration prefix")
    return np.asarray(selected, dtype="<i8"), np.concatenate(kept)


def _training(prefix, tokenizer, recipe):
    from tokenizers import Tokenizer

    raw = prefix.read_bytes()
    if hashlib.sha256(raw).hexdigest() != freq.TRAIN_SHA:
        raise ValueError("Expected the C4 training prefix")
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != freq.TOKENIZER_SHA:
        raise ValueError("Wrong tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    ids, lengths, _ = freq.encode(raw, tok)
    docs = np.split(ids, np.cumsum(lengths, dtype=np.int64)[:-1])
    lines = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw).split(b"\n")[:-1]
    urls = [json.loads(line)["url"] for line in lines]
    selected, kept = _select(docs, urls, recipe["excluded_documents"])
    rows = selected[: recipe["calibration_documents"]]
    if hashlib.sha256(rows).hexdigest() != recipe["calibration_ids_sha256"]:
        raise ValueError("Wrong calibration token IDs")
    tokens = [tok.id_to_token(i) or "" for i in range(recovery.VOCAB)]
    counts = np.bincount(ids, minlength=recovery.VOCAB)
    columns = confidence.features(np.bincount(kept, minlength=recovery.VOCAB), tokens)
    # Undo the actual parent bias. Only the new frequency features omit the 768 documents.
    columns["bias"] = recovery.english_bias(counts)
    return rows, columns, counts, tokens


def _cached(folder, rows, parent):
    identity = json.loads((folder / "identity.json").read_bytes())
    if identity["manifest_sha256"] != parent or identity["tokenizer_sha256"] != freq.TOKENIZER_SHA:
        raise ValueError("Wrong captured parent or tokenizer")
    digest = hashlib.sha256()
    for start in range(0, len(rows), BATCH):
        number = FIRST_BATCH + start // BATCH
        raw = (folder / f"{number:02d}.safetensors").read_bytes()
        digest.update(raw)
        data = load(raw)
        batch = rows[start : start + BATCH]
        if not np.array_equal(data["tokens"], batch) or not np.array_equal(
            data["ids"][:, 0], batch[:, 1:].reshape(-1)
        ):
            raise ValueError("Wrong captured training labels")
        yield data["ids"], data["lp"]
    if digest.hexdigest() != CAPTURE_SHA:
        raise ValueError("Wrong training draws")


@torch.inference_mode()
def _draws(stream, rows, vocab, seed, draws):
    rng = np.random.default_rng(seed)
    # Preserve the pilot's random stream without loading or scoring its first two batches.
    rng.bit_generator.advance(FIRST_BATCH * BATCH * (WIDTH - 1) * draws)
    logits = torch.empty((WIDTH - 1, vocab), dtype=torch.float32)
    buf = memoryview(logits.numpy()).cast("B")
    for batch in torch.from_numpy(rows).split(BATCH):
        ids, values = [], []
        for row in batch:
            if stream.readinto(buf) != len(buf):
                raise ValueError("Incomplete calibration logits")
            lp = logits.log_softmax(1)
            cdf = lp.exp().cumsum(1, dtype=torch.float64)
            q = (np.arange(draws) + rng.random((WIDTH - 1, draws))) / draws
            idx = torch.searchsorted(cdf, torch.from_numpy(q)).clamp_max_(vocab - 1)
            idx = torch.cat([row[1:, None], idx], 1)
            ids.append(idx.numpy().astype(np.int32))
            values.append(lp.gather(1, idx).numpy())
        yield np.concatenate(ids), np.concatenate(values)
    if stream.read(1):
        raise ValueError("Extra calibration logits")


def _native(model, bridge, tokenizer, rows, recipe, output):
    identity, env, body = evaluation._identity(
        model, recipe["parent_manifest_sha256"], bridge, "hybrid"
    )
    (output / "identity.json").write_text(json.dumps(identity))
    inputs, tokens = output / "ids.i64", output / "tokens.bin"
    inputs.write_bytes(rows.tobytes())
    evaluation.stock._token_map(tokenizer, tokens)
    cmd = [bridge, body, inputs, tokens, "99", "8", str(len(rows))]
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "RQ4_"))}
    with (
        (output / "native.log").open("xb") as log,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, env={**clean, **env}) as proc,
    ):
        yield from _draws(
            proc.stdout, rows, recovery.VOCAB, recipe["seed"], recipe["stratified_draws"]
        )
        if proc.wait():
            raise RuntimeError("Calibration bridge failed")


def _design(ids, lp, columns, names, number, step):
    """Use disjoint draws for the likelihood and the two contextual expectations."""
    n = len(ids)
    row = np.arange(n)[:, None]
    rng = np.random.default_rng(640 + number)
    take = np.arange(0, ids.shape[1] - 1, step)[None, :] + rng.integers(step, size=(n, 1))
    rest = np.ones(ids[:, 1:].shape, bool)
    rest[row, take] = False
    p = np.exp(lp[:, 1:][rest].reshape(n, -1)).mean(1, keepdims=True)
    newline = columns["newline"][ids[:, 1:][rest].reshape(n, -1)].mean(1, keepdims=True)
    keep = np.concatenate([np.zeros((n, 1), dtype=np.int32), 1 + take], axis=1)
    idx, logp = ids[row, keep], lp[row, keep]
    context = {"L": np.maximum(logp, -10) * 0.1, "P": np.exp(logp), "C": p, "newline": newline}
    features = {key: col[idx] for key, col in columns.items()}
    features["t"] = logp - features["bias"]
    delta = np.empty((n, take.shape[1], len(names)), np.float32)
    for j, name in enumerate(names):
        key, _, term = name.rpartition("_")
        x = features[term] if not key else context[key] * features[term]
        delta[:, :, j] = x[:, 1:] - x[:, :1]
    return delta, features["bias"][:, :1] - features["bias"][:, 1:]


def _objective(theta, delta, offset, ridge):
    # Match the original FP32 reductions and FP64 scalar objective/optimizer.
    scores = np.einsum("ijk,k->ij", delta, theta.astype(np.float32)) + offset
    peak = scores.max(1, keepdims=True)
    weights = np.exp(scores - peak)
    value = (np.log(weights.mean(1)) + peak[:, 0]).mean(dtype=np.float64)
    weights /= weights.sum(1, keepdims=True)
    grad = np.einsum("ijk,ij->k", delta, weights, optimize=True) / len(delta)
    return value + ridge * theta @ theta, grad.astype(np.float64) + 2 * ridge * theta


def estimate(batches, columns, recipe):
    names = recipe["coefficient_names"]
    n, k = recipe["calibration_targets"], recipe["draws_per_target"]
    draws = recipe["stratified_draws"]
    delta = np.empty((n, k, len(names)), np.float32)
    offset = np.empty((n, k), np.float32)
    start = 0
    for number, (ids, lp) in enumerate(batches, FIRST_BATCH):
        stop = start + len(ids)
        if (
            ids.shape != (BATCH * (WIDTH - 1), draws + 1)
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= len(columns["bias"])
            or lp.shape != ids.shape
            or lp.dtype != np.float32
            or not np.isfinite(lp).all()
            or stop > n
        ):
            raise ValueError("Invalid calibration draws")
        delta[start:stop], offset[start:stop] = _design(ids, lp, columns, names, number, draws // k)
        start = stop
    if start != n:
        raise ValueError("Incomplete training draws")
    result = minimize(
        _objective,
        np.zeros(len(names)),
        args=(delta, offset, recipe["l2"]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-2.0, 2.0)] * len(names),
        options={"maxiter": recipe["iterations"], "ftol": 1e-10},
    )
    if not result.success and result.nit != recipe["iterations"]:
        raise RuntimeError(result.message)
    return result.x


def fit(prefix, tokenizer, output, model=None, bridge=None, capture=None):
    if (model is None) != (bridge is None) or (model is None) == (capture is None):
        raise ValueError("Use --model and --bridge together, or --capture")
    if output.resolve().is_relative_to((model or capture).resolve()):
        raise ValueError("Expected a separate output directory")
    raw = confidence.FIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != confidence.FIT_SHA:
        raise ValueError("Wrong fit recipe")
    recipe = json.loads(raw)
    # Retain the field order for the byte comparison, discard the reference answers.
    recipe["coefficients"] = recipe["head_sha256"] = None
    rows, columns, counts, tokens = _training(prefix, tokenizer, recipe)
    output.mkdir(parents=True)
    if capture is not None:
        batches = _cached(capture, rows, recipe["parent_manifest_sha256"])
    else:
        batches = _native(model, bridge, tokenizer, rows, recipe, output)
    beta = estimate(batches, columns, recipe)
    head = confidence.project(
        counts, tokens, dict(zip(recipe["coefficient_names"], beta, strict=True))
    )
    recipe["coefficients"] = beta.tolist()
    recipe["head_sha256"] = hashlib.sha256(head).hexdigest()
    data = (json.dumps(recipe, indent=2) + "\n").encode()
    with (output / "fit.json").open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prefix", "tokenizer", "output", "capture", "model", "bridge"):
        parser.add_argument(
            "--" + field, type=Path, required=field in ("prefix", "tokenizer", "output")
        )
    torch.set_num_threads(4)
    digest = fit(**vars(parser.parse_args()))
    print(json.dumps({"fit_sha256": digest, "exact_replay": digest == confidence.FIT_SHA}))
