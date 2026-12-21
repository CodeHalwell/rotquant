"""Train causal next-token heads on verified Glimmer states and calibrate draft widths."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve

from scripts import glimmer_draft as draft
from scripts import glimmer_draft_fit as fit
from scripts import glimmer_hidden as hidden
from scripts import glimmer_hidden_data as data
from scripts.glimmer_trials import chat, gl, race, sample
from scripts.verify_shortlist_experts import require

THRESHOLDS = (0, 0.08, 0.12, 0.16, 0.2, 0.25, 0.32, 0.4)
WIDE = (0.25, 0.4, 0.55, 0.7, 1.0)


def read_rows(source, states, root, mode):
    trace, digest = data.traces(source)
    capture = json.loads((root / "capture.json").read_bytes())
    require(
        capture["trace_sha256"] == digest
        and capture["sha256"] == trace["sha256"]
        and capture["kv_bits"] == 8
        and capture["layers"] == [36, 52],
        "capture identity",
    )
    idx = [capture["layers"].index(n) for n in hidden.LAYERS[mode]]
    rows = []
    for i, (r, c) in enumerate(zip(trace["rows"], capture["trials"], strict=True)):
        path = states / f"{i:02d}.npy"
        require(
            c["index"] == i
            and c["split"] == r["split"]
            and c["tokens"] == len(r["trace"])
            and hashlib.sha256(path.read_bytes()).hexdigest() == c["sha256"],
            "capture mismatch",
        )
        values = np.load(path, allow_pickle=False)
        require(
            values.shape == (c["tokens"], 2, hidden.DIM)
            and values.dtype == np.float16
            and np.isfinite(values).all(),
            "invalid capture",
        )
        # State i predicts confirmed token i. Its label is token i+1.
        rows.append(dict(r, states=np.ascontiguousarray(values[:-1, idx, :])))
    return rows, trace["sha256"], digest


def labels(rows):
    targets = [x for r in rows for x in r["trace"][1:]]
    counts = Counter(t[0] for t in targets)
    classes = np.array([k for k, _ in counts.most_common(hidden.CLASSES)], dtype=np.int32)
    index = {k: i for i, k in enumerate(classes)}
    y = np.zeros((len(targets), hidden.CLASSES), dtype=np.float32)
    for i, (target, ids, gaps) in enumerate(targets):
        # Blend the greedy successor with the teacher's top-32 distribution.
        prob = np.exp(np.asarray(gaps) / 100)
        for t, p in zip(ids, prob / prob.sum(), strict=True):
            if t in index:
                y[i, index[t]] += 0.4 * p
        if target in index:
            y[i, index[target]] += 0.6
    return classes, y


def fit_head(rows):
    classes, y = labels(rows)
    x = np.concatenate([r["states"] for r in rows]).astype(np.float32)
    mean = x.mean(axis=0)
    scale = 1 / np.maximum(x.std(axis=0), 1e-5)
    z = hidden.normalize(x, mean, scale).reshape(len(y), -1)
    # Dual ridge regression keeps the linear system smaller than the
    # concatenation of both 6656-channel hidden states.
    gram = z @ z.T
    gram.flat[:: len(y) + 1] += 0.35 * mean.shape[0]
    dual = solve(gram, y, assume_a="pos", overwrite_a=True)
    return {"classes": classes, "mean": mean, "scale": scale, "head": dual.T @ z}


def examples(rows, table, vocab, head):
    classes = head["classes"]
    for r in rows:
        ids = list(r["ids"])
        start = len(ids)
        states = hidden.normalize(r["states"].astype(np.float32), head["mean"], head["scale"])
        logits = states.reshape(len(states), -1) @ head["head"].T
        keys = hidden.unit(states[:, :, :: hidden.STRIDE].reshape(len(states), -1))
        for i, scores in enumerate(logits):
            ids.append(r["trace"][i][0])
            tokens, x = hidden.candidates(table, vocab, ids, start, keys[: i + 1], classes, scores)
            yield x, (np.asarray(tokens) == r["trace"][i + 1][0]).astype(np.float32)


def policy_cost(row, kernels):
    return sum(k["seconds"] * row.get(f"batch{k['width']}", 0) for k in kernels)


def evaluate(dev, model, *, second_head=None, third_head=None):
    # Compute each first guess once using its own causal prefix. The
    # second and third guesses have no access to later teacher states.
    paths = []
    for r in dev:
        ids = list(r["ids"])
        start = len(ids)
        tokens = [x[0] for x in r["trace"]]
        state = model.session()
        later = {d: m.session() for d, m in ((1, second_head), (2, third_head)) if m is not None}

        # Offset the generated prefix exactly as in the shifted training rows.
        (head2, start2), (head3, start3) = [
            (later[d], start + d) if d in later else (model.fallback, start) for d in (1, 2)
        ]
        guesses = []
        for i, raw in enumerate(r["states"]):
            ids.append(tokens[i])
            state.append(raw[None])
            for session in later.values():
                # All three forecasts see the same last confirmed row.
                session.append(raw[None])
            first, p = state.predict(ids, start)
            continuation = (0, 0, 0)
            if p >= min(WIDE) and len(tokens) - i >= 5:
                second, q = head2.predict([*ids, first], start2)
                third, _ = head3.predict([*ids, first, second], start3)
                continuation = second, third, p * q
            guesses.append((first, p, *continuation))
        paths.append((tokens[1:], guesses))
    sweep = []
    for threshold in THRESHOLDS:
        for wide in WIDE:
            row = Counter()
            for tokens, guesses in paths:
                i = 0
                while i < len(tokens):
                    n = len(tokens) - i
                    proposal = []
                    if n > 1:
                        first, p, second, third, joint = guesses[i]
                        if p >= threshold:
                            proposal = (
                                [first, second, third] if n >= 4 and joint >= wide else [first]
                            )
                    size = len(proposal) + 1
                    emitted, hits = fit.spec.accept(proposal, tokens[i : i + size], chat.EOS)
                    row[f"batch{size}"] += 1
                    row["accepted"] += hits
                    row["drafted"] += len(proposal)
                    row["tokens"] += len(emitted)
                    i += len(emitted)
            sweep.append(dict(row, threshold=threshold, wide=wide))
    return sweep


def parameters(rows, vocab, base):
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    torch.manual_seed(17)
    samples = []
    for i in range(5):
        other = [r for j, r in enumerate(train) if j % 5 != i]
        table = draft.unpack(fit.distributions(other))
        samples.extend(examples(train[i::5], table, vocab, fit_head(other)))
    head = fit_head(train)
    weights, stats = fit.train_ranker(
        *fit.tensors(samples), *fit.tensors(examples(dev, base.table, vocab, head))
    )
    arrays = {**head, **{f"w{i}": np.asarray(w, dtype=np.float32) for i, w in enumerate(weights)}}
    return arrays, stats


def train(rows, vocab, base, mode, root, trace_sha):
    arrays, stats = parameters(rows, vocab, base)
    dev = [r for r in rows if r["split"] == "dev"]
    path = root / f"{mode}.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    meta = {
        "format": hidden.FORMAT,
        "sha256": base.target,
        "trace_sha256": trace_sha,
        "kv_bits": 8,
        "layers": mode,
        "fallback_sha256": base.digest,
        "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    manifest = root / f"{mode}.json"
    gl.write(manifest, meta)
    model = hidden.Hidden.load(manifest, base.target, vocab)
    sweep = evaluate(dev, model)
    kernels = json.loads((data.PREV / "profile.json").read_bytes())["kernels"]
    best = min(sweep, key=lambda row: policy_cost(row, kernels))
    profile = {
        "draft_sha256": model.digest,
        "kernels": kernels,
        "threshold": best["threshold"],
        "wide": best["wide"],
    }
    gl.write(root / f"{mode}.profile.json", profile)
    stats.update(
        model=meta,
        draft_sha256=model.digest,
        weight_bytes=path.stat().st_size,
        sweep=sweep,
        selected=best,
        estimated_seconds=policy_cost(best, kernels),
    )
    gl.write(root / f"{mode}.fit.json", stats)
    print(
        mode,
        stats["curve"][stats["selected_epoch"] - 1],
        stats["dev_covered"],
        best,
        stats["estimated_seconds"],
        flush=True,
    )
    return stats


def run(folder, source, states, root):
    sample(folder)
    torch.set_num_threads(3)
    reader = race.mix.Reader(folder)
    vocab, _ = chat.vocabulary(reader.header)
    with (root / "fallback.json").open("xb") as f:
        f.write((data.PREV / "draft.json").read_bytes())
    base = draft.Draft.load(root / "fallback.json", reader.receipt["sha256"], vocab)
    results = {}
    for mode in hidden.LAYERS:
        sample(folder)
        rows, target, trace_sha = read_rows(source, states, root, mode)
        require(base.target == target, "hidden target drift")
        stats = train(rows, vocab, base, mode, root, trace_sha)
        results[mode] = stats["estimated_seconds"]
        del rows
    gl.write(
        root / "selection.json",
        {"costs": results, "selected": min(results, key=results.get), "host": sample(folder)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "source", "states", "root"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.folder, a.source, a.states, a.root)
