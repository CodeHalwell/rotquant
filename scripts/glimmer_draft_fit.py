"""Fit a sparse token model and a neural continuation scorer from disjoint teacher chats."""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts import glimmer_draft as draft
from scripts import glimmer_draft_data as data
from scripts import glimmer_spec as spec
from scripts.glimmer_trials import PROMPTS, chat, gl, race


def distributions(rows, support=8):
    """Learn smoothed transitions from the teacher's selected and alternative tokens."""
    counts = defaultdict(Counter)
    soft = defaultdict(Counter)
    for row in rows:
        ids = list(row["ids"])
        for target, top, gaps in row["trace"]:
            for n in range(3):
                key = draft.context(ids, n)
                counts[key][target] += 1
                for token, gap in zip(top, gaps, strict=True):
                    soft[key][token] += math.exp(gap / 100)
            ids.append(target)
    table = {}
    for key, hard in counts.items():
        weights = soft[key]
        total = sum(hard.values())
        mass = sum(weights.values())
        # Rare contexts have too little evidence for a long tail.
        size = support if not key else min(support, (1 + total) * (support // 8))
        candidates = (hard + weights).most_common(size)
        table[key] = [
            [t, hard[t] / total, weights[t] / mass, math.log1p(hard[t]), math.log1p(total)]
            for t, _ in candidates
        ]
    return table


def samples(rows, table, vocab):
    for row in rows:
        ids = list(row["ids"])
        start = len(ids)
        for i, (target, _, _) in enumerate(row["trace"]):
            # The first token is always requested directly from the target.
            if i:
                tokens, x = draft.features(table, ids, start, vocab)
                yield x, (np.asarray(tokens) == target).astype(np.float32)
            ids.append(target)


def tensors(examples):
    xs, ys = zip(*examples, strict=True)
    return (
        torch.from_numpy(np.concatenate(xs)),
        torch.from_numpy(np.concatenate(ys)),
        [len(y) for y in ys],
    )


def fit(train, dev, vocab, support=8):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    examples = []
    # Out-of-fold features avoid memorising an example's own successor.
    for i in range(5):
        other = [r for j, r in enumerate(train) if j % 5 != i]
        table = draft.unpack(distributions(other, support))
        examples.extend(samples(train[i::5], table, vocab))
    x, y, lengths = tensors(examples)
    raw = distributions(train, support)
    a, b, groups = tensors(samples(dev, draft.unpack(raw), vocab))
    weights, stats = train_ranker(x, y, lengths, a, b, groups)
    return raw, weights, stats


def train_ranker(x, y, lengths, a, b, groups):
    model = nn.Sequential(
        nn.Linear(x.shape[1], draft.HIDDEN), nn.Tanh(), nn.Linear(draft.HIDDEN, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    loss = nn.BCEWithLogitsLoss()
    offsets = np.cumsum([0] + groups)
    best = math.inf
    curve = []
    for epoch in range(1, 41):
        for idx in torch.randperm(len(y)).split(1024):
            optimizer.zero_grad()
            error = loss(model(x[idx]).flatten(), y[idx])
            error.backward()
            optimizer.step()
        with torch.no_grad():
            logits = model(a).flatten()
            metric = float(loss(logits, b))
            scores = logits.numpy()
            hits = sum(int(b[i + scores[i:j].argmax()]) for i, j in itertools.pairwise(offsets))
            curve.append({"epoch": epoch, "loss": metric, "hits": hits})
            if metric < best:
                best = metric
                selected = epoch
                weights = [w.tolist() for w in model.parameters()]
    stats = {
        "train_positions": len(lengths),
        "train_candidates": len(y),
        "dev_positions": len(groups),
        "dev_covered": int(b.sum()),
        "selected_epoch": selected,
        "curve": curve,
    }
    return weights, stats


def simulate(dev, model, threshold, wide):
    # A greedy target trace can replay any causal draft. Ignore rows beyond
    # the first mismatch and always count the correction exactly once.
    total = Counter()
    for row in dev:
        ids = list(row["ids"])
        start = len(ids)
        tokens = [x[0] for x in row["trace"]]
        ids.append(tokens[0])
        i = 1
        while i < len(tokens):
            room = len(tokens) - i
            if model is None:
                guess = spec.propose(ids, 4, room, 2)
                guess = guess[: 3 if len(guess) == 3 else 1]
            else:
                guess = model.propose(ids, start, 4, room, threshold, wide)
            size = len(guess) + 1
            emitted, hits = spec.accept(guess, tokens[i : i + size], chat.EOS)
            ids.extend(emitted)
            total[f"batch{size}"] += 1
            total["tokens"] += len(emitted)
            total["accepted"] += hits
            total["proposed"] += len(guess)
            i += len(emitted)
    return dict(total, threshold=threshold, wide=wide)


def run(folder, source, out, support=8):
    gl.glimmer_archive.entropy._destination(out)
    report = out.with_suffix(".fit.json")
    gl.glimmer_archive.entropy._destination(report)
    raw = source.read_bytes()
    block = json.loads(raw)
    reader = race.mix.Reader(folder)
    vocab, _ = chat.vocabulary(reader.header)
    target = reader.receipt["sha256"]
    train = [r for r in block["rows"] if r["split"] == "train"]
    dev = [r for r in block["rows"] if r["split"] == "dev"]
    if (
        block["sha256"] != target
        or block["kv_bits"] != 8
        or tuple(r["prompt"] for r in train) != data.TRAIN
        or tuple(r["prompt"] for r in dev) != data.DEV
        or set(data.TRAIN + data.DEV).intersection(p for p, _ in PROMPTS.values())
    ):
        raise ValueError("Bad teacher or split")
    table, weights, stats = fit(train, dev, vocab, support)
    stats["support"] = support
    export = {
        "format": draft.FORMAT,
        "sha256": target,
        "kv_bits": 8,
        "table": table,
        "weights": weights,
    }
    payload = json.dumps(export, allow_nan=False, separators=(",", ":")).encode()
    model = draft.Draft(export, target, vocab)
    stats.update(
        sha256=target,
        trace_sha256=hashlib.sha256(raw).hexdigest(),
        draft_sha256=hashlib.sha256(payload).hexdigest(),
        draft_bytes=len(payload),
        contexts=len(table),
        parameters=sum(w.size for w in model.weights),
        prompts=[
            {
                "prompt": r["prompt"],
                "split": r["split"],
                "generated": len(r["trace"]),
                "free": r["host"]["free"],
            }
            for r in block["rows"]
        ],
        lookup=simulate(dev, None, None, None),
        sweep=[
            simulate(dev, model, t, w)
            for t in (0, 0.08, 0.15, 0.25, 0.4)
            for w in (0.25, 0.55, 1.0)
        ],
    )
    with out.open("xb") as f:
        f.write(payload)
    gl.write(report, stats)
    print(stats["curve"][stats["selected_epoch"] - 1], stats["lookup"], stats["sweep"][0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--support", type=int, choices=(8, 16, 32), default=8)
    args = p.parse_args()
    run(args.folder, args.source, args.out, args.support)
