"""Offline width-selection diagnostics. No timing claims or use in live decoding."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import glimmer_hidden_fit as fit
from scripts.glimmer_hidden_report import base, training
from scripts.glimmer_spec import accept
from scripts.glimmer_trials import chat, gl
from scripts.verify_shortlist_experts import require


def optimal(tokens, guesses, costs):
    """Shortest verification path given hindsight about matches at every position."""
    n = len(tokens)
    require(n == len(guesses) and not set(tokens[:-1]).intersection(chat.EOS), "invalid suffix")
    best = [0.0] * (n + 1)
    choices = [None] * n
    for i in reversed(range(n)):
        options = []
        for width, seconds in costs.items():
            if i + width <= n:
                proposal = guesses[i][: width - 1]
                emitted, _ = accept(proposal, tokens[i : i + width], chat.EOS)
                options.append((seconds + best[i + len(emitted)], width, len(emitted)))
        best[i], width, emitted = min(options)
        choices[i] = width, emitted
    counts = Counter()
    i = 0
    while i < n:
        width, emitted = choices[i]
        counts[f"batch{width}"] += 1
        counts["tokens"] += emitted
        i += emitted
    return counts


def inputs(folder, source, states, root):
    scores = training(root)
    mode = base.read(root, "selection")["selected"]
    rows, target, _ = fit.read_rows(source, states, root, mode)
    # Only the pinned tokenizer is needed. Avoid paging in the projection data.
    with (folder / "model.rqmx").open("rb") as f:
        f.seek(40)
        vocab, _ = chat.vocabulary(f.read(gl.hub.load(gl.KEY)["data_offset"]))
    model = fit.hidden.Hidden.load(root / (mode + ".json"), target, vocab)
    kernels = base.read(root, mode + ".profile")["kernels"]
    return rows, model, kernels, scores[mode]


def diagnose(folder, source, states, root):
    rows, model, kernels, score = inputs(folder, source, states, root)
    costs = {k["width"]: k["seconds"] for k in kernels}
    dev = [r for r in rows if r["split"] == "dev"]
    policy = score["policy"]
    require(policy in fit.evaluate(dev, model), "development replay drift")
    counts = {
        "chosen": policy,
        "best_width": Counter(),
        "perfect_first": Counter(),
        "perfect_all": Counter(),
    }
    for r in dev:
        tokens = [t[0] for t in r["trace"]]
        ids = list(r["ids"])
        start = len(ids)
        state = model.session()
        proposals = []
        corrected = []
        for i, raw in enumerate(r["states"]):
            ids.append(tokens[i])
            state.append(raw[None])
            first, _ = state.predict(ids, start)
            # After a first-token mismatch, the other two guesses are
            # discarded. Evaluate the fallback only on a matching first token.
            second, _ = model.fallback.predict([*ids, tokens[i + 1]], start)
            third, _ = model.fallback.predict([*ids, tokens[i + 1], second], start)
            proposals.append([first, second, third])
            corrected.append([tokens[i + 1], second, third])
        suffix = tokens[1:]
        counts["best_width"].update(optimal(suffix, proposals, costs))
        counts["perfect_first"].update(optimal(suffix, corrected, costs))
        counts["perfect_all"].update(
            optimal(suffix, [suffix[i : i + 3] for i in range(len(suffix))], costs)
        )
    result = {}
    for key, row in counts.items():
        require(row["tokens"] == score["positions"], "missing positions")
        seconds = fit.policy_cost(row, kernels)
        result[key] = dict(row, estimated_seconds=seconds, estimated_rate=row["tokens"] / seconds)
    return {"draft_sha256": model.digest, "split": "dev", "kernels": kernels, "scenarios": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "source", "states", "root"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            diagnose(a.folder, a.source, a.states, a.root),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
