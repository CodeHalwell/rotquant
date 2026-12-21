"""Train second and third hidden forecasts, then screen them on teacher traces on CPU."""

import argparse
import json
from pathlib import Path

import torch

from scripts import glimmer_hidden_fit as fit
from scripts.glimmer_hidden_ceiling import inputs
from scripts.verify_shortlist_experts import require


def shifted(row, delay):
    """Row i predicts token i+1+delay given the intervening proposed tokens.

    Training uses the correct interim tokens. At inference the verifier
    discards every later guess as soon as an earlier token fails.
    """
    if delay not in (1, 2) or len(row["states"]) <= delay:
        raise ValueError("Invalid forecast delay")
    return dict(
        row,
        ids=[*row["ids"], *(t[0] for t in row["trace"][:delay])],
        trace=row["trace"][delay:],
        states=row["states"][:-delay],
    )


def screen(folder, source, states, root):
    torch.set_num_threads(2)
    rows, model, kernels, score = inputs(folder, source, states, root)
    dev = [r for r in rows if r["split"] == "dev"]
    mode = next(k for k, v in fit.hidden.LAYERS.items() if v == model.layers)
    heads = {}
    result = {"draft_sha256": model.digest, "split": "dev", "heads": {}, "policies": {}}
    for delay in (1, 2):
        arrays, stats = fit.parameters(
            [shifted(r, delay) for r in rows], model.fallback.vocab, model.fallback
        )
        heads[delay] = fit.hidden.Hidden(model.fallback, arrays, {"layers": mode}, None)
        stats["weight_bytes"] = sum(x.nbytes for x in arrays.values())
        result["heads"][delay + 1] = stats
    for key, use2, use3 in (
        ("baseline", False, False),
        ("second", True, False),
        ("third", False, True),
        ("both", True, True),
    ):
        sweep = fit.evaluate(
            dev,
            model,
            second_head=heads.get(1) if use2 else None,
            third_head=heads.get(2) if use3 else None,
        )
        best = min(sweep, key=lambda s: fit.policy_cost(s, kernels))
        require(best["tokens"] == score["positions"], "incomplete screen")
        if key == "baseline":
            require(best == score["policy"], "baseline drift")
        result["policies"][key] = dict(
            best, estimated_seconds=fit.policy_cost(best, kernels), sweep=sweep
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "source", "states", "root"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            screen(a.folder, a.source, a.states, a.root), sort_keys=True, indent=2, allow_nan=False
        )
    )
