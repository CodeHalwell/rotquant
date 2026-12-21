"""Retrospective, equal-query comparison on an existing Qwen4 development grid.

The per-document archive contains five logit settings per expensive forward.
Count full forwards separately so a cheaper calibration is not oversold.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from rotquant import bayes
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr


def grid(path, records, pin):
    if tr.sha(records) != stream.RECORDS:
        raise ValueError("Wrong development input")
    meta = tr._read(path / "summary.json")
    if (
        meta["manifest_sha256"] != pin
        or meta["dev_sha256"] != screen.blind.RECORDS["dev"]
        or meta["start"] != 16
        or meta["documents"] != 16
        or meta["quality_passed"] is not None
    ):
        raise ValueError("Expected the 16-document Qwen4 development screen")
    scores = meta["ppl_by_routed_gain_then_logit_gain"]
    expected = screen.windows(records, start=16, count=16)
    coords, loss, files = {}, {}, {}
    for gain in (0.9, 1.0, 1.1, 1.2, 1.35):
        file = path / f"gain{gain}.safetensors"
        data = load_file(file)
        files[file.name] = tr.sha(file)
        if not torch.equal(expected, data["tokens"]) or data["nll"].shape != (16, 5, 127):
            raise ValueError("Changed tokens or incomplete screen")
        v = data["nll"].double().mean(-1)
        for i, temperature in enumerate((0.8, 0.9, 1.0, 1.1, 1.2)):
            key = f"{gain}/{temperature}"
            values = v[:, i]
            if (
                not torch.isfinite(values).all()
                or (values < 0).any()
                or not math.isclose(
                    math.exp(float(values.mean())),
                    scores[str(gain)][str(temperature)],
                    rel_tol=1e-7,
                )
            ):
                raise ValueError("Inconsistent cached losses")
            coords[key] = [gain, temperature]
            loss[key] = float(values.mean())
    return coords, loss, files


def compare(points, losses, *, seeds=64, initial=4, budgets=(6, 9, 12)):
    if (
        set(points) != set(losses)
        or not budgets
        or not 0 < initial < min(budgets)
        or max(budgets) > len(points)
        or seeds < 1
    ):
        raise ValueError("Need a complete grid and valid search budgets")
    bayes.validate(points, losses)
    results = {}
    optimum = min(losses.values())
    for method in ("bayes", "random"):
        paths = []
        for seed in range(seeds):
            history = {}
            for _ in range(max(budgets)):
                if method == "bayes":
                    key = bayes.suggest(points, history, initial=initial, seed=seed)
                else:
                    key = bayes.random_suggest(points, history, seed=seed)
                if key in history:
                    raise ValueError("Repeated candidate")
                history[key] = losses[key]
            paths.append(list(history))
        summary = {}
        for limit in budgets:
            leaders = [min(path[:limit], key=losses.get) for path in paths]
            regret = np.array([losses[k] - optimum for k in leaders])
            summary[str(limit)] = {
                "hits": sum(int(x == 0) for x in regret),
                "median_ppl_regret_percent": float(np.expm1(np.median(regret)) * 100),
                "mean_ppl_regret_percent": float(np.expm1(regret).mean() * 100),
                "mean_distinct_forwards": float(
                    np.mean([len({points[k][0] for k in path[:limit]}) for path in paths])
                ),
            }
        results[method] = {"summary": summary, "paths": paths}
    for a, b in zip(results["bayes"]["paths"], results["random"]["paths"], strict=True):
        if a[:initial] != b[:initial]:
            raise ValueError("Unequal starting designs")
    return {
        "methods": results,
        "optimum_ppl": math.exp(optimum),
        "seeds": seeds,
        "initial": initial,
        "losses": losses,
        "coordinates": points,
        "budgets": list(budgets),
    }


def matched_forwards(points, losses, *, seeds=64):
    """One costly query scores every logit multiplier on that forward pass."""
    bayes.validate(points, losses)
    if set(points) != set(losses) or any(len(v) != 2 for v in points.values()):
        raise ValueError("Expected the complete gain by temperature grid")
    choices = {}
    for key, (gain, logit) in points.items():
        choices.setdefault(gain, {})[logit] = key
    if (
        len(choices) != 5
        or any(len(row) != 5 for row in choices.values())
        or len({frozenset(row) for row in choices.values()}) != 1
    ):
        raise ValueError("Expected five logit settings at each of five gains")
    winners = {str(gain): min(row.values(), key=losses.get) for gain, row in choices.items()}
    result = compare(
        {str(gain): [gain] for gain in choices},
        {gain: losses[key] for gain, key in winners.items()},
        seeds=seeds,
        initial=2,
        budgets=(3, 4, 5),
    )
    return {**result, "inner_winners": winners}


def replay(path, records, pin, output):
    reference = (
        Path(__file__).resolve().parents[1] / "research/results/qwen4_combinations_2026_12_15.json"
    )
    if tr._read(reference)["screen"] != tr._read(path / "summary.json"):
        raise ValueError("Expected the archived December study")
    points, losses, files = grid(path, records, pin)
    result = {
        "format": "qwen4-replay-search-v1",
        "split": "development",
        "replay": True,
        "manifest_sha256": pin,
        "files": files,
        "documents": 16,
        "start": 16,
        "dev_sha256": stream.RECORDS,
        "quality_passed": None,
        "promoted": False,
        "matched_forwards": matched_forwards(points, losses),
        **compare(points, losses),
    }
    return tr.write(output, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("path", "records", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--pin", required=True)
    print(replay(**vars(cli.parse_args())))
