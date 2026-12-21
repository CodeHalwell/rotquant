"""Batch Bayesian search for size-neutral routed gains on a direct Qwen4 model.

The first eight points include the original and gain-only controls. Competing
searches share these measurements and receive the same number of further
queries. CPU screening scales the routed contribution without rounding. Only
a separate packed replay on different documents can establish a model score.
"""

import argparse
import itertools
import json
import math
import re
import time
from pathlib import Path

import torch

from rotquant import bayes
from rotquant.moe_cuda import route, shared
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

START = 16
COUNT = 8
SEED = 17
MAX_FOLLOWUPS = 8
INITIAL = (
    (0, 1, 1, 1),
    (1, 1, 1, 1),
    (0, 1.35, 1.35, 1.35),
    (1, 1.1, 1.1, 1.1),
    (1, 1.2, 1.2, 1.2),
    (1.5, 1.0, 1.1, 1.2),
    (0.5, 1.2, 1.1, 1.0),
    (1.25, 1.1, 1.2, 1.0),
)


def pool():
    levels = (0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35)
    slopes = (0, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2)
    grid = itertools.product(slopes, levels, levels, levels)
    return {f"p{i:04d}": v for i, v in enumerate(dict.fromkeys([*INITIAL, *grid]))}


def propose(grid, scores, method, count, seed=SEED):
    """Batch proposals with an optimistic constant liar to discourage duplicates."""
    if method not in {"bayes", "random"} or not scores or not 1 <= count <= len(grid) - len(scores):
        raise ValueError("Invalid method or batch")
    seen = {k: v["nll"] for k, v in scores.items()}
    batch = []
    for _ in range(count):
        pick = bayes.suggest if method == "bayes" else bayes.random_suggest
        key = pick(grid, seen, seed=seed)
        batch.append(key)
        seen[key] = min(seen.values())
    return batch


def advance(layer, mlp, tokens, hidden, multipliers):
    """Run each document independently. Index factors after router normalisation."""
    router = mlp["gate.weight"].float()
    fixed = [mlp[key].float() for key in tr.SHARED]
    experts = screen.batched._DeviceOriginal(mlp, "cpu")
    batch, length = tokens.shape

    def callback(x):
        ids, scores = route(x, router)
        factor = multipliers[:, None, :].expand(-1, length, -1).reshape(batch * length, -1)
        return experts(x, ids, scores * factor.gather(1, ids)) + shared(x, fixed)

    return layer(hidden, tokens, callback)


@torch.inference_mode()
def measure(base, manifest, tokens, grid, keys, gains, batch=16, *, native_threads=None):
    from scripts.qwen4_gain_export import coefficients

    cfg = manifest["config"]
    t = time.monotonic()
    body, table = screen.body_and_table(base, manifest, tokens)
    factors = torch.stack([coefficients(gains, grid[k]) for k in keys])
    ids = tokens.repeat(len(keys), 1)
    hidden = body.pop("embed_tokens.weight")[ids].float().repeat(1, 1, cfg["hc_count"])
    for i in range(40):
        state = screen.layer_state(body, i, table)
        layer = screen.batched.make_layer(cfg, i, state, device="cpu")
        mlp = screen.unpack(base, manifest, i, native_threads=native_threads)
        weights = factors[:, i].repeat_interleave(len(tokens), dim=0)
        hidden = torch.cat(
            [
                advance(layer, mlp, docs, x, w)
                for docs, x, w in zip(
                    ids.split(batch), hidden.split(batch), weights.split(batch), strict=True
                )
            ]
        )
        if not torch.isfinite(hidden).all():
            raise ValueError("Non-finite hidden state")
        del layer, mlp, state
        if i < 3 or (i + 1) % 4 == 0:
            print("Layers", i + 1, "elapsed", round(time.monotonic() - t, 2), flush=True)
    tail = screen.final_state(body)
    del body
    scores = {}
    for name, states in zip(keys, hidden.split(len(tokens)), strict=True):
        per_doc = []
        for doc, state in zip(tokens, states, strict=True):
            z = screen.finish(cfg, tail, state, device="cpu")[:-1]
            nll = -z.log_softmax(-1).gather(1, doc[1:, None]).double().mean()
            if not torch.isfinite(nll):
                raise ValueError("Non-finite loss")
            per_doc.append(float(nll))
            del z
        value = math.fsum(per_doc) / len(per_doc)
        scores[name] = {
            "profile": list(grid[name]),
            "nll": value,
            "ppl": math.exp(value),
            "per_document_nll": per_doc,
        }
        print(name, grid[name], round(math.exp(value), 5), flush=True)
    return scores


def _settings(grid, base_pin, recovery_pin, queries, seed):
    if (
        type(queries) is not int
        or not 1 <= queries <= 8
        or type(seed) is not int
        or seed < 0
        or any(
            not isinstance(p, str) or not re.fullmatch("[a-f0-9]{64}", p)
            for p in (base_pin, recovery_pin)
        )
        or base_pin == recovery_pin
    ):
        raise ValueError("Expected pinned models and bounded search settings")
    return {
        "format": "qwen4-gain-search-v1",
        "source_sha256": tr.SOURCE,
        "base": base_pin,
        "recovery": recovery_pin,
        "split": "development",
        "dev_sha256": stream.RECORDS,
        "start": START,
        "documents": COUNT,
        "scored_tokens": COUNT * 127,
        "seed": seed,
        "queries_per_method": queries,
        "pool_size": len(grid),
        "initial": list(grid)[: len(INITIAL)],
        "proxy": True,
        "quality_passed": None,
        "promoted": False,
    }


def _summary(settings, groups, scores):
    initial = settings["initial"]
    best = {
        method: min(initial + keys, key=lambda k: scores[k]["nll"])
        for method, keys in groups.items()
    }
    return {
        **settings,
        "groups": groups,
        "leaders": best,
        "scores": scores,
        "selected": min(scores, key=lambda k: scores[k]["nll"]),
    }


def next_batch(data):
    """Pool the measured development points only after the equal-budget comparison."""
    if len(data.get("followups", [])) >= MAX_FOLLOWUPS:
        return []
    return propose(pool(), data["scores"], "bayes", data["queries_per_method"], data["seed"])


def _extend(data, batch, measured):
    if not batch or set(batch) != measured.keys() or set(batch).intersection(data["scores"]):
        raise ValueError("Invalid follow-up measurements")
    scores = {**data["scores"], **{key: measured[key] for key in batch}}
    # Preserve the two head-to-head leaders. Pooled trials have a separate budget.
    return {
        **data,
        "scores": scores,
        "selected": min(scores, key=lambda k: scores[k]["nll"]),
        "followups": [*data.get("followups", []), batch],
    }


def read_selection(path, sha256):
    """Reproduce the proposals and rankings from the pinned development result."""
    if path.is_symlink() or path.stat().st_size > 2**20:
        raise ValueError("Expected a small search receipt")
    raw = path.read_bytes()
    if tr.prep._sha(raw) != sha256:
        raise ValueError("Wrong search digest")
    data = json.loads(raw, object_pairs_hook=tr.budgeter.audit_model._unique)
    if not isinstance(data, dict) or not isinstance(data.get("scores"), dict) or not data["scores"]:
        raise ValueError("Expected a search receipt with scores")
    grid = pool()
    settings = _settings(
        grid,
        data.get("base"),
        data.get("recovery"),
        data.get("queries_per_method"),
        data.get("seed"),
    )
    scores = data["scores"]
    if (
        any(type(data.get(k)) is not type(v) or data.get(k) != v for k, v in settings.items())
        or "quality_passed" not in data
        or not set(settings["initial"]).issubset(scores)
    ):
        raise ValueError("Unexpected search protocol")
    for key, score in scores.items():
        if key not in grid or not isinstance(score, dict):
            raise ValueError("Unknown point")
        values = score.get("per_document_nll")
        if (
            not isinstance(values, list)
            or len(values) != COUNT
            or set(score) != {"per_document_nll", "nll", "ppl", "profile"}
            or any(
                type(v) not in (float, int) or not math.isfinite(v) or v < 0
                for v in [*values, score["nll"], score["ppl"]]
            )
            or not isinstance(score["profile"], list)
            or any(type(v) not in (int, float) for v in score["profile"])
            or score["profile"] != list(grid[key])
            or score["nll"] != math.fsum(values) / COUNT
            or score["ppl"] <= 0
            or not math.isclose(score["nll"], math.log(score["ppl"]), abs_tol=1e-12, rel_tol=1e-12)
        ):
            raise ValueError("Inconsistent profile or scores")
    initial = {k: scores[k] for k in settings["initial"]}
    groups = {
        m: propose(grid, initial, m, settings["queries_per_method"], settings["seed"])
        for m in ("bayes", "random")
    }
    keys = dict.fromkeys([*initial, *groups["bayes"], *groups["random"]])
    followups = data.get("followups", [])
    if (
        not keys.keys() <= scores.keys()
        or not isinstance(followups, list)
        or len(followups) > MAX_FOLLOWUPS
    ):
        raise ValueError("Incomplete or unbounded search")
    expected = _summary(settings, groups, {k: scores[k] for k in keys})
    for batch in followups:
        if batch != next_batch(expected) or not set(batch) <= scores.keys():
            raise ValueError("Unexpected follow-up proposals")
        expected = _extend(expected, batch, {key: scores[key] for key in batch})
    if data != expected:
        raise ValueError("Unexpected proposals or ranking")
    return expected


def run(
    base,
    base_pin,
    recovery,
    recovery_pin,
    records,
    output,
    *,
    queries=4,
    seed=SEED,
    native_threads=None,
    resume=None,
    resume_pin=None,
):
    from scripts.qwen4_gain_export import validated_gains

    grid = pool()
    settings = _settings(grid, base_pin, recovery_pin, queries, seed)
    if tr.sha(records) != stream.RECORDS:
        raise ValueError("Expected pinned development data")
    if (resume is None) != (resume_pin is None):
        raise ValueError("Supply both the previous search result and its digest")
    prior = None
    if resume is not None:
        prior = read_selection(resume, resume_pin)
        if any(prior[k] != v for k, v in settings.items()):
            raise ValueError("Search settings changed between batches")
        batch = next_batch(prior)
        if not batch:
            raise ValueError("Follow-up budget exhausted")
    if any(output.resolve().is_relative_to(p.resolve()) for p in (base, recovery)):
        raise ValueError("Choose a separate experiment directory")
    tokens = screen.windows(records, START, COUNT)
    gains = validated_gains(base, base_pin, recovery, recovery_pin)
    manifest = tr.verify(base, base_pin)
    initial = settings["initial"]
    output.mkdir(parents=True)
    tr.write(output / "settings.json", settings)
    if prior is not None:
        tr.write(output / "proposals.json", {"resume_sha256": resume_pin, "pooled": batch})
        print("Follow-up", batch, flush=True)
        measured = measure(
            base, manifest, tokens, grid, batch, gains, native_threads=native_threads
        )
        return tr.write(output / "search.json", _extend(prior, batch, measured))
    print("Initial", initial, flush=True)
    scores = measure(base, manifest, tokens, grid, initial, gains, native_threads=native_threads)
    tr.write(output / "initial.json", scores)
    groups = {
        method: propose(grid, scores, method, queries, seed) for method in ("bayes", "random")
    }
    tr.write(output / "proposals.json", groups)
    batch = list(dict.fromkeys(itertools.chain.from_iterable(groups.values())))
    print("Proposed", groups, flush=True)
    scores.update(
        measure(base, manifest, tokens, grid, batch, gains, native_threads=native_threads)
    )
    return tr.write(output / "search.json", _summary(settings, groups, scores))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "recovery", "output", "records"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("base-pin", "recovery-pin"):
        cli.add_argument("--" + name, required=True)
    cli.add_argument("--queries", type=int, default=4)
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--native-threads", type=int, choices=range(1, 65))
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--resume-pin")
    print(run(**vars(cli.parse_args())))
