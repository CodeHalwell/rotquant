"""Allocate extra precision from original BF16 at fixed layer bytes on fit dispatches."""

import argparse
import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from scripts import qwen4_adaptive_build as prev
from scripts import qwen4_adaptive_check as check
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_projection as proj
from scripts import qwen4_projection_trace as capture
from scripts import qwen4_source_train as tr
from scripts import qwen4_tier as tier

TRACE = "9e2acb8b0919381208ee1f953c6d32255acf505ea16f5eb8e3562dc0152a17b6"
BODY = "0dc7cbef3e31e2a3eeccf752964fe19eb75ff4f3dced8aaf6c700e8dbbd553c0"
PLAN = {
    "format": "qwen4-projection-allocation-v1",
    "source": tr.SOURCE,
    "base": tier.BASE,
    "old_fit": prev.CONFIG,
    "trace": TRACE,
    "fit": capture.FIT,
    "common": 32,
    "specialists": 4,
    "routes_per_expert": 128,
    "old_weight": 0.6,
    "new_weight": 0.4,
    "seed": 139,
    "cost": proj.COST,
    "objective": "dispatch-weighted-output-sse",
}


def optimise(losses, limit, protected):
    """Exact multiple choice knapsack. Each bit buys one precision upgrade."""
    if (
        type(limit) != int
        or limit < 0
        or not protected.issubset(losses)
        or any(
            len(row) != 8 or any(not math.isfinite(v) or v < 0 for v in row)
            for row in losses.values()
        )
    ):
        raise ValueError("Invalid loss grid or budget")
    dp = {0: (0.0, ())}
    for e, row in losses.items():
        nxt = {}
        for cost, (loss, choices) in dp.items():
            for mask, value in enumerate(row):
                n = cost + mask.bit_count()
                if n > limit or (e in protected and (not mask or value >= row[0])):
                    continue
                score = loss + value
                if n not in nxt or score < nxt[n][0]:
                    nxt[n] = (score, (*choices, mask))
        dp = nxt
    if not dp:
        raise ValueError("Infeasible specialist budget")
    used = min(dp, key=lambda n: (dp[n][0], n))
    return dict(zip(losses, dp[used][1], strict=True))


def mass(ids, scores):
    values = torch.bincount(ids.flatten(), weights=scores.square().flatten(), minlength=256)
    return values / values.sum()


def inputs(base, run, i):
    x, ids, scores, pin = prev.load_trace(base, i)
    y, more, confidence = capture.load(run / "traces", i, TRACE)
    ids, scores = ids[: prev.N], scores[: prev.N]
    n = capture.FIT * capture.WIDTH
    more, confidence = more[:n], confidence[:n]
    old = mass(ids, scores)
    weight = mass(more, confidence)
    group = torch.arange(n) // capture.WIDTH % 4
    freq = torch.stack([mass(more[group == k], confidence[group == k]) for k in range(4)])
    pooled = PLAN["old_weight"] * old + PLAN["new_weight"] * weight
    common = pooled.argsort(descending=True, stable=True)[: PLAN["common"]].tolist()
    families = []
    for row in freq:
        specialised = (row > 2 * old) & (row > 1 / 512)
        ranked = row.masked_fill(~specialised, 0).argsort(descending=True, stable=True)
        families.append([int(e) for e in ranked[: PLAN["specialists"]] if specialised[e]])
    chosen = capture.sample_rows()[: capture.FIT * capture.SAMPLES]
    selected = sorted(set(common).union(*families))
    return (
        torch.cat([x[: prev.N], y[: len(chosen)]]),
        torch.cat([ids, more[chosen]]),
        torch.cat([scores, confidence[chosen]]),
        pooled,
        families,
        selected,
        {
            "previous": pin,
            "new": tr.sha(run / "traces" / f"layer{i:02}.json"),
            "prior_active": int((old > 0).sum()),
            "combined_active": int(((old + weight) > 0).sum()),
        },
    )


def measure(x, coef, true, quant):
    """All eight SwiGLU choices share the exact same input rows and reference."""

    def linear(a, w):
        return F.linear(a, w)

    gate, up, down = true
    expected = linear(F.silu(linear(x, gate)) * linear(x, up), down)
    frames = []
    choices = []
    for t, q in zip(true, quant, strict=True):
        packed = proj.bits.encode((t - q).unsqueeze(0))
        frames.append(packed)
        choices.append((q, q + proj.bits.decode(*packed)[0]))
    g = [F.silu(linear(x, w)) for w in choices[0]]
    u = [linear(x, w) for w in choices[1]]
    costs = [0.0] * 8
    for a in range(4):
        h = g[a & 1] * u[a >> 1]
        for b in range(2):
            diff = linear(h, choices[2][b]) - expected
            costs[a + 4 * b] = float((diff.square().sum(1) * coef).sum())
    return costs, frames


def build_one(base, model, run, cache, inventory, i, threads):
    key = f"layer{i:02}"
    src = model / (key + ".safetensors")
    header, packed = proj.raw_header(src)
    limit = proj.capacity(packed)
    x, ids, scores, pooled, families, selected, stats = inputs(base, run, i)
    raw = load_file(src)
    actual = []
    decoded = []
    for k, role in zip(tr.ROLES, (mixed.rec.GATE, mixed.rec.DOWN), strict=True):
        name = f"{tr.prep.PREFIX}{i}.mlp.{role}"
        actual.append(tr.prep.tensor(cache, inventory[name])[selected].float())
        decoded.append(mixed.iq.dequantize(raw[k][selected], mixed.kinds(i)[k], threads=threads))
    trials = {}
    frames = {}
    rng = torch.Generator().manual_seed(PLAN["seed"] + i)
    for j, e in enumerate(selected):
        slots = (ids == e).nonzero()
        if not len(slots):
            continue
        sel = slots[torch.randperm(len(slots), generator=rng)[: PLAN["routes_per_expert"]]]
        rows, col = sel.T
        coeff = scores[rows, col].square() * torch.where(
            rows < prev.N,
            PLAN["old_weight"] / prev.N,
            PLAN["new_weight"] / (capture.FIT * capture.SAMPLES),
        )
        coeff = pooled[e] * (coeff / coeff.sum())
        t = (*actual[0][j].chunk(2, 0), actual[1][j])
        q = (*decoded[0][j].chunk(2, 0), decoded[1][j])
        trials[e], frames[e] = measure(x[rows], coeff, t, q)
    protected = set()
    for ranked in families:
        viable = [e for e in ranked if e in trials and min(trials[e][1:]) < trials[e][0]]
        if viable:
            protected.add(max(viable, key=lambda e: trials[e][0] - min(trials[e][1:])))
    choices = optimise(trials, limit, protected)
    changes = {
        k: {e: frames[e][b] for e, m in choices.items() if m & (1 << b)}
        for b, k in enumerate(proj.ROLES)
    }
    layer = proj.write_layer(
        src, run / "patches" / (key + ".safetensors"), i, header, packed, changes
    )
    return {
        "layer": layer,
        "input": stats,
        "plan": tr.sha(run / "allocation.json"),
        "protected": sorted(protected),
        "families": families,
        "capacity": limit,
        "df11_bytes": len(packed),
        "choices": choices,
        "trials": trials,
        "before": sum(row[0] for row in trials.values()),
        "after": sum(row[choices[e]] for e, row in trials.items()),
        "counts": {k: len(v) for k, v in changes.items()},
    }


@torch.inference_mode()
def build(base, run, cache, threads):
    start = time.monotonic()
    check._pin(run / "traces/config.json", TRACE)
    check._pin(cache / "sources.json", tr.SOURCE)
    inventory = tr._read(cache / "sources.json")["inventory"]
    model, _, _, _, _ = tier.runtime.load(base / "refined/study/frozen", tier.BASE)
    folder = run / "patches"
    folder.mkdir(exist_ok=True)
    recipe = run / "allocation.json"
    if not recipe.exists():
        trace.write(recipe, PLAN)
    if tr._read(recipe) != PLAN:
        raise ValueError("Changed experiment")
    records = []
    for i in range(40):
        key = f"layer{i:02}"
        mixed.wait_for(run / "traces" / (key + ".json"), start + 7200)
        receipt = folder / (key + ".json")
        if not receipt.exists():
            trace.write(receipt, build_one(base, model, run, cache, inventory, i, threads))
        row = tr._read(receipt)
        if (
            row["plan"] != tr.sha(recipe)
            or row["input"]["new"] != tr.sha(run / "traces" / receipt.name)
            or row["layer"]["index"] != i
        ):
            raise ValueError("Mismatched projection experiment")
        tr._verified(folder / (key + ".safetensors"), row["layer"])
        records.append(tr.sha(receipt))
        print(
            "Projections",
            i,
            row["counts"],
            round(row["after"] / row["before"], 5),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    return trace.write(run / "patches.json", {"plan": tr.sha(recipe), "receipts": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "run", "cache"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(build(**vars(args)))
