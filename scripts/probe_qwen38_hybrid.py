"""Compare PTQ1_0 and mixed scalar precisions on pinned Qwen3.8-27B block zero.

Run python -m scripts.probe_qwen38_hybrid --cache DIR --fetch --output FILE.
All rankings use calibration only. The held-out batch is scored after recipe lock.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import torch
import transformers
from torch import nn
from torch.nn import functional as F

from rotquant.auto_bank import VariantBank
from rotquant.auto_calibration import _seed
from rotquant.auto_search import fingerprint
from scripts.probe_qwen38_block import (
    CALIBRATION,
    FILES,
    HELD_OUT,
    MODEL,
    PREFIX,
    REVISION,
    SITES,
    _calibrate,
    _forward,
    _load,
    _Rows,
    _score,
)

WIDTHS = (2, 3, 4)
BLOCKS = (128, 1024)


def _fit_site(bank, site, module, inputs, check):
    seed = _seed(PREFIX + site, 0, 0)
    rows = 512 if module.in_features > 6144 else 1024
    variants = {key: [] for key in ("t128", "t1024", "w2", "w3", "w4")}
    scores = dict.fromkeys(variants, 0.0)
    energy = 0.0
    for i, weight in enumerate(module.weight.split(rows)):
        check()
        name = f"{site}.{i}"
        part = nn.Linear(module.in_features, weight.shape[0], bias=False, device="meta")
        part.weight = nn.Parameter(weight, requires_grad=False)
        reference_energy = F.linear(inputs, weight).square().sum().item()
        energy += reference_energy
        entries = bank.fit(
            name, part, WIDTHS, seed=seed, group_size=128, activations=inputs, check_budget=check
        )
        entries += [
            bank.fit_ternary(name, part, seed=seed, block=b, activations=inputs, check_budget=check)
            for b in BLOCKS
        ]
        for entry in entries:
            key = f"t{entry.rotation_block}" if entry.format == "ptq1_0" else f"w{entry.bits}"
            variants[key].append(entry)
            scores[key] += entry.score * reference_energy
    return variants, {
        key: {
            "bytes": sum(v.nbytes for v in entries),
            "relative_mse": scores[key] / energy,
            "tiles_sha256": fingerprint([v.key for v in entries]),
        }
        for key, entries in variants.items()
    }


def _fit_inputs(cache, fetch, check):
    layer, calibration, held = _load(cache, fetch)
    source_bytes = 2 * sum(p.numel() for p in layer.parameters())
    fixed = source_bytes - 2 * sum(layer.get_submodule(n).weight.numel() for n in SITES)
    reference, acts = _calibrate(layer, calibration)
    identity = fingerprint(
        [REVISION, calibration[2], "block0-v1", torch.__version__, transformers.__version__]
    )
    bank = VariantBank(cache / "block0-packs", identity)
    variants, table = {}, {}
    for site in SITES:
        variants[site], table[site] = _fit_site(
            bank, site, layer.get_submodule(site), acts[site], check
        )
        print(f"Fitted {site}", flush=True)
    return layer, calibration, held, reference, bank, table, variants, source_bytes, fixed


def _propose(table, fixed, evaluate):
    """Measure one-site damage in context and test the top joint assignments."""
    labels = tuple(table[SITES[0]])
    full = ("w4",) * len(SITES)
    uniform = {tag: (tag,) * len(SITES) for tag in labels}
    prior = ("w3", "w4", "w4", "w4", "w3", "w3")

    def cost(plan):
        return fixed + sum(table[n][b]["bytes"] for n, b in zip(SITES, plan))

    def trit(plan):
        return any(x.startswith("t") for x in plan)

    def loss(plan):
        return evaluate(plan)["relative_mse"]

    for plan in [*uniform.values(), prior]:
        loss(plan)
    marginal = {}
    for i, site in enumerate(SITES):
        for label in labels:
            arm = (*full[:i], label, *full[i + 1 :])
            marginal[site, label] = loss(arm) - loss(full)

    ranking = sorted(
        (sum(marginal[n, b] for n, b in zip(SITES, plan)), cost(plan), plan)
        for plan in itertools.product(labels, repeat=len(SITES))
    )
    budgets = {"w2": cost(uniform["w2"]), "w3": cost(uniform["w3"]), "w34": cost(prior)}
    candidates = {prior, *uniform.values()}
    for cap in budgets.values():
        for use_trits in (False, True):
            feasible = (
                plan for _, size, plan in ranking if size <= cap and trit(plan) == use_trits
            )
            candidates.update(itertools.islice(feasible, 5))
    results = {**uniform, "prior_w34": prior}
    for name, cap in budgets.items():
        for use_trits in (False, True):
            eligible = [p for p in sorted(candidates) if cost(p) <= cap and trit(p) == use_trits]
            results[f"{name}_{'hybrid' if use_trits else 'scalar'}"] = min(
                eligible, key=lambda p: (loss(p), cost(p), p)
            )
    return results, budgets


@torch.no_grad()
def run(cache, fetch):
    torch.set_num_threads(4)
    start = time.monotonic()

    def check():
        if time.monotonic() - start > 180:
            raise TimeoutError("time limit reached, completed tiles can be reused")

    layer, calibration, held, reference, bank, table, variants, source_bytes, fixed = _fit_inputs(
        cache, fetch, check
    )
    expected = _forward(layer, held)
    modules = {}
    measurements = {}

    def evaluate(plan):
        check()
        if plan not in measurements:
            for site, label in zip(SITES, plan):
                key = (site, label)
                if key not in modules:
                    rows = _Rows(bank.load(v) for v in variants[site][label]).eval()
                    for part in rows:
                        if label.startswith("t"):
                            part.enable_fallback()
                        else:
                            part._fp_cache = part.qweight.dequantize().float()
                            part.fallback = True
                    modules[key] = rows
                layer.set_submodule(site, modules[key])
            measurements[plan] = _score(_forward(layer, calibration), reference)
            if not math.isfinite(measurements[plan]["relative_mse"]):
                raise ValueError("invalid reconstruction loss")
            if len(measurements) % 10 == 0:
                print("Calibration probes", len(measurements), flush=True)
        return measurements[plan]

    plans, budgets = _propose(table, fixed, evaluate)
    print("Locked", plans, flush=True)
    modules.clear()
    replay = {}
    installed = {}
    for plan in dict.fromkeys(plans.values()):
        check()
        for site, label in zip(SITES, plan):
            if installed.get(site) != label:
                layer.set_submodule(site, _Rows(bank.load(v) for v in variants[site][label]).eval())
                installed[site] = label
        stored = fixed + sum(table[n][b]["bytes"] for n, b in zip(SITES, plan))
        replay[plan] = {
            "recipe": dict(zip(SITES, plan)),
            "tensor_bytes": stored,
            "compression": source_bytes / stored,
            "calibration": measurements[plan],
            "held_out": _score(_forward(layer, held), expected),
        }
        print(plan, stored, replay[plan]["held_out"]["relative_mse"], flush=True)

    return {
        "model": MODEL,
        "revision": REVISION,
        "layer": 0,
        "source_block_bytes": source_bytes,
        "retained_bf16_bytes": fixed,
        "files": FILES,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "execution": "FP32 CPU with four threads",
        "scope": "One Gated DeltaNet block. No model-level perplexity or throughput measurement.",
        "formats": "t128 and t1024 are rotated ternary PTQ1_0 with FP16 scales per 128. "
        "w2, w3, w4 use 128-wide FWHT, 8-bit scales and Gaussian scalar codes.",
        "calibration": {
            "prompts": CALIBRATION,
            "ids": calibration[2],
            "tokens": int(calibration[1].sum()),
        },
        "held_out": {"prompts": HELD_OUT, "ids": held[2], "tokens": int(held[1].sum())},
        "selection": "Single-site block error relative to W4 ranks combinations. "
        "Screen up to five per cap and family jointly, plus controls. "
        "Lock using calibration only, then reload packed tiles to score held-out text.",
        "budgets": budgets,
        "projection_scores": table,
        "sites": SITES,
        "calibration_trials": [{"choices": k, **v} for k, v in measurements.items()],
        "results": {key: replay[plan] for key, plan in plans.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    args.cache.mkdir(exist_ok=True, parents=True)
    result = run(args.cache, args.fetch)
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
