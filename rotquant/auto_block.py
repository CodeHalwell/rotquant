"""Small joint precision searches using full decoder block reconstruction."""

from __future__ import annotations

import itertools
import math

from .auto_search import fingerprint, recipe_id, shortlist, size
from .block_train import _primary_tensor, _tree_to, collect_block_calls, find_transformer_blocks


def _options(pool, sites, limit):
    """Sample across the two cheapest non-dominated widths on each site."""
    choices = [pool[n][:2] for n in sites]
    rows = [dict(zip(sites, row)) for row in itertools.product(*choices)]
    rows.sort(key=lambda row: (size(row), recipe_id(row)))
    if len(rows) <= limit:
        return rows
    # Cover the range without spending the entire allowance on tiny recipes.
    return [rows[i * (len(rows) - 1) // (limit - 1)] for i in range(limit)]


def _rotations(table):
    """Keep a candidate for every distinct trit rotation, even at identical cost."""
    pool = shortlist(table)
    for name, options in table.items():
        by_block = {}
        for v in sorted(options, key=lambda v: (v.score, v.key)):
            if v.ternary:
                by_block.setdefault(v.rotation_block, v)
        pool[name] = sorted(
            set(pool[name] + list(by_block.values())), key=lambda v: (v.nbytes, v.score, v.key)
        )
    return pool


def _joint_options(pool, sites, limit, measure, check):
    """Rank joint mixes by measuring each substitution inside the full block.

    Keep separate scalar and ternary proposals at the same cost. Limit the
    product for wide decoders and always remeasure shortlisted combinations.
    """
    choices = [pool[n] for n in sites]
    combinations = math.prod(map(len, choices))
    if combinations <= limit:
        for row in itertools.product(*choices):
            measure(dict(zip(sites, row)))
        return
    high = {n: pool[n][-1] for n in sites}
    low = {n: pool[n][0] for n in sites}
    base = measure(high)
    measure(low)
    marginal = {v.key: 0.0 for v in high.values()}
    # Round robin covers every site before trying another width on a site.
    left = limit - 2
    for index in range(max(map(len, choices)) - 1):
        for n in sites:
            if index >= len(pool[n]) - 1:
                continue
            if not left:
                return
            v = pool[n][index]
            marginal[v.key] = measure(high | {n: v}) - base
            left -= 1
    if not left:
        return

    # Bound CPU work even if a future model exposes a much larger palette.
    rows = [(0.0, 0, False, ())]
    for options in choices:
        check()
        rows = [
            (loss + marginal[v.key], cost + v.nbytes, trits or v.ternary, partial + (v,))
            for loss, cost, trits, partial in rows
            for v in options
        ]
        if len(rows) > 32768:
            rows.sort(key=lambda row: row[1])
            # Keep the best from each adjacent size bucket.
            step = (len(rows) + 8191) // 8192
            rows = [
                min(rows[i : i + step], key=lambda row: row[0]) for i in range(0, len(rows), step)
            ]
    rows.sort(key=lambda row: row[:2])
    caps = {size(low) + (size(high) - size(low)) * k // 4 for k in (1, 2, 3)}
    for bits in (2, 3):
        if all(any(not v.ternary and v.bits == bits for v in options) for options in choices):
            caps.add(
                sum(
                    next(v.nbytes for v in options if not v.ternary and v.bits == bits)
                    for options in choices
                )
            )
    queues = [
        iter([r[3] for r in rows if r[1] <= cap and r[2] == use_trits][:limit])
        for cap in sorted(caps)
        for use_trits in (True, False)
    ]
    for batch in itertools.zip_longest(*queues):
        for proposal in batch:
            if proposal is not None and measure(dict(zip(sites, proposal))) is None:
                return


def block_options(model, table, bank, samples, settings, check, cached, stats):
    """Collect one difficult block's response surface before replacing the model.

    This uses only source inputs and outputs for calibration. Every proposed
    allocation still competes on whole-model selection perplexity.
    """
    if settings.block_trials < 2:
        return []
    pool = _rotations(table)
    candidates = []
    for path, block in find_transformer_blocks(model):
        sites = sorted(n for n in pool if n.startswith(path + "."))
        if not sites or sum(len(pool[n]) > 1 for n in sites) not in range(2, 11):
            continue
        score = sum(pool[n][0].score for n in sites) / len(sites)
        candidates.append((score, path, block, sites))
    if not candidates:
        stats["reason"] = "No eligible block with 2 to 10 variable projections"
        return []
    _, path, block, sites = max(candidates, key=lambda row: (row[0], row[1]))
    stats.update(block=path)
    originals = {n: model.get_submodule(n) for n in sites}
    owners = [id(m) for _, m in model.named_modules(remove_duplicate=False)]
    if any(owners.count(id(layer)) != 1 for layer in originals.values()):
        stats["reason"] = "Block contains shared projections"
        return []
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    calls = None
    loaded = {}
    losses = []

    def compute(plan):
        nonlocal calls
        if calls is None:
            calls = collect_block_calls(
                model,
                [{"input_ids": samples[0]}],
                device,
                [(path, block)],
                max_batches=1,
                storage_dtype=dtype,
            )[path][0]
        for name, choice in plan.items():
            check()
            if choice.key not in loaded:
                layer = bank.load(bank.screening_variant(choice), device)
                if choice.ternary:
                    layer.enable_fallback()
                else:
                    layer._fp_cache = layer.qweight.dequantize().to(layer._fallback_dtype)
                    layer.fallback = True
                loaded[choice.key] = layer
            model.set_submodule(name, loaded[choice.key])
        args = _tree_to(calls.args, device, dtype)
        kwargs = _tree_to(calls.kwargs, device, dtype)
        prediction = _primary_tensor(block(*args, **kwargs)).float()
        reference = calls.output.to(device).float()
        error = (prediction - reference).square().sum() / reference.square().sum().clamp_min(1e-30)
        loss = error.item()
        if not math.isfinite(loss):
            raise ValueError("non-finite block reconstruction error")
        return {"relative_mse": loss}

    measured = {}

    def measure(plan):
        check()
        key = fingerprint(["block-v1", path, recipe_id(plan)])
        if key in measured:
            return measured[key]
        if len(losses) >= settings.block_trials:
            return None
        score = cached(key, lambda: compute(plan))
        measured[key] = score["relative_mse"]
        losses.append((score["relative_mse"], size(plan), plan))
        return score["relative_mse"]

    try:
        if "ternary" in settings.bits:
            _joint_options(pool, sites, settings.block_trials, measure, check)
        else:
            for plan in _options(pool, sites, settings.block_trials):
                measure(plan)
    finally:
        for name, layer in originals.items():
            model.set_submodule(name, layer)
    losses.sort(key=lambda row: row[:2])
    stats["combinations"] = len(losses)
    stats["best_relative_mse"] = losses[0][0]
    return [row[2] for row in losses]
