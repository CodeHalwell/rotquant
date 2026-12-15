"""Diagnostic optimistic replay of one original Qwen4 token's selected experts.

This does not measure sustained GPU-resident generation. A real offloaded step
discovers each layer's routes and transfers those weights first. Replay runs
the same model from the same cache with only those eight slots already on GPU.
"""

from __future__ import annotations

import copy
import statistics
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch

from scripts import qwen4_full_metrics as metrics
from scripts import qwen4_half_experts as half
from scripts.qwen4_speed_recurrent import accelerated


class _Selected(half._HalfExperts):
    """Use the original GEMV and score reduction on the eight slots, in route order."""

    def __init__(self, source, slots):
        self.source = source
        self.slots = slots
        self.gemv = True
        self.clear()

    def clear(self):
        self.gate_up = self.down = self.ids = None

    def _project(self, x, ids):
        if len(x) != 1 or ids.shape != (1, 8) or self.ids is not None:
            raise RuntimeError("Expected one routing decision per layer and step")
        self.ids = ids
        if self.gate_up is None:
            selected = ids.flatten().cpu()
            self.gate_up = self.source.gate_up.index_select(0, selected).to(x)
            self.down = self.source.down.index_select(0, selected).to(x)
        return super()._project(x, self.slots)

    @property
    def selected_bytes(self):
        return self.gate_up.nbytes + self.down.nbytes


def _sources(model, prompt, steps):
    if type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive number of decode steps")
    if not prompt.is_cuda or prompt.ndim != 1 or len(prompt) < 2 or prompt.dtype != torch.long:
        raise ValueError("Expected a CUDA int64 prefill prompt")
    if half.triton is None or not torch.version.cuda:
        raise RuntimeError("Expected NVIDIA CUDA and Triton")
    branches = [getattr(layer.mlp, "branch", None) for layer in model.text.layers]
    if len(branches) != 40 or len({id(b) for b in branches}) != 40:
        raise ValueError("Expected 40 distinct unwrapped HalfMoE branches")
    for b in branches:
        if not isinstance(b, half.HalfMoE) or b.device != prompt.device or not b.experts.offload:
            raise ValueError("Expected all original experts offloaded to CPU")
    return branches


@contextmanager
def _selected(branches, slots):
    banks = []
    with ExitStack() as stack:
        for b in branches:
            stack.callback(setattr, b, "experts", b.experts)
            b.experts = _Selected(b.experts, slots)
            banks.append(b.experts)
        yield banks


def _warmup(router, slots):
    # Compile both actual GEMV specializations outside any measurement.
    x = router.new_zeros((1, 2048))
    gates = half._gemv(x, x.new_zeros((8, 1024, 2048)), slots, True)
    half._gemv(half._activate(gates), x.new_zeros((8, 2048, 512)), slots, False)


@dataclass
class _Trial:
    seconds: float
    token: torch.Tensor
    logits: torch.Tensor
    cache: object
    ids: torch.Tensor


def _trial(model, banks, previous, cache):
    # DynamicCache mutates the recurrent, convolution, PLE and KV states in place.
    current = copy.deepcopy(cache)
    for bank in banks:
        bank.ids = None
    torch.cuda.synchronize()
    start = time.perf_counter()
    token = previous.argmax().reshape(1)
    logits, current = metrics._forward(model, token, current, use_cache=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if any(b.ids is None for b in banks):
        raise RuntimeError("Incomplete routing observation")
    return _Trial(elapsed, token, logits[-1], current, torch.cat([b.ids for b in banks]))


def _compare(real, replay, *, strict):
    # Only matching IDs make the resident slot order valid. Do not report
    # throughput or compare logits from a replay that used the wrong weights.
    mismatch = real.ids != replay.ids
    if mismatch.any():
        layer = int(mismatch.any(dim=1).int().argmax())
        if strict:
            raise RuntimeError(f"Replayed routes diverged at layer {layer}")
        return {"valid": False, "first_route_mismatch": layer}
    if not torch.equal(real.token, replay.token):
        raise RuntimeError("Replay consumed a different token")
    delta = real.logits - replay.logits
    if not torch.isfinite(delta).all():
        raise RuntimeError("Non-finite decode logits")
    same = torch.equal(real.logits.view(torch.int32), replay.logits.view(torch.int32))
    greedy = torch.equal(real.logits.argmax(), replay.logits.argmax())
    if strict and not (same and greedy):
        raise RuntimeError("Warm replay changed logits or greedy token")
    return {
        "valid": True,
        "seconds": replay.seconds,
        "matched_route_ids": real.ids.numel(),
        "bitwise_equal": same,
        "greedy_equal": greedy,
        "max_abs": float(delta.abs().max()),
        "relative_rmse": float(delta.norm() / real.logits.norm().clamp_min(1e-12)),
    }


def _fast(model, banks, previous, cache, real, warmup):
    with accelerated() as counts:
        if warmup:
            _trial(model, banks, previous, cache)
            counts.update(fused=0, fallback=0)
        replay = _trial(model, banks, previous, cache)
    if counts != {"fused": 30, "fallback": 0}:
        raise RuntimeError(f"Unexpected recurrent dispatch {counts}")
    return {**_compare(real, replay, strict=False), "dispatch": counts}


def _step(model, banks, previous, cache, consumed, index, fast_recurrent):
    for bank in banks:
        bank.clear()
    real = _trial(model, banks, previous, cache)
    warm = _trial(model, banks, previous, cache)
    row = {
        "step": index,
        "token": int(real.token),
        "next_token": int(real.logits.argmax()),
        "staged_seconds": real.seconds,
        "staged_expert_bytes": sum(b.selected_bytes for b in banks),
        "warm_replay": _compare(real, warm, strict=True),
    }
    if fast_recurrent:
        row["fast_replay"] = _fast(model, banks, previous, cache, real, index == 1)
    if int(cache.get_seq_length()) != len(consumed):
        raise RuntimeError("Decode mutated the source cache")
    consumed = torch.cat((consumed, real.token))
    if metrics._check_cache(real.cache, consumed) != metrics._check_cache(warm.cache, consumed):
        raise RuntimeError("Replay changed the cache layout")
    print("decode", row, flush=True)
    return row, real.logits, real.cache, consumed


def _summary(durations):
    return {
        "seconds": sum(durations),
        "tokens_per_second": len(durations) / sum(durations),
        "median_ms": 1000 * statistics.median(durations),
    }


@torch.inference_mode()
def profile(model, prompt, steps=32, *, fast_recurrent=False):
    """Time real staging and optimistic graph-free replay, with fresh cache copies."""
    branches = _sources(model, prompt, steps)
    rows = []
    with torch.cuda.device(prompt.device):
        slots = torch.arange(8, device=prompt.device)
        _warmup(branches[0].router, slots)
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits, cache = metrics._forward(model, prompt, use_cache=True)
        torch.cuda.synchronize()
        prefill = time.perf_counter() - start
        print("prefill seconds", prefill, flush=True)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite prefill logits")
        previous = logits[-1].clone()
        del logits
        initial = metrics._check_cache(cache, prompt)
        consumed = prompt
        with _selected(branches, slots) as banks:
            for index in range(1, steps + 1):
                row, previous, cache, consumed = _step(
                    model, banks, previous, cache, consumed, index, fast_recurrent
                )
                rows.append(row)
    report = {
        "scope": "Diagnostic only. Real CPU staging followed by optimistic warm replay "
        "with the same top-eight weights already on GPU and warm n-gram lookups. "
        "Both time argmax and a full one-token forward with Triton GEMV, CUDA synchronized. "
        "Cache copies and validation excluded. Replay cannot generate independently.",
        "prompt_tokens": len(prompt),
        "prefill_seconds": prefill,
        "prefill_tokens_per_second": len(prompt) / prefill,
        "prefill_cache": initial,
        "updates": steps,
        "generated_ids": [row["token"] for row in rows],
        "staged": _summary([row["staged_seconds"] for row in rows]),
        "warm_replay": _summary([row["warm_replay"]["seconds"] for row in rows]),
        "cache": metrics._check_cache(cache, consumed),
        "steps": rows,
    }
    if fast_recurrent and all(r["fast_replay"]["valid"] for r in rows):
        report["fast_replay"] = _summary([row["fast_replay"]["seconds"] for row in rows])
    return report
