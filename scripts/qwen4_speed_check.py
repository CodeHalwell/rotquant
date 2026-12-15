"""Compare two execution paths on the same loaded Qwen4 model, outside timing.

Capture before installing accelerators. Compare after timing, after copying any
timing counters. Only eager prefills observe router dispatch. Decode makes the
same uninstrumented calls as generation, including when replaying CUDA graphs.
"""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from torch import nn

from scripts import qwen4_full_metrics as metrics


def _branches(model):
    # Graph and fused wrappers retain the underlying adapter. A fused wrapper
    # also exposes the same branch through its own forwarding property.
    found = {}
    for m in model.modules():
        b = getattr(m, "branch", m)
        if hasattr(b, "experts"):
            found[id(b)] = b
    if len(found) != metrics._LAYERS:
        raise ValueError("Expected one distinct routed branch per layer")
    return tuple(found.values())


def _storage(t):
    version = None if t.is_inference() else t._version
    return id(t), t.data_ptr(), t.device, t.dtype, t.shape, version


def _weights(model, branches):
    # Avoid re-reading tens of GB or keeping a second model alive. Check the
    # storage of the non-Module expert banks as well as registered weights.
    weights = [*model.parameters(), *model.lm_head.buffers()]
    for b in branches:
        if isinstance(b, nn.Module):
            continue
        weights.extend((b.router, *b.fixed))
        e = b.experts
        target = getattr(e, "target", e)
        for obj in (e, target, getattr(target, "bank", None)):
            if obj is not None:
                weights.extend(t for t in vars(obj).values() if isinstance(t, torch.Tensor))
    return id(model), tuple(map(id, branches)), tuple(map(_storage, weights))


class _Observe(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.experts = experts
        self.call = None

    def forward(self, x, ids, scores):
        if self.call is not None:
            raise RuntimeError("Repeated prefill dispatch")
        self.call = ids, scores
        return self.experts(x, ids, scores)


def _prefill(model, ids, branches):
    with ExitStack() as stack:
        observers = []
        for branch in branches:
            observer = _Observe(branch.experts)
            stack.callback(setattr, branch, "experts", branch.experts)
            branch.experts = observer
            observers.append(observer)
        logits, cache = metrics._forward(model, ids, use_cache=True)
    if any(o.call is None for o in observers):
        raise RuntimeError("Missing prefill dispatch")
    routes, scores = (
        torch.stack(parts).cpu() for parts in zip(*(o.call for o in observers), strict=True)
    )
    if (
        routes.shape != (len(branches), len(ids), 8)
        or scores.shape != routes.shape
        or routes.dtype != torch.long
        or not torch.isfinite(scores).all()
    ):
        raise RuntimeError("Invalid top-eight dispatch")
    return logits, cache, routes, scores


def _states(cache):
    for i, layer in enumerate(cache.layers):
        if (i + 1) % 4 == 0:
            yield f"{i}.keys", layer.keys
            yield f"{i}.values", layer.values
            for kind in ("compressed_states", "compression_tails"):
                for key, state in getattr(layer, kind).items():
                    yield f"{i}.{kind}.{key}", state
        else:
            yield f"{i}.conv", layer.conv_states[0]
            yield f"{i}.recurrent", layer.recurrent_states[0]
    yield "1.ple", cache.layers[1].conv_states[1]
    yield "1.token_history", cache.layers[1].conv_states[2]


def _snapshot(cache, consumed):
    # Fingerprint each tensor immediately. A cache is mutated in place and
    # keeping copies of all recurrent states for all steps is expensive.
    metrics._check_cache(cache, consumed)
    state = {}
    for key, tensor in _states(cache):
        raw = tensor.detach().cpu().contiguous()
        if raw.is_floating_point() and not torch.isfinite(raw).all():
            raise RuntimeError(f"Nonfinite cache state {key}")
        state[key] = raw.shape, raw.dtype, hashlib.sha256(raw.view(torch.uint8).numpy()).digest()
    return state


@dataclass
class _Case:
    prompt: torch.Tensor
    tokens: list[int]
    logits: list[torch.Tensor]
    cache: list[dict]
    routes: torch.Tensor
    scores: torch.Tensor


def _run(model, prompt, updates, branches):
    logits, cache, routes, scores = _prefill(model, prompt, branches)
    consumed = prompt
    outputs, snapshots = [], []
    for step in range(updates + 1):
        saved = logits.to("cpu", copy=True)
        if any(not torch.isfinite(chunk).all() for chunk in saved.split(8)):
            raise RuntimeError("Nonfinite speed-check logits")
        outputs.append(saved)
        snapshots.append(_snapshot(cache, consumed))
        if step < updates:
            token = logits[-1].argmax().reshape(1)
            del logits
            consumed = torch.cat((consumed, token))
            logits, cache = metrics._forward(model, token, cache, use_cache=True)
    return _Case(
        prompt.to("cpu", copy=True),
        consumed[len(prompt) :].tolist(),
        outputs,
        snapshots,
        routes,
        scores,
    )


def _prompts(prompt):
    if (
        prompt.ndim != 1
        or prompt.dtype != torch.long
        or len(prompt) < 5
        or int(prompt.min()) < 0
        or int(prompt.max()) >= metrics._VOCAB
    ):
        raise ValueError("Expected one valid integer prompt of at least five tokens")
    # Vary token order, length and PLE context. Keep offloaded prefill work bounded.
    return prompt, prompt[-min(17, len(prompt) - 1) :].flip(0)


@torch.inference_mode()
def capture(model, prompt, *, updates=4):
    """Save CPU reference logits, actual prefill routes, and per-step cache digests."""
    if model.training or type(updates) is not int or not 1 <= updates <= 32:
        raise ValueError("Expected an evaluation model and 1-32 updates")
    branches = _branches(model)
    identity = _weights(model, branches), prompt.device
    cases = [_run(model, row, updates, branches) for row in _prompts(prompt)]
    return identity, cases


def _difference(ref, actual):
    exact = torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))
    peak = 0.0
    if not exact:
        peak = max(
            float((a - b).abs().max()) for a, b in zip(ref.split(8), actual.split(8), strict=True)
        )
    return {
        "bitwise_equal": exact,
        "max_abs": peak,
        "argmax_matches": len(ref) if exact else int((ref.argmax(1) == actual.argmax(1)).sum()),
    }


def _compare_case(before, after):
    steps = []
    for i, (a, b) in enumerate(zip(before.logits, after.logits, strict=True)):
        left, right = before.cache[i], after.cache[i]
        changed = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
        steps.append(
            {
                "update": i,
                "same_history": before.tokens[:i] == after.tokens[:i],
                "logits": _difference(a, b),
                "cache_tensors": len(left),
                "changed_cache_tensors": changed,
            }
        )
    ids_equal = torch.equal(before.routes, after.routes)
    scores_equal = before.scores.dtype == after.scores.dtype and torch.equal(
        before.scores.view(torch.uint8), after.scores.view(torch.uint8)
    )
    return {
        "prompt_tokens": len(before.prompt),
        "baseline_ids": before.tokens,
        "candidate_ids": after.tokens,
        "identical_tokens": before.tokens == after.tokens,
        "bitwise_equal": ids_equal
        and scores_equal
        and all(s["logits"]["bitwise_equal"] and not s["changed_cache_tensors"] for s in steps),
        "prefill_routes": {
            "slots": before.routes.numel(),
            "changed_ids": int((before.routes != after.routes).sum()),
            "identical_scores": scores_equal,
            "scores_max_abs": float((before.scores - after.scores).abs().max()),
        },
        "steps": steps,
    }


@torch.inference_mode()
def compare(model, prompt, reference):
    """Require exact greedy, logits, live cache and eager prefill dispatch parity."""
    identity, baseline = reference
    branches = _branches(model)
    if model.training or identity != (_weights(model, branches), prompt.device):
        raise ValueError("Expected the same loaded evaluation model, weights, dtype and placement")
    cases = []
    for row, before in zip(_prompts(prompt), baseline, strict=True):
        if not torch.equal(before.prompt, row.cpu()):
            raise ValueError("Expected the same prompt")
        cases.append(_compare_case(before, _run(model, row, len(before.tokens), branches)))
    exact = all(c["bitwise_equal"] for c in cases)
    tokens = all(c["identical_tokens"] for c in cases)
    return {
        "passed": exact and tokens,
        "bitwise_equal": exact,
        "identical_tokens": tokens,
        "scope": "Step 0 covers every prefill logit and actual top-8 dispatch. "
        "Each step checks the live cache. Decode does not observe internal graph routes.",
        "cases": cases,
    }
