"""CUDA microbenchmark of the routed Qwen4 MLP, excluding router and shared expert."""

from __future__ import annotations

import copy
import statistics
import time
from dataclasses import replace

import torch
from torch.nn import functional as F

from rotquant.linear import QuantLinear

_RMS = 5e-5
_ROW_RMS = 2e-4
_BMM_TILE = 2


def _portable_copy(layer, device):
    # QuantLinear._apply moves tensors by mutating the packed dataclasses.
    # Give it private owners so the caller's CPU checkpoint stays untouched.
    q = layer.qweight
    weight = replace(q, packed=replace(q.packed))
    return QuantLinear(weight, copy.deepcopy(layer.act_rotation)).eval().to(device)


def _portable(experts, x, ids, scores):
    """QuantLinear reference in ascending expert order, given the same routing."""
    out = torch.zeros_like(x)
    for e in ids.unique(sorted=True).tolist():
        pos, idx = torch.where(ids.T == e)
        gate_up, down = experts[e]
        gate, up = gate_up(x[idx]).chunk(2, -1)
        out.index_add_(0, idx, down(F.silu(gate) * up) * scores[idx, pos, None])
    return out


def _dense(experts):
    # Reconstruct one matrix at a time. Fold the signed rotation into the
    # decoded control weights before timing either dense implementation.
    result = []
    for role in range(2):
        first = experts[0][role]
        weights = torch.empty(
            (len(experts), first.out_features, first.in_features),
            dtype=torch.float32,
            device=first.act_rotation.signs.device,
        )
        for dst, pair in zip(weights, experts, strict=True):
            layer = pair[role]
            dst.copy_(layer.act_rotation.inverse_activation(layer.qweight.dequantize()))
        result.append(weights)
    return tuple(result)


def _grouped(weights, x, ids, scores):
    """PyTorch dense grouped by expert, with host dispatch and no matrix gather."""
    gate_up, down = weights
    flat = ids.flatten()
    order = flat.argsort()
    counts = flat.cpu().bincount(minlength=len(gate_up)).tolist()
    rows = x.index_select(0, order // ids.size(1))
    chunks = []
    for expert, block in enumerate(rows.split(counts)):
        if len(block):
            gate, up = F.linear(block, gate_up[expert]).chunk(2, -1)
            chunks.append(F.linear(F.silu(gate) * up, down[expert]))
    outputs = torch.cat(chunks).index_select(0, order.argsort())
    return (outputs.view(*ids.shape, -1) * scores.unsqueeze(-1)).sum(1)


def _bmm(weights, x, ids, scores):
    """Entirely device-side dispatch. Include both weight gathers in timing."""
    gate_up, down = weights
    results = []
    for start in range(0, len(x), _BMM_TILE):
        sub = slice(start, start + _BMM_TILE)
        slots = ids[sub].flatten()
        rows = x[sub].repeat_interleave(ids.size(1), dim=0).unsqueeze(-1)
        gate, up = torch.bmm(gate_up.index_select(0, slots), rows).chunk(2, dim=1)
        y = torch.bmm(down.index_select(0, slots), F.silu(gate) * up)
        results.append((y.view(*ids[sub].shape, -1) * scores[sub].unsqueeze(-1)).sum(1))
    return torch.cat(results)


def _errors(actual, expected):
    if actual.shape != expected.shape or actual.dtype != torch.float32:
        raise ValueError("wrong routed output shape or dtype")
    target = expected.double()
    delta = actual.double() - target
    power = target.square().sum(-1)
    errors = delta.square().sum(-1)
    if not (torch.isfinite(power) & (power > 0) & torch.isfinite(errors)).all():
        raise ValueError("nonfinite or zero-energy routed reference or invalid candidate")
    rms = (errors.sum() / power.sum()).sqrt().item()
    worst = (errors / power).sqrt().max().item()
    if rms > _RMS or worst > _ROW_RMS:
        raise RuntimeError(f"packed oracle mismatch: RMS {rms:.6g}, worst row {worst:.6g}")
    return {
        "rows": len(expected),
        "relative_rmse": rms,
        "max_row_relative_rmse": worst,
        "max_abs": delta.abs().max().item(),
        "mean_cosine": F.cosine_similarity(actual.double(), target).mean().item(),
    }


def _measure(modes, args, batch):
    # Spread batch-one calls over the held-out sequence. Two passes over all
    # eight disjoint 16-row windows for the larger microbenchmark.
    starts = [(i * 37) % 128 if batch == 1 else (i * 16) % 128 for i in range(16)]
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    for fn in modes.values():
        for offset in starts[:2]:
            fn(*(a[offset : offset + batch] for a in args))
    torch.cuda.synchronize()
    times = {key: {"wall_ms": [], "cuda_ms": []} for key in modes}
    names = list(modes)
    for i, offset in enumerate(starts):
        tensors = tuple(a[offset : offset + batch] for a in args)
        shift = i % len(names)
        for key in names[shift:] + names[:shift]:
            start.record()
            begin = time.perf_counter()
            result = modes[key](*tensors)
            stop.record()
            stop.synchronize()
            times[key]["wall_ms"].append(1000 * (time.perf_counter() - begin))
            times[key]["cuda_ms"].append(start.elapsed_time(stop))
            del result
    for values in times.values():
        for kind in ("wall_ms", "cuda_ms"):
            values["median_" + kind] = statistics.median(values[kind])
    return {"token_starts": starts, **times}


def _controls(fused, packed, x, ids, scores):
    args = (x, ids, scores)
    device = x.device
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    experts = [[_portable_copy(layer, device) for layer in pair] for pair in packed.experts]
    torch.cuda.synchronize()
    packed_alloc = torch.cuda.memory_allocated() - before
    weights = _dense(experts)
    torch.cuda.synchronize()
    setup = time.perf_counter() - start
    modes = {
        "fused": fused,
        "dense_grouped": lambda *a: _grouped(weights, *a),
        "dense_bmm": lambda *a: _bmm(weights, *a),
        "portable": lambda *a: _portable(experts, *a),
    }
    expected = modes["portable"](*args)
    errors = {
        name: _errors(fn(*args), expected) for name, fn in modes.items() if name != "portable"
    }
    batches = {
        "1": _measure(modes, args, 1),
        "16": _measure({key: fn for key, fn in modes.items() if key != "portable"}, args, 16),
    }
    return {
        "scope": "Routed expert calls only. Router, shared branch and model inference excluded.",
        "timing": (
            "Two warmups then 16 single-call measurements per batch and mode in rotating order. "
            "Wall includes launch and event synchronization. CUDA stream time can include dispatch gaps. "
            "Dense controls fold rotations into decoded FP32 weights before timing. Grouped copies "
            "IDs to CPU for dispatch. BMM gathers selected weights on device in two-token tiles. "
            "Portable uses the original per-expert QuantLinear loop on CUDA."
        ),
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "dtype": "float32",
        "tokens": len(x),
        "unique_experts": ids.unique().numel(),
        "top_k": ids.size(1),
        "control_setup_seconds": setup,
        "memory": {
            "fused_resident_bytes": fused.nbytes,
            "dense_resident_bytes": sum(w.nbytes for w in weights),
            "portable_allocated_bytes": packed_alloc,
            "bmm_largest_gather_bytes": _BMM_TILE * ids.size(1) * weights[0][0].nbytes,
            "peak_extra_allocated_bytes": torch.cuda.max_memory_allocated() - before,
        },
        "reference": "portable",
        "relative_rmse_limit": _RMS,
        "max_row_relative_rmse_limit": _ROW_RMS,
        "errors": errors,
        "batches": batches,
    }


@torch.inference_mode()
def benchmark(fused, packed, x, ids, scores):
    """Return a JSON-compatible comparison on 128 held-out FP32 pre-router rows."""
    if (
        not x.is_cuda
        or x.device != ids.device
        or x.device != scores.device
        or x.shape != (128, 2048)
        or x.dtype != torch.float32
        or ids.shape != (128, 8)
        or ids.dtype != torch.int64
        or scores.shape != ids.shape
        or scores.dtype != torch.float32
    ):
        raise ValueError(
            "expected 128 CUDA FP32 rows of width 2048 and eight int64 IDs/FP32 scores"
        )
    if not (
        torch.isfinite(x).all()
        and (ids >= 0).all()
        and (ids < len(packed.experts)).all()
        and (scores >= 0).all()
        and torch.allclose(scores.sum(-1), torch.ones_like(scores[:, 0]))
    ):
        raise ValueError("invalid activations, expert IDs or normalized scores")
    with torch.cuda.device(x.device), torch.autocast("cuda", enabled=False):
        try:
            return _controls(fused, packed, x, ids, scores)
        finally:
            # The controls own only temporary copies. Keep the caller's fused
            # allocations and source checkpoint for subsequent layer evaluation.
            torch.cuda.empty_cache()
