"""Batched IQ down repair on the same routed fit rows as qwen4_down_probe."""

import torch
from torch.nn import functional as F

from rotquant import qwen4_iq as iq
from rotquant import qwen4_iq_scales as scales
from scripts import qwen4_adaptive_build as prior
from scripts import qwen4_down_probe as probe
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_qat as qat
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_projection_trace as capture

RIDGE = 2.0
MAX_EXPERTS = 8
MAX_ROWS = 16_384


def _check(i, group, chosen, actual, quant, raw_down, x, ids, threads):
    count, outputs, _ = mixed.DIMS["down"]
    rows = prior.N + capture.FIT * capture.SAMPLES
    if (
        type(threads) is not int
        or not 1 <= threads <= 64
        or any(type(e) is not int or not 0 <= e < count for e in group)
        or list(group) != sorted(set(group))
        or not isinstance(chosen, (set, frozenset))
        or any(type(e) is not int for e in chosen)
        or not chosen.issubset(group)
    ):
        raise ValueError("Invalid down repair group, subset or thread count")
    if (
        raw_down.device.type != "cpu"
        or raw_down.dtype != torch.uint8
        or raw_down.shape != mixed.shapes(i)["down"]
        or any(
            len(bank) != 2
            or any(
                t.device.type != "cpu"
                or t.dtype != torch.float32
                or t.shape != (len(group), *mixed.DIMS[k][1:])
                for t, k in zip(bank, ("gate_up", "down"), strict=True)
            )
            for bank in (actual, quant)
        )
    ):
        raise ValueError("Invalid down repair tensor layout")
    if (
        x.device.type != "cpu"
        or x.dtype != torch.float32
        or x.shape != (rows, outputs)
        or ids.device.type != "cpu"
        or not all(torch.isfinite(v) for v in torch.aminmax(x))
    ):
        raise ValueError("Expected only the combined adaptive and projection fit rows")
    trace.check_routes(ids, rows)


def _batches(group, chosen, ids):
    # Stable order matches x[(ids == e).any(1)] in the single-expert probe.
    counts = torch.bincount(ids.flatten(), minlength=256)
    rows = ids.flatten().argsort(stable=True) // ids.shape[1]
    by_expert = rows.split(counts.tolist())
    batch = []
    total = 0
    for j, e in enumerate(group):
        routed = by_expert[e]
        if e not in chosen or not len(routed):
            continue
        n = len(routed) + prior.COMMON
        if batch and (len(batch) >= MAX_EXPERTS or total + n > MAX_ROWS):
            yield batch
            batch, total = [], 0
        batch.append((j, e, routed))
        total += n
    if batch:
        yield batch


def _repair(batch, actual, quant, x, common, frames, kind, threads):
    weights = x.new_empty((len(batch), *actual[1].shape[1:]))
    importance = x.new_empty((len(batch), weights.shape[-1]))
    hidden = []
    for b, (j, _, rows) in enumerate(batch):
        inputs = torch.cat([x[rows], common])
        teacher = qat._hidden(inputs, actual[0][j])
        student = qat._hidden(inputs, quant[0][j])
        weights[b] = probe.compensate(actual[1][j], teacher, student, RIDGE)
        importance[b] = student.square().mean(0).clamp_min(1e-20)
        hidden.append((teacher, student))
    raw = iq.quantize(weights, kind, importance, threads=threads)
    del weights
    # Materialise the larger 2048-wide output targets one expert at a time.
    for b, (j, e, _) in enumerate(batch):
        teacher, student = hidden[b]
        frames[e] = scales.fit_projection(
            raw[b], kind, student, F.linear(teacher, actual[1][j]), ridge=prior.RIDGE
        )


@torch.no_grad()
def fit_layer(i, group, chosen, actual, quant, raw_down, x, ids, threads):
    """Clone a full layer and repair chosen global IDs with observed fit traffic.

    Both banks are indexed locally in sorted group order. The gate/up decode
    stays fixed. The returned down frames retain the original GGML layout.
    """
    _check(i, group, chosen, actual, quant, raw_down, x, ids, threads)
    kind = mixed.kinds(i)["down"]
    frames = raw_down.clone(memory_format=torch.contiguous_format)
    common = x[torch.randperm(prior.N, generator=torch.Generator().manual_seed(17))[: prior.COMMON]]
    repaired = routed = batches = 0
    for batch in _batches(group, chosen, ids):
        _repair(batch, actual, quant, x, common, frames, kind, threads)
        repaired += len(batch)
        routed += sum(len(rows) for _, _, rows in batch)
        batches += 1
    return frames, {
        "chosen": len(chosen),
        "repaired": repaired,
        "skipped": len(chosen) - repaired,
        "routed_rows": routed,
        "batches": batches,
        "bytes_replaced": repaired * raw_down[0].numel(),
    }
