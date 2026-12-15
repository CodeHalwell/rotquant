"""Choose resident key and value widths separately under a hard code budget."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import torch

from ._internal import group_scales_rms, quantize_groups, storage_scales
from .kv_cache import KVQuantConfig


@dataclass(frozen=True)
class AdaptiveKVConfig(KVQuantConfig):
    """Page allocation settings for packed_qwen_cache, serialisable via asdict."""

    target_bits: float = 3.0
    sample_tokens: int = 32
    probe_queries: int = 16

    def __post_init__(self):
        super().__post_init__()
        if type(self.target_bits) not in (float, int) or not 2 <= self.target_bits <= 4:
            raise ValueError("target_bits must be a finite number in [2, 4]")
        if type(self.sample_tokens) is not int or self.sample_tokens <= 0:
            raise ValueError("sample_tokens must be a positive integer")
        if type(self.probe_queries) is not int or self.probe_queries < 0:
            raise ValueError("probe_queries must be a nonnegative integer")
        if self.key_bits is not None or self.value_bits is not None or self.bits != 4:
            raise ValueError("set target_bits instead of overriding fixed K/V widths")


def _allocate(losses, target_bits):
    """Upgrade equal-cost streams according to predicted error saved per bit."""
    widths = [2] * len(losses)
    left = math.floor(target_bits * len(losses)) - 2 * len(losses)
    queue = []

    def offer(index):
        current = widths[index]
        errors = losses[index]
        for width in range(current + 1, 5):
            gain = (errors[current - 2] - errors[width - 2]) / (width - current)
            if gain > 0:
                heapq.heappush(queue, (-gain, index, current, width))

    for i, errors in enumerate(losses):
        if not all(math.isfinite(error) for error in errors):
            raise ValueError("nonfinite adaptive KV reconstruction error")
        offer(i)
    while left and queue:
        _, i, current, width = heapq.heappop(queue)
        cost = width - current
        if widths[i] == current and cost <= left:
            widths[i] = width
            left -= cost
            offer(i)
    return list(zip(widths[::2], widths[1::2]))


def _scores(pair, rotations, quantizers, config, start, end):
    """Measure reconstruction on a bounded, evenly spaced sample of a page.

    With unit-variance query components, expected squared logit drift is
    squared key error divided by head width. Multiplying by value energy
    approximates the corresponding change in the attention output.
    """
    count = min(end - start, config.sample_tokens)
    positions = torch.arange(count, device=pair[0].device)
    positions = start + ((2 * positions + 1) * (end - start)) // (2 * count)
    dim = pair[0].shape[-1]
    keys, values = (x.index_select(2, positions).reshape(-1, dim).float() for x in pair)
    importance = values.square().sum(-1) / dim
    errors = []
    for index, (rows, rotation) in enumerate(zip((keys, values), rotations)):
        source = rotation.rotate_activation(rows)
        scales = storage_scales(group_scales_rms(source, config.group_size), 16).float()
        for quantizer in quantizers:
            restored, _ = quantize_groups(source, scales, quantizer.codebook, config.group_size)
            loss = (source - restored).square().sum(-1)
            errors.append((loss * importance if index == 0 else loss).mean())
    return torch.stack(errors).reshape(2, 3)


def _salience(keys, query, mask, config, count, page_size):
    """Relative squared attention mass from the prompt's final exact queries.

    All sampled query positions occur after the complete packed pages. Work
    page by page, retaining one aggregate per page, head and sampled query.
    """
    batch, heads, _, dim = keys.shape
    if (
        query.ndim != 4
        or query.size(0) != batch
        or query.size(1) % heads
        or query.size(3) != dim
        or query.size(2) == 0
    ):
        raise ValueError("misaligned adaptive prefill queries")
    probes = min(config.recent_window, config.probe_queries, query.size(2))
    q = query[:, :, -probes:].float().reshape(batch, heads, -1, dim)
    mass = []
    with torch.autocast(device_type=keys.device.type, enabled=False):
        for start in range(0, count, page_size):
            slab = keys[:, :, start : start + page_size].float()
            logits = q @ slab.transpose(-1, -2) / math.sqrt(dim)
            if mask is not None:
                left = start + config.sink_tokens
                bias = mask[..., -probes:, left : left + page_size]
                bias = bias.expand(batch, query.size(1), probes, page_size).reshape_as(logits)
                if bias.dtype == torch.bool:
                    logits.masked_fill_(~bias, -torch.inf)
                else:
                    logits += bias
                    logits.masked_fill_(bias == torch.finfo(bias.dtype).min, -torch.inf)
            mass.append(torch.logsumexp(2 * logits, dim=-1))
    # A fully masked query contributes zero. A small uniform floor avoids
    # assigning zero importance to pages that future queries might retrieve.
    weights = torch.stack(mass, dim=-1).softmax(-1).nan_to_num(0)
    return 0.1 + 0.9 * weights.flatten(0, -2).mean(0) * len(mass)


def plan_pages(
    pair, count, page_size, rotations, quantizers, config, prefill_queries=None, attention_mask=None
):
    """Lock full pages jointly. Limit a partial page independently as it may grow."""
    if not count:
        return []
    if config.target_bits in (2, 4):
        width = int(config.target_bits)
        return [(width, width)] * math.ceil(count / page_size)
    full, tail = divmod(count, page_size)
    scores = [
        _scores(pair, rotations, quantizers, config, start, min(count, start + page_size))
        for start in range(0, count, page_size)
    ]
    if full > 1 and prefill_queries is not None and config.probe_queries and config.recent_window:
        importance = _salience(
            pair[0], prefill_queries, attention_mask, config, full * page_size, page_size
        )
        scores[:full] = [score * multiplier for score, multiplier in zip(scores, importance)]
    losses = torch.cat(scores).tolist()
    plan = _allocate(losses[: 2 * full], config.target_bits)
    if tail:
        plan.extend(_allocate(losses[-2:], config.target_bits))
    return plan
