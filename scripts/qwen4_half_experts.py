"""Native-precision Qwen4 expert baseline for batch-one CUDA evaluation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from rotquant.moe_cuda import shared
from scripts.qwen4_layer_pack import SHARED

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_WIDTH, _INNER, _K = 2048, 512, 8
_STAGE = 8
_TILE = 256


if triton is not None:

    @triton.jit
    def _slot_gemv(
        x,
        weights,
        ids,
        out,
        EXPERTS: tl.constexpr,
        ROWS: tl.constexpr,
        WIDTH: tl.constexpr,
        TILE: tl.constexpr,
        SHARED_INPUT: tl.constexpr,
    ):
        """Single-token dispatch. Each program reads rows of just one selected expert."""
        slot = tl.program_id(1)
        expert = tl.load(ids + slot)
        valid = (expert >= 0) & (expert < EXPERTS)
        expert = tl.where(valid, expert, 0).to(tl.int32)
        row = tl.program_id(0) * TILE + tl.arange(0, TILE)
        col = tl.arange(0, WIDTH)
        if not SHARED_INPUT:
            x += slot * WIDTH
        activation = tl.load(x + col).to(tl.float32)
        index = (expert * ROWS + row[:, None]) * WIDTH + col[None, :]
        weight = tl.load(weights + index).to(tl.float32)
        value = tl.sum(weight * activation[None, :], axis=1)
        tl.store(out + slot * ROWS + row, tl.where(valid, value, float("nan")))


def _gemv(x, weights, ids, shared_input):
    count, rows, width = weights.shape
    tile = 4 if shared_input else 8
    out = x.new_empty((_K, rows))
    _slot_gemv[(rows // tile, _K)](
        x, weights, ids, out, count, rows, width, tile, shared_input, num_warps=4
    )
    return out


def _activate(gate_up):
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _grouped(x, ids, gate_up, down):
    """Group only activations. The full expert bank stays in its original layout."""
    ordered, slots = ids.sort()
    experts = torch.arange(len(gate_up), device=x.device)
    ends = torch.searchsorted(ordered, experts, right=True, out_int32=True)
    rows = x.index_select(0, slots // _K)
    h = F.grouped_mm(rows, gate_up.transpose(1, 2), offs=ends)
    values = F.grouped_mm(_activate(h), down.transpose(1, 2), offs=ends)
    return torch.empty_like(values).index_copy_(0, slots, values)


def _selected(x, weights, indices):
    # With offload the bank is the original BF16 mmap. Convert only the selected
    # matrices, never the whole CPU bank, even for an FP16 execution request.
    w = weights.index_select(0, indices).to(x)
    return torch.bmm(x, w.transpose(1, 2))


def _staged(x, ids, gate_up, down):
    """Stage each active CPU expert once per tile, batching similarly busy experts."""
    ordered, slots = ids.cpu().sort()
    active, counts = ordered.unique_consecutive(return_counts=True)
    groups = slots.split(counts.tolist())
    out = x.new_empty((len(ids), _WIDTH))
    for group in counts.argsort().split(_STAGE):
        selected = active[group]
        padded = pad_sequence(
            [groups[i] for i in group.tolist()], batch_first=True, padding_value=-1
        )
        flat = padded.flatten()
        src = torch.where(flat >= 0)[0]
        dst = flat[src].to(x.device)
        rows = x[(padded.clamp_min(0) // _K).to(x.device)]
        hidden = _activate(_selected(rows, gate_up, selected))
        values = _selected(hidden, down, selected).flatten(0, 1)
        out.index_copy_(0, dst, values.index_select(0, src.to(x.device)))
    return out


def _batched(x, ids, gate_up, down):
    """Bound the gather fallback to one top-eight set of matrices at a time."""
    results = []
    for i, selected in enumerate(ids.split(_K)):
        rows = x[i].expand(_K, 1, -1)
        hidden = _activate(_selected(rows, gate_up, selected))
        results.append(_selected(hidden, down, selected).squeeze(1))
    return torch.cat(results)


def _weight(mlp, name, shape):
    value = mlp.get(name)
    if (
        not isinstance(value, torch.Tensor)
        or value.layout != torch.strided
        or value.shape != shape
        or value.dtype != torch.bfloat16
        or value.device.type != "cpu"
        or not value.is_contiguous()
    ):
        raise ValueError(f"Expected contiguous BF16 CPU tensor {name} with shape {shape}")
    return value.detach()


def _resident(weight, device, dtype):
    if weight.dtype == dtype:
        return weight.to(device)
    # Bound BF16-to-FP16 conversion scratch, including the 1 GiB gate/up tensor.
    result = torch.empty(weight.shape, device=device, dtype=dtype)
    for i in range(0, len(weight), _STAGE):
        result[i : i + _STAGE].copy_(weight[i : i + _STAGE])
    return result


class _HalfExperts:
    def __init__(self, mlp, count, device, dtype, offload):
        gate_up = _weight(mlp, "experts.gate_up_proj", (count, _INNER * 2, _WIDTH))
        down = _weight(mlp, "experts.down_proj", (count, _WIDTH, _INNER))
        self.gate_up = gate_up if offload else _resident(gate_up, device, dtype)
        self.down = down if offload else _resident(down, device, dtype)
        self.offload = offload
        size = gate_up.nbytes + down.nbytes
        self.nbytes, self.host_nbytes = (0, size) if offload else (size, 0)
        native = device.type == "cuda" and not offload
        self.gemv = native and triton is not None
        self.grouped = (
            native
            and dtype == torch.bfloat16
            and hasattr(F, "grouped_mm")
            and torch.cuda.get_device_capability(device) >= (8, 0)
        )

    def _project(self, x, ids):
        flat = ids.reshape(-1)
        if len(x) == 1:
            if self.gemv:
                with torch.cuda.device(x.device):
                    flat = flat.contiguous()
                    h = _activate(_gemv(x.contiguous(), self.gate_up, flat, True))
                    return _gemv(h.contiguous(), self.down, flat, False)
            return _batched(x, flat.to(self.gate_up.device), self.gate_up, self.down)
        if self.offload:
            return _staged(x, flat, self.gate_up, self.down)
        if self.grouped:
            return _grouped(x, flat, self.gate_up, self.down)
        return _batched(x, flat, self.gate_up, self.down)

    def __call__(self, x, ids, scores):
        out = torch.empty_like(x)
        for start in range(0, len(x), _TILE):
            part = slice(start, start + _TILE)
            values = self._project(x[part], ids[part]).view(-1, _K, _WIDTH)
            # Transformers casts the normalized router scores to the model
            # dtype. Retain the FP32 scores until here for the routing tap.
            out[part] = (values * scores[part, :, None].to(x.dtype)).sum(1)
        return out


class HalfMoE:
    """Original Qwen4 BF16 router, shared MLP and experts, optionally run in FP16.

    Offloading keeps both full expert matrices on CPU. Router and shared weights
    remain on the execution device. nbytes excludes transient staging buffers.
    """

    def __init__(self, mlp, device="cuda", dtype=torch.bfloat16, *, offload=False):
        if dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Expected BF16 or FP16 computation")
        router = mlp["gate.weight"]
        if router.ndim != 2 or not _K <= len(router) <= 256:
            raise ValueError("Expected 8–256 Qwen4 experts")
        self.router = _weight(mlp, "gate.weight", (len(router), _WIDTH)).to(device, dtype)
        self.device = self.router.device
        shapes = ((_WIDTH, _INNER), (_INNER, _WIDTH), (_INNER, _WIDTH), (1, _WIDTH))
        self.fixed = tuple(
            _weight(mlp, key, shape).to(self.device, dtype)
            for key, shape in zip(SHARED, shapes, strict=True)
        )
        self.experts = _HalfExperts(mlp, len(router), self.device, dtype, offload)
        self.host_nbytes = self.experts.host_nbytes
        self.nbytes = self.experts.nbytes + self.router.nbytes + sum(w.nbytes for w in self.fixed)

    @torch.no_grad()
    def __call__(self, x):
        if (
            x.dtype != self.router.dtype
            or x.device != self.device
            or x.shape[-1:] != (_WIDTH,)
            or not x.numel()
        ):
            raise ValueError("Expected nonempty input matching the router device, dtype and width")
        with torch.autocast(x.device.type, enabled=False):
            rows = x.reshape(-1, _WIDTH)
            probs = F.linear(rows, self.router).softmax(-1, dtype=torch.float32)
            scores, ids = probs.topk(_K, dim=-1)
            scores = scores / scores.sum(-1, keepdim=True)
            routed = self.experts(rows, ids, scores)
            return (routed + shared(rows, self.fixed)).view_as(x)
