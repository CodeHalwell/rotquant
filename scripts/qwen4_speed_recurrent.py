"""Opt-in one-token Qwen4 Gated DeltaNet recurrence for CUDA inference."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache, wraps

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_TYPES = (torch.float16, torch.bfloat16, torch.float32)
_TILE = 8


if triton is not None:

    @triton.jit
    def _step(
        Q,
        K,
        V,
        G,
        Beta,
        Initial,
        Output,
        Final,
        KEY: tl.constexpr,
        VALUE: tl.constexpr,
        REPEAT: tl.constexpr,
        SCALE: tl.constexpr,
        NORMALIZE: tl.constexpr,
        TILE: tl.constexpr,
    ):
        # One value-column tile of one [key_dim, value_dim] state. Query
        # and key heads are shared by REPEAT consecutive value heads.
        head = tl.program_id(1)
        cols = tl.program_id(0) * TILE + tl.arange(0, TILE)
        rows = tl.arange(0, KEY)
        qk = (head // REPEAT) * KEY + rows
        q = tl.load(Q + qk).to(tl.float32)
        k = tl.load(K + qk).to(tl.float32)
        v = tl.load(V + head * VALUE + cols).to(tl.float32)
        beta = tl.load(Beta + head).to(tl.float32)
        decay = tl.exp(tl.load(G + head).to(tl.float32))
        if NORMALIZE:
            q *= tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6)
            k *= tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q *= SCALE

        offsets = (head * KEY + rows[:, None]) * VALUE + cols[None, :]
        if Initial is None:
            state = tl.zeros((KEY, TILE), dtype=tl.float32)
        else:
            state = tl.load(Initial + offsets).to(tl.float32)
        state *= decay
        memory = tl.sum(state * k[:, None], axis=0)
        delta = (v - memory) * beta
        state += k[:, None] * delta[None, :]
        if Final is not None:
            tl.store(Final + offsets, state)
        output = tl.sum(state * q[:, None], axis=0)
        tl.store(Output + head * VALUE + cols, output)


@lru_cache(maxsize=8)
def _capability(device):
    return torch.cuda.get_device_capability(device)


def _layout(q, k, v, g, beta, initial):
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        return False
    batch, length, keys, width = q.shape
    heads, size = v.shape[-2:]
    return (
        length == 1
        and batch > 0
        and keys > 0
        and heads > 0
        and heads % keys == 0
        and batch * heads <= 65535
        and width in (8, 16, 32, 64, 128, 256)
        and 0 < size <= 256
        and size % _TILE == 0
        and batch * heads * width * size < 2**31
        and g.shape == beta.shape == (batch, 1, heads)
        and (initial is None or initial.shape == (batch, heads, width, size))
    )


def _supported(q, k, v, g, beta, initial):
    if triton is None or not torch.version.cuda or not q.is_cuda:
        return False
    tensors = (q, k, v, g, beta) if initial is None else (q, k, v, g, beta, initial)
    if any(
        t.layout != torch.strided or t.device != q.device or t.dtype not in _TYPES for t in tensors
    ):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    minimum = (8, 0) if any(t.dtype == torch.bfloat16 for t in tensors) else (7, 5)
    return _capability(q.device) >= minimum and _layout(q, k, v, g, beta, initial)


def _launch(q, k, v, g, beta, initial, output_final_state, normalize):
    batch, _, keys, width = q.shape
    heads, size = v.shape[-2:]
    output = q.new_empty(v.shape)
    # Transformers performs its own cache copy and may retain rollback history.
    # A kernel must never overwrite its initial_state even for single-token decode.
    final = (
        q.new_empty((batch, heads, width, size), dtype=torch.float32)
        if output_final_state
        else None
    )
    with torch.cuda.device(q.device):
        _step[(size // _TILE, batch * heads)](
            *(t.resolve_neg().contiguous() for t in (q, k, v, g, beta)),
            initial.resolve_neg().contiguous() if initial is not None else None,
            output,
            final,
            width,
            size,
            heads // keys,
            width**-0.5,
            normalize,
            _TILE,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return output, final


@contextmanager
def accelerated():
    """Temporarily replace only the one-token recurrence. Yield per-scope call counts."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

    original = qwen4.torch_recurrent_gated_delta_rule
    counts = {"fused": 0, "fallback": 0}

    @wraps(original)
    def dispatch(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        inputs = query, key, value, g, beta, initial_state
        if (
            kwargs.get("cu_seqlens") is None
            and kwargs.get("seq_idx") is None
            and _supported(*inputs)
        ):
            result = _launch(*inputs, output_final_state, use_qk_l2norm_in_kernel)
            counts["fused"] += 1
            return result
        counts["fallback"] += 1
        return original(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    qwen4.torch_recurrent_gated_delta_rule = dispatch
    try:
        yield counts
    finally:
        qwen4.torch_recurrent_gated_delta_rule = original
