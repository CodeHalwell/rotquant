"""Exact FP16 single-token Qwen4 depthwise convolution and cache update."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache, wraps
from inspect import unwrap

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_CHANNELS = 8192
_BLOCK = 128


if triton is not None:

    @triton.jit
    def _update(X, State, Weight, Table, Output, BLOCK: tl.constexpr):
        channel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        offset = channel * 4
        # F.conv1d sees [old0, old1, old2, old3, x] and keeps output 1.
        # Each lane exclusively owns its channel's four cached samples.
        a = tl.load(State + offset + 1)
        b = tl.load(State + offset + 2)
        c = tl.load(State + offset + 3)
        d = tl.load(X + channel)
        tl.store(State + offset, a)
        tl.store(State + offset + 1, b)
        tl.store(State + offset + 2, c)
        tl.store(State + offset + 3, d)
        acc = a.to(tl.float32) * tl.load(Weight + offset).to(tl.float32)
        acc += b.to(tl.float32) * tl.load(Weight + offset + 1).to(tl.float32)
        acc += c.to(tl.float32) * tl.load(Weight + offset + 2).to(tl.float32)
        acc += d.to(tl.float32) * tl.load(Weight + offset + 3).to(tl.float32)
        # The CUDA depthwise accumulator starts at +0. Preserve true negative
        # FP16 underflows by canonicalizing only exact zeros before rounding.
        value = tl.where(acc == 0.0, 0.0, acc).to(tl.float16)
        if Table is not None:
            index = value.to(tl.int16, bitcast=True).to(tl.int32) + 32768
            value = tl.load(Table + index)
        tl.store(Output + channel, value)


@cache
def _silu_table(device):
    # Captured graphs retain the device pointer after the context exits.
    # Keep one 128 KiB table per device, including both signed zeros.
    bits = torch.arange(-32768, 32768, dtype=torch.int32, device=device).short()
    return F.silu(bits.view(torch.float16))


def _layout(x, state, weight, bias, activation):
    return (
        x.shape == (1, _CHANNELS, 1)
        and state.shape == (1, _CHANNELS, 4)
        and weight.shape == (_CHANNELS, 4)
        and bias is None
        and activation == "silu"
        and all(
            t.device == x.device
            and t.dtype == torch.float16
            and t.is_contiguous()
            and not t.is_neg()
            for t in (x, state, weight)
        )
    )


def _supported(x, state, weight, bias, activation):
    return (
        triton is not None
        and torch.version.cuda is not None
        and x.is_cuda
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled()
        and _layout(x, state, weight, bias, activation)
        and state.untyped_storage().data_ptr()
        not in (x.untyped_storage().data_ptr(), weight.untyped_storage().data_ptr())
    )


def _launch(x, state, weight, table):
    output = x.new_empty(x.shape)
    _update[(_CHANNELS // _BLOCK,)](
        x, state, weight, table, output, _BLOCK, num_warps=4, enable_fp_fusion=False
    )
    return output


def _samples(device):
    gen = torch.Generator().manual_seed(281)
    values = torch.randn(_CHANNELS, 5, generator=gen).half()
    weight = torch.randn(_CHANNELS, 4, generator=gen).half()
    # Include cancellation cases that distinguish reduction trees, FP16
    # accumulation, signed zeros and rounding to FP16 before SiLU.
    values[:4] = torch.tensor(
        [
            [0, 4096, 2**-13, -4096, 2**-13],
            [0, 1, 2**-12, -1, 2**-12],
            [1, -0.0, -0.0, -0.0, -0.0],
            [1, 0, 0, 0, -(2**-15)],
        ]
    )
    weight[:4] = 1
    weight[3, 3] = 2**-15
    state = values[:, :4].contiguous()[None].to(device)
    x = values[:, 4].contiguous().view(1, 1, -1).transpose(1, 2).to(device)
    return x, state, weight.to(device)


def _differences(x, y):
    return int((x.view(torch.int16) != y.view(torch.int16)).sum())


def _probe(reference, device, table):
    reference = unwrap(reference)
    x, state, weight = _samples(device)
    expected_state = state.clone()
    raw = reference(x, expected_state, weight, activation=None)
    actual_state = state.clone()
    linear = _launch(x, actual_state, weight, None)
    expected = reference(x, state.clone(), weight, activation="silu")
    fused = _launch(x, state, weight, table) if table is not None else F.silu(linear)
    return {
        "channels": _CHANNELS,
        "conv_mismatches": _differences(raw, linear),
        "silu_mismatches": _differences(expected, fused),
        "state_mismatches": _differences(
            expected_state, state if table is not None else actual_state
        ),
        "lut_bytes": table.nbytes if table is not None else 0,
    }


@torch.inference_mode()
def probe(device="cuda", *, fuse_activation=True):
    """Check the Transformers torch reference on a deterministic FP16 input."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

    if triton is None or not torch.version.cuda:
        raise RuntimeError("Requires Triton and NVIDIA CUDA")
    with torch.cuda.device(device):
        target = torch.device("cuda", torch.cuda.current_device())
        table = _silu_table(target) if fuse_activation else None
        return _probe(qwen4.causal_conv1d_update, target, table)


def _plan(reference, device, fuse_activation, counts):
    table = _silu_table(device) if fuse_activation else None
    result = _probe(reference, device, table)
    if any(result[k] for k in ("conv_mismatches", "silu_mismatches", "state_mismatches")):
        counts["rejected"] = result
        return False, None
    return True, table


@contextmanager
def accelerated(*, fuse_activation=True):
    """Patch the one-token update during warm-up and capture. Count Python dispatches.

    Preflight once per device, outside capture. A cold capture, unsupported
    configuration or failed parity probe keeps the original Transformers path.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

    original = qwen4.causal_conv1d_update
    counts = {"fused": 0, "fallback": 0}
    plans = {}

    def ready(device):
        if device not in plans and not torch.cuda.is_current_stream_capturing():
            plans[device] = _plan(original, device, fuse_activation, counts)
        return plans.get(device, (False, None))

    @wraps(original)
    def dispatch(hidden_states, conv_state, weight, bias=None, activation=None):
        if _supported(hidden_states, conv_state, weight, bias, activation):
            with torch.cuda.device(hidden_states.device):
                passed, table = ready(hidden_states.device)
                if passed:
                    output = _launch(hidden_states, conv_state, weight, table)
                    counts["fused"] += 1
                    return output if table is not None else F.silu(output)
        counts["fallback"] += 1
        return original(hidden_states, conv_state, weight, bias, activation=activation)

    qwen4.causal_conv1d_update = dispatch
    try:
        yield counts
    finally:
        qwen4.causal_conv1d_update = original
