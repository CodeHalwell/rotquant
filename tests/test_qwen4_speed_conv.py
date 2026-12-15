"""Bit-pattern checks for short cached Qwen4 convolution and activation."""

from inspect import unwrap

import pytest
import torch
import torch.nn.functional as F

from scripts import qwen4_speed_conv as conv

qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
reference = unwrap(qwen.causal_conv1d_update)
cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda or conv.triton is None,
    reason="Requires NVIDIA CUDA and Triton",
)


def _equal(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == torch.float16
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_all_silu_input_bits_and_both_zeros():
    x = torch.arange(65536, dtype=torch.int32).short().view(torch.float16)
    table = conv._silu_table(torch.device("cpu"))
    assert table.nbytes == 131072
    actual = table[x.view(torch.int16).int() + 32768]
    _equal(actual, F.silu(x))
    assert actual[0].view(torch.int16) == 0
    assert actual[32768].view(torch.int16) == -32768


@torch.inference_mode()
def test_cpu_reference_fallback_and_layout_guards():
    x, state, weight = conv._samples("cpu")
    assert conv._layout(x, state, weight, None, "silu")
    assert not conv._layout(x.float(), state, weight, None, "silu")
    assert not conv._layout(x, state, weight, None, "relu")
    assert not conv._layout(x, state, weight, weight[:, 0], "silu")
    assert not conv._layout(x.repeat(1, 1, 2), state, weight, None, "silu")
    assert not conv._layout(x, state, weight.T.contiguous().T, None, "silu")
    expected = reference(x, state.clone(), weight, activation="silu")
    updated = torch.cat((state[:, :, 1:], x), dim=2)
    original = qwen.causal_conv1d_update
    with conv.accelerated() as counts:
        actual = qwen.causal_conv1d_update(x, state, weight, activation="silu")
    _equal(actual, expected)
    _equal(state, updated)
    assert counts == {"fused": 0, "fallback": 1}
    assert qwen.causal_conv1d_update is original


@pytest.mark.parametrize("kind", ("conv_mismatches", "state_mismatches", "silu_mismatches"))
def test_device_preflight_rejects_drift(monkeypatch, kind):
    result = {"conv_mismatches": 0, "state_mismatches": 0, "silu_mismatches": 0}
    result[kind] = 1
    monkeypatch.setattr(conv, "_probe", lambda *args: result)
    counts = {}
    assert conv._plan(reference, torch.device("cpu"), True, counts) == (False, None)
    assert counts["rejected"] == result


@cuda
@torch.inference_mode()
@pytest.mark.parametrize("fused_silu", (True, False))
def test_gpu_step_and_graph_refresh_after_scope_exit(fused_silu):
    assert conv.probe(fuse_activation=fused_silu) == {
        "channels": 8192,
        "conv_mismatches": 0,
        "silu_mismatches": 0,
        "state_mismatches": 0,
        "lut_bytes": 131072 if fused_silu else 0,
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x, state, weight = conv._samples("cuda")
        expected_state = state.clone()
        address = state.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with conv.accelerated(fuse_activation=fused_silu) as counts:
            first = qwen.causal_conv1d_update(x, state, weight, activation="silu")
            expected = reference(x, expected_state, weight, activation="silu")
            _equal(first, expected)
            _equal(state, expected_state)
            with torch.cuda.graph(graph, stream=stream):
                output = qwen.causal_conv1d_update(x, state, weight, activation="silu")
            assert counts == {"fused": 2, "fallback": 0}
        # Replays must keep the table alive, follow the evolving cache and
        # consume new samples, including a full turnover of all four taps.
        for scale in (0.5, 8.0, 0.0, 0.01, 1.0, 16.0):
            x.normal_().mul_(scale)
            graph.replay()
            expected = reference(x, expected_state, weight, activation="silu")
            _equal(output, expected)
            _equal(state, expected_state)
            assert state.data_ptr() == address
