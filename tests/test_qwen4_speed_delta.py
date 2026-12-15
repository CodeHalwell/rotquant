"""Independent checks against the Transformers one-token torch recurrence."""

from inspect import unwrap
from types import SimpleNamespace

import pytest
import torch

from scripts import qwen4_speed_delta as delta

qwen4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
reference = unwrap(qwen4.torch_recurrent_gated_delta_rule)
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda or not delta._nvcc(),
    reason="requires CUDA and nvcc",
)


def _inputs(device="cpu", seed=917):
    gen = torch.Generator(device=device).manual_seed(seed)

    def sample(*shape):
        return torch.randn(*shape, generator=gen, device=device)

    # Actual convolution layout: partition one contiguous 8192-wide vector.
    packed = sample(1, 1, 8192).half()
    q, k, v = packed.split((2048, 2048, 4096), dim=2)
    return (
        q.view(1, 1, 16, 128),
        k.view(1, 1, 16, 128),
        v.view(1, 1, 32, 128),
        -sample(1, 1, 32).abs(),
        sample(1, 1, 32).half().sigmoid(),
        sample(1, 32, 128, 128),
    )


def _equal(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


@torch.inference_mode()
def test_grouped_vectors_match_reference_without_materialising_repeats():
    q, k, v, g, beta, initial = args = _inputs()
    assert delta._layout(*args)
    assert not delta._layout(q.float(), k, v, g, beta, initial)
    assert not delta._layout(*args[:-1], initial.transpose(-1, -2))
    assert not delta._layout(*args[:-1], None)
    vectors = delta._vectors(q, k)
    normq, normk = vectors[:, 0].repeat_interleave(2, dim=1).chunk(2, dim=1)
    state = initial * g.float().exp()[:, 0, :, None, None]
    diff = (v[:, 0].float() - (state * normk[..., None]).sum(-2)) * beta[:, 0].float().unsqueeze(-1)
    state = state + normk[..., None] * diff.unsqueeze(-2)
    out = (state * normq[..., None]).sum(-2)[:, None].half()
    expected, result = reference(*args, True, True)
    _equal(state, result)
    _equal(out, expected)


def test_live_cache_ownership_excludes_recorded_initial_and_prefill_states():
    hidden = torch.zeros(1, 1, 2048)
    state = torch.empty(1, 32, 128, 128)
    layer = SimpleNamespace(
        record_past=False, is_recurrent_states_initialized={0: True}, recurrent_states={0: state}
    )
    cache = SimpleNamespace(offloading=False, layers=[layer])
    assert delta._owned(cache, 0, hidden) is state
    assert delta._owned(cache, 0, hidden.expand(1, 2, 2048)) is None
    layer.record_past = True
    assert delta._owned(cache, 0, hidden) is None
    layer.record_past = False
    layer.is_recurrent_states_initialized[0] = False
    assert delta._owned(cache, 0, hidden) is None
    assert delta._owned(None, 0, hidden) is None


@torch.inference_mode()
def test_context_restores_hooks_and_leaves_independent_inputs_untouched():
    layer = qwen4.Qwen4MoeTextGatedDeltaNet
    orig = layer.forward
    rule = qwen4.torch_recurrent_gated_delta_rule
    conv = qwen4.causal_conv1d_update
    args = _inputs()
    snapshot = args[-1].clone()
    with pytest.raises(RuntimeError, match="sentinel"), delta.accelerated(inplace=True) as counts:
        assert layer.forward is not orig and qwen4.causal_conv1d_update is conv
        out, final = qwen4.torch_recurrent_gated_delta_rule(*args, True, True)
        assert counts == {"fused": 0, "fallback": 1, "inplace": 0}
        _equal(out, reference(*args, True, True)[0])
        assert final.data_ptr() != args[-1].data_ptr()
        _equal(snapshot, args[-1])
        raise RuntimeError("sentinel")
    assert layer.forward is orig and qwen4.torch_recurrent_gated_delta_rule is rule
    with pytest.raises(ValueError, match="tile"), delta.accelerated(tile=16):
        pass


@gpu
@pytest.mark.parametrize(
    "variant,tile", [("torch", 8), ("state", 4), ("state", 8), ("full", 4), ("full", 8)]
)
@torch.inference_mode()
def test_cuda_bitwise_delta_and_cache_update(variant, tile):
    args = _inputs("cuda")
    state = args[-1]
    with delta.accelerated(variant, inplace=True, tile=tile) as counts:
        for seed in range(3):
            inputs = (*_inputs("cuda", seed)[:-1], state)
            prior = state.clone()
            expected, final = reference(*inputs, True, True)
            out, updated = qwen4.torch_recurrent_gated_delta_rule(*inputs, True, True)
            _equal(prior, state)
            _equal(updated, final)
            _equal(out, expected)
            assert updated.data_ptr() != state.data_ptr()
            token = delta._OWNED.set(state)
            try:
                out, updated = qwen4.torch_recurrent_gated_delta_rule(*inputs, True, True)
            finally:
                delta._OWNED.reset(token)
            assert updated is state
            _equal(updated, final)
            _equal(out, expected)
    assert counts == {"fused": 6, "fallback": 0, "inplace": 3}


@gpu
@pytest.mark.parametrize("variant", delta.VARIANTS)
@torch.inference_mode()
def test_cuda_graph_replays_changed_state_and_inputs(variant):
    static = _inputs("cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        delta._launch(*static, variant, 8, True)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual, state = delta._launch(*static, variant, 8, True)
        for seed in (856, 97):
            args = _inputs("cuda", seed)
            expected, final = reference(*args, True, True)
            for dst, src in zip(static, args, strict=True):
                dst.copy_(src)
            graph.replay()
            _equal(actual, expected)
            _equal(state, final)
    stream.synchronize()
