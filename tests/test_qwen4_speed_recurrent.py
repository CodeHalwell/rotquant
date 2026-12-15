"""Reference checks for fused Gated DeltaNet single-token inference."""

from inspect import unwrap

import pytest
import torch

from scripts import qwen4_speed_recurrent as speed

qwen4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
reference = unwrap(qwen4.torch_recurrent_gated_delta_rule)
cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or speed.triton is None or not torch.version.cuda,
    reason="Requires Triton and NVIDIA CUDA",
)


def _inputs(device="cpu", dtype=torch.float32, length=1):
    gen = torch.Generator(device=device).manual_seed(991)

    def sample(*shape):
        return torch.randn(*shape, device=device, generator=gen)

    # Split strided QKV as produced by a depthwise convolution. Two batch
    # elements and non-square state axes expose value/key layout mistakes.
    mixed = sample(2, length, 256, 2).to(dtype)[..., 1] / 4
    q, k, v = mixed.split([64, 64, 128], dim=-1)
    return (
        q.view(2, length, 2, 32),
        k.view(2, length, 2, 32),
        v.view(2, length, 8, 16),
        -sample(2, length, 8).abs(),
        sample(2, length, 8).sigmoid().to(dtype),
        sample(2, 8, 16, 32).transpose(-1, -2),
    )


def _post_conv(device, dtype):
    # The locked model has 16 key heads, 32 value heads, 128-wide features
    # and a kernel of width 4 on all 8192 convolution channels.
    gen = torch.Generator(device=device).manual_seed(431)

    def sample(*shape):
        return torch.randn(*shape, device=device, generator=gen)

    raw = sample(1, 8192, 1).to(dtype)
    cache = sample(1, 8192, 4).to(dtype)
    weight = (sample(8192, 4) * 0.2).to(dtype)
    past = cache.clone()
    mixed = unwrap(qwen4.causal_conv1d_update)(raw, cache, weight, activation="silu")
    assert torch.equal(cache, torch.cat((past[:, :, 1:], raw), dim=2))
    q, k, v = mixed.transpose(1, 2).split((2048, 2048, 4096), dim=-1)
    return (
        q.reshape(1, 1, 16, 128),
        k.reshape(1, 1, 16, 128),
        v.reshape(1, 1, 32, 128),
        -sample(1, 1, 32).abs(),
        sample(1, 1, 32).sigmoid().to(dtype),
        sample(1, 32, 128, 128),
    )


def _run(args, *, normalize=True, final=True):
    original = qwen4.torch_recurrent_gated_delta_rule
    query, key, value, g, beta, initial = args
    snapshot = None if initial is None else initial.clone()
    expected, state = reference(*args, final, normalize)
    with speed.accelerated() as counts:
        output, result = qwen4.torch_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial,
            output_final_state=final,
            use_qk_l2norm_in_kernel=normalize,
            cu_seqlens=None,
        )
    assert qwen4.torch_recurrent_gated_delta_rule is original
    assert output.shape == value.shape and output.dtype == query.dtype and output.is_contiguous()
    tolerance = {torch.bfloat16: 0.008, torch.float16: 0.001, torch.float32: 2e-5}
    torch.testing.assert_close(output, expected, rtol=tolerance[query.dtype], atol=3e-6)
    if initial is not None:
        assert torch.equal(initial, snapshot)
    if final:
        assert result.shape == state.shape and result.dtype == torch.float32
        assert initial is None or result.data_ptr() != initial.data_ptr()
        torch.testing.assert_close(result, state, atol=3e-6, rtol=2e-5)
    else:
        assert result is None
    return counts


@torch.inference_mode()
def test_real_convolution_and_state_shape_cpu_fallback():
    args = _post_conv("cpu", torch.float32)
    assert speed._layout(*args)
    assert _run(args) == {"fused": 0, "fallback": 1}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cpu_fallback_prefill_and_optional_state(dtype):
    args = _inputs(dtype=dtype, length=3)
    assert not speed._layout(*args)
    assert _run(args) == {"fused": 0, "fallback": 1}
    args = (*_inputs(dtype=dtype)[:-1], None)
    assert speed._layout(*args)
    assert _run(args, normalize=False, final=False) == {"fused": 0, "fallback": 1}


def test_context_restored_after_failure_and_preserves_chunked_rule():
    original = qwen4.torch_recurrent_gated_delta_rule
    chunk = qwen4.torch_chunk_gated_delta_rule
    conv = qwen4.causal_conv1d_update
    with pytest.raises(RuntimeError, match="interrupted"), speed.accelerated() as counts:
        assert qwen4.torch_chunk_gated_delta_rule is chunk
        assert qwen4.causal_conv1d_update is conv
        assert qwen4.torch_recurrent_gated_delta_rule is not original
        raise RuntimeError("interrupted")
    assert counts == {"fused": 0, "fallback": 0}
    assert qwen4.torch_recurrent_gated_delta_rule is original


@cuda
@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_real_convolution_and_fresh_recurrent_state(dtype):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native BF16 requires SM80+")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        args = _post_conv("cuda", dtype)
        assert _run(args) == {"fused": 1, "fallback": 0}
    stream.synchronize()


@cuda
@torch.inference_mode()
def test_cuda_nonsquare_grouped_heads_and_optional_state():
    args = _inputs("cuda")
    assert _run(args, normalize=False) == {"fused": 1, "fallback": 0}
    assert _run((*args[:-1], None), final=False) == {"fused": 1, "fallback": 0}


@cuda
def test_cuda_gradient_path_uses_original():
    args = _inputs("cuda")
    args[0].requires_grad_()
    with speed.accelerated() as counts:
        output, _ = qwen4.torch_recurrent_gated_delta_rule(*args)
        assert counts == {"fused": 0, "fallback": 1} and output.requires_grad
