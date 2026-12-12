"""E1 foundation: rotating the activation then matmul must equal dequant-then-matmul.

We had this backwards once (it cost a whole run), so this is a guard test.
"""
import pytest
import torch
from torch import nn

from rotquant import rotate as rotate_module
from rotquant.linear import QuantLinear
from rotquant.quantize import QuantConfig
from rotquant.rotate import build_rotation


def _max_rel(a, b):
    return ((a - b).abs() / (b.abs().max() + 1e-9)).max().item()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("normalize", [False, True])
def test_cpu_inference_butterflies_match_autograd_path(dtype, normalize):
    generator = torch.Generator().manual_seed(47)
    for width in (2, 4, 8, 16, 64, 128, 256, 1024):
        values = torch.randn((2, width, 5), dtype=dtype, generator=generator).transpose(1, 2)
        original = values.clone()
        with torch.enable_grad():
            expected = rotate_module.fwht(values, normalize)
        with torch.no_grad():
            actual = rotate_module.fwht(values, normalize)
        assert torch.equal(actual, expected)
        assert torch.equal(original, values)


def test_fast_hadamard_disable_flag_bypasses_imported_kernel(monkeypatch):
    class FallbackSelected(Exception):
        pass

    class FakeCudaTensor:
        shape = (1, 2)
        is_cuda = True

    def fail_if_kernel_runs(_value):
        pytest.fail("disabled fast Hadamard kernel was called")

    def stop_at_fallback():
        raise FallbackSelected

    monkeypatch.setenv("ROTQUANT_DISABLE_FAST_HADAMARD", "1")
    monkeypatch.setattr(rotate_module, "_fht_cuda", fail_if_kernel_runs)
    monkeypatch.setattr(rotate_module, "_warn_slow_cuda_fwht", stop_at_fallback)
    with pytest.raises(FallbackSelected):
        rotate_module.fwht(FakeCudaTensor())


def test_fast_hadamard_float64_uses_dtype_generic_fallback(monkeypatch):
    class FallbackSelected(Exception):
        pass

    class FakeCudaDouble:
        shape = (1, 2)
        is_cuda = True
        dtype = torch.float64

        def reshape(self, *_shape):
            raise FallbackSelected

    def fail_if_kernel_runs(_value):
        pytest.fail("float64 was dispatched to the CUDA Hadamard kernel")

    def fail_if_warned():
        pytest.fail("an installed kernel should not be reported as unavailable")

    monkeypatch.delenv("ROTQUANT_DISABLE_FAST_HADAMARD", raising=False)
    monkeypatch.setattr(rotate_module, "_fht_cuda", fail_if_kernel_runs)
    monkeypatch.setattr(rotate_module, "_warn_slow_cuda_fwht", fail_if_warned)
    with pytest.raises(FallbackSelected):
        rotate_module.fwht(FakeCudaDouble())


def test_rotation_orthogonal_and_invariant():
    torch.manual_seed(0)
    d = 256
    for kind in ["none", "fwht", "butterfly", "dense", "learned"]:
        R = build_rotation(kind, d, block=128, seed=1)
        M = R.as_matrix(dtype=torch.float64)
        ortho = (M @ M.T - torch.eye(d, dtype=torch.float64)).abs().max().item()
        assert ortho < 1e-4, f"{kind} not orthogonal: {ortho}"

        x = torch.randn(8, d)
        W = torch.randn(17, d)
        y = x @ W.T
        yr = R.rotate_activation(x) @ R.rotate_weight(W).T
        assert _max_rel(yr, y) < 1e-3, f"{kind} invariance broken: {_max_rel(yr, y)}"

        # Fused inverse round-trips.
        rt = R.inverse_activation(R.rotate_activation(x))
        assert _max_rel(rt, x) < 1e-3


def test_quantlinear_forward_matches_dequant_matmul():
    """forward_quant (rotate activation) == dequant-then-matmul to ~1e-3."""
    torch.manual_seed(0)
    d_in, d_out = 256, 64
    lin = nn.Linear(d_in, d_out, bias=True)
    cfg = QuantConfig(bits=4, codebook="gaussian", scale="mse_search", group_size=128)
    R = build_rotation("fwht", d_in, block=128, seed=3)
    ql = QuantLinear.from_linear(lin, cfg, weight_rotation=R, act_rotation=R)

    x = torch.randn(5, d_in)
    out_forward = ql(x)

    # Reference: rotate activation, then matmul with the (rotated) dequantised weight.
    W_deq = ql.qweight.dequantize()
    ref = R.rotate_activation(x) @ W_deq.T + lin.bias
    assert _max_rel(out_forward, ref) < 1e-3
