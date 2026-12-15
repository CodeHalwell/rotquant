"""Native host conformance and optional CUDA parity for the fused trit kernel."""

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rotquant import trit_cuda
from rotquant.rotate import RandomizedHadamard
from rotquant.trit_cuda import fused_trits
from rotquant.trit_vocab import TritHead
from rotquant.trits import TritLinear, pack_trits


def _case(width, rotation, rows=35, *, bias=False):
    rng = torch.Generator().manual_seed(103)
    codes = torch.randint(-1, 2, (rows, width), dtype=torch.int8, generator=rng)
    scales = ((torch.rand(rows, (width + 127) // 128, generator=rng) + 0.05) / width**0.5).half()
    scales[0, 0] = 2**-24
    layer = TritLinear(
        pack_trits(codes, scales),
        RandomizedHadamard(width, rotation, seed=913),
        torch.randn(rows, generator=rng) if bias else None,
        dtype=torch.float32,
    )
    return layer.eval()


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler or sys.platform == "win32":
        pytest.skip("host conformance requires a POSIX C++ compiler")
    source = Path(__file__).with_name("trit_kernel_host.cpp")
    library = tmp_path_factory.mktemp("cuda-host") / "trits.so"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-fPIC", "-shared", str(source), "-o", str(library)],
        check=True,
    )
    entry = ctypes.CDLL(str(library)).test_trits
    entry.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    entry.restype = None
    return entry


@pytest.mark.parametrize("tokens", [1, 4])
@pytest.mark.parametrize(
    "width,block", [(131, 1), (192, 32), (384, 128), (2560, 512), (2048, 1024)]
)
@torch.inference_mode()
def test_shared_native_fwht_and_packed_lanes(host, tokens, width, block):
    layer = _case(width, block)
    x = torch.randn(tokens, width, generator=torch.Generator().manual_seed(7))
    output = torch.empty(tokens, layer.out_features)
    host(
        x.data_ptr(),
        layer.act_rotation.signs.data_ptr(),
        layer.blocks.data_ptr(),
        output.data_ptr(),
        width,
        layer.out_features,
        block,
        tokens,
    )
    torch.testing.assert_close(output, layer(x), rtol=1e-5, atol=3e-6)


@torch.inference_mode()
def test_cpu_context_is_nested_and_never_invokes_nvcc(monkeypatch):
    def fail():
        raise AssertionError("unexpected build")

    layer = _case(128, 128)
    head = TritHead(layer)
    x = torch.randn(2, 3, 128)
    baseline = layer(x)
    monkeypatch.setattr(trit_cuda, "_nvcc", fail)
    with fused_trits():
        assert torch.equal(layer(x), baseline)
        assert torch.equal(head(x), baseline)
        with fused_trits(strict=True):
            for module in (layer, head):
                with pytest.raises(RuntimeError, match="Linux with NVIDIA CUDA"):
                    module(x)
        assert torch.equal(layer(x), baseline)
    assert torch.equal(layer(x), baseline)


def test_rejects_gradients_or_dense_screening_in_strict_mode():
    layer = _case(128, 128)
    x = torch.randn(1, 128, requires_grad=True)
    with fused_trits(strict=True), pytest.raises(RuntimeError, match="no_grad"):
        layer(x)
    with fused_trits():
        layer(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    with (
        torch.inference_mode(),
        fused_trits(strict=True),
        pytest.raises(RuntimeError, match="dense"),
    ):
        layer.enable_fallback()(x)


def test_checks_all_pointer_extents_before_dispatch():
    x = torch.ones(4, 128)
    layer = _case(128, 128, bias=True)
    assert trit_cuda._layout(layer, x) == (4, 128, 35, 128)
    with pytest.raises(ValueError, match="layout"):
        trit_cuda._layout(layer, x[:, :127])
    layer.bias = layer.bias[1:]
    with pytest.raises(ValueError, match="layout"):
        trit_cuda._layout(layer, x)
    layer.bias = None
    layer.blocks = layer.blocks[:, :, :27]
    with pytest.raises(ValueError, match="layout"):
        trit_cuda._layout(layer, x)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.cuda
    or not sys.platform.startswith("linux")
    or torch.cuda.get_device_capability() < (7, 5)
    or not trit_cuda._nvcc(),
    reason="requires Linux with an NVIDIA SM75+ GPU and nvcc",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "width,block,tokens,with_bias",
    [(131, 1, 1, False), (384, 128, 3, True), (2560, 512, 4, False), (2048, 1024, 9, True)],
)
@torch.inference_mode()
def test_cuda_matches_cpu_on_nondefault_stream(width, block, tokens, with_bias, dtype):
    layer = _case(width, block, bias=with_bias).to(dtype)
    x = torch.randn(1, width, tokens, generator=torch.Generator().manual_seed(217)).to(dtype)
    expected = layer(x.transpose(-1, -2))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), fused_trits(strict=True):
        layer = layer.cuda()
        value = x.cuda().transpose(-1, -2)
        actual = layer(value)
        if not with_bias:
            assert torch.equal(TritHead(layer)(value), actual)
    stream.synchronize()
    tol = 2e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(actual.cpu(), expected, rtol=tol, atol=tol)
