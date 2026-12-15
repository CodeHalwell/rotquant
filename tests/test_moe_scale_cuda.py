"""Exercise the MSE search arithmetic on a host compiler and compare CUDA with Torch."""

import ctypes
import shutil
import subprocess
import sys

import pytest
import torch

from rotquant import moe_scale_cuda as kernel
from rotquant.quantize import QuantConfig, Quantizer, _group_scales_rms


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler or sys.platform == "win32":
        pytest.skip("Host C++ compiler required")
    lib = tmp_path_factory.mktemp("scales") / "test.so"
    source = r"""
    #include "moe_scale_kernel.cu"
    struct Table {
        const float *book;
        float center(int i) const { return book[i]; }
        float bound(int i) const { return 0.5f * (book[i] + book[i + 1]); }
    };
    extern "C" void errors(const float *x, const float *scales, const float *book,
                           float *out, int rows, int n) {
        Table table{book};
        for (int i = 0; i < rows; ++i) {
            float v[32];
            for (int j = 0; j < 32; ++j, x += 4) {
                if (n == 8)
                    v[j] = rq_scale::lane_error<8>(x[0], x[1], x[2], x[3], scales[i], table);
                else
                    v[j] = rq_scale::lane_error<16>(x[0], x[1], x[2], x[3], scales[i], table);
            }
            for (int j = 16; j; j >>= 1)
                for (int k = 0; k < j; ++k) v[k] += v[k + j];
            out[i] = v[0];
        }
    }
    """
    subprocess.run(
        [
            compiler,
            "-x",
            "c++",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-O3",
            "-ffp-contract=off",
            "-I",
            str(kernel._SOURCE.parent),
            "-o",
            str(lib),
            "-",
        ],
        input=source,
        text=True,
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).errors
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
    fn.restype = None
    return fn


def _quantizer(bits):
    return Quantizer(
        QuantConfig(
            bits=bits, group_size=128, codebook="gaussian", scale="mse_search", scale_bits=16
        )
    )


@pytest.mark.parametrize("bits", [3, 4])
def test_host_lane_arithmetic_with_boundaries(host, bits):
    q = _quantizer(bits)
    book = q.codebook.centroids
    bounds = (book[1:] + book[:-1]) / 2
    gen = torch.Generator().manual_seed(809)
    x = torch.randn((67, 128), generator=gen)
    x[0].zero_()
    for i, target in enumerate(
        (bounds, bounds.new_full((), torch.inf), bounds.new_full((), -torch.inf))
    ):
        x[i + 1] = torch.nextafter(bounds, target).repeat(20)[:128]
    scales = torch.rand(67, generator=gen).mul_(1.5).clamp_min_(1e-12)
    scales[:4] = 1
    scales[4] = 1e-12
    actual = torch.empty_like(scales)
    host(*(t.data_ptr() for t in (x, scales, book, actual)), len(x), len(book))
    idx = torch.bucketize(x / scales[:, None], bounds)
    errors = (x - book[idx] * scales[:, None]).square().view(-1, 32, 4)
    a, b, c, d = errors.unbind(-1)
    expected = ((a + b) + c) + d
    for _ in range(5):
        a, b = expected.chunk(2, -1)
        expected = a + b
    assert torch.equal(actual, expected.flatten())


def test_rejects_bad_shapes_dtypes_and_cpu_before_compile(monkeypatch):
    monkeypatch.setattr(kernel, "_nvcc", lambda: pytest.fail("must validate before compilation"))
    wg, rms, grid, book = torch.empty(4, 128), torch.empty(2, 2), torch.empty(41), torch.empty(8)
    with pytest.raises(ValueError, match="CUDA"):
        kernel.search(wg, rms, grid, book)
    with pytest.raises(ValueError, match="FP32"):
        kernel.search(wg, rms.half(), grid, book)
    with pytest.raises(ValueError, match="contiguous"):
        kernel.search(torch.empty(4, 256)[:, ::2], rms, grid, book)
    with pytest.raises(ValueError, match="one RMS"):
        kernel.search(wg, rms[:1], grid, book)
    with pytest.raises(ValueError, match="41"):
        kernel.search(wg, rms, grid[:-1], book)
    with pytest.raises(ValueError, match="centroids"):
        kernel.search(wg, rms, grid, book[:-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits", [3, 4])
@torch.inference_mode()
def test_cuda_scales_match_reference_and_keep_first_tie(bits):
    if not torch.version.cuda or not sys.platform.startswith("linux") or not kernel._nvcc():
        pytest.skip("Requires Linux with NVIDIA CUDA and nvcc")
    if torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("Requires SM75+")
    q = _quantizer(bits)
    with torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator(device="cuda").manual_seed(77)
        # Non-float4-aligned view, odd number of groups and a partial final CTA.
        x = torch.randn(259 * 384 + 1, device="cuda", generator=gen)[1:].view(259, 384)
        x[0].zero_()
        x[1].mul_(1e-10)
        x[2].fill_(1)
        rms = _group_scales_rms(x, 128)
        wg = x.view(-1, 128)
        grid = torch.linspace(*q.cfg.mse_search_bounds, q.cfg.mse_search_grid, device="cuda")
        book = q.codebook.centroids.cuda()
        expected = q.select_scales(x)
        actual = kernel.search(wg, rms, grid, book)
        assert torch.equal(actual, expected)
        assert torch.equal(kernel.search(wg.clone(), rms.flatten(), grid, book), expected.flatten())
        ties = kernel.search(wg, rms, grid.flip(0), torch.zeros_like(book))
        assert torch.equal(ties, rms * grid[-1])
        assert kernel.search(wg[:0], rms[:0], grid, book).shape == (0, 3)
