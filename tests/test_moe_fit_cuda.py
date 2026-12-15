"""Exercise low-bit expert packing on host and compare the fused CUDA fit to Torch."""

import ctypes
import shutil
import subprocess
import sys

import pytest
import torch

from rotquant import moe_fit_cuda as kernel
from rotquant.codebooks import build_scalar_codebook
from rotquant.pack import _unpack_words, pack_indices

cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.cuda
    or not sys.platform.startswith("linux")
    or torch.cuda.get_device_capability() < (7, 5)
    or not kernel._nvcc(),
    reason="Linux with NVIDIA CUDA SM75+ and nvcc required",
)


def _book(bits):
    if bits == 1:
        return torch.tensor([-1.0, 0.0, 1.0])
    return build_scalar_codebook("gaussian", 1 << bits).centroids


def _pack(codes, bits):
    if bits != 1:
        return pack_indices(codes, bits).data.view(torch.uint8).reshape(-1, 16 * bits)
    trits = torch.nn.functional.pad(codes, (0, 2)).view(-1, 26, 5)
    return (trits * trits.new_tensor([1, 3, 9, 27, 81])).sum(-1).byte()


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler or sys.platform == "win32":
        pytest.skip("Host C++ compiler required")
    lib = tmp_path_factory.mktemp("fit") / "host.so"
    source = r"""
    #include "moe_fit_kernel.cu"
    extern "C" void pack(const unsigned *x, uint8_t *y, int n, int bits) {
        for (int row=0; row<n; ++row, x+=128)
            for (int i=0; i<(bits==1 ? 26 : bits*16); ++i)
                *y++=bits==1 ? rq_fit::packed_byte<1>(x,i) :
                     bits==2 ? rq_fit::packed_byte<2>(x,i) :
                     bits==3 ? rq_fit::packed_byte<3>(x,i) : rq_fit::packed_byte<4>(x,i);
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
    fn = ctypes.CDLL(str(lib)).pack
    fn.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2
    fn.restype = None
    return fn


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_host_page_layout_and_tail(host, bits):
    levels = 3 if bits == 1 else 1 << bits
    gen = torch.Generator().manual_seed(536)
    codes = torch.randint(levels, (117, 128), dtype=torch.int32, generator=gen)
    codes[0].fill_(levels - 1)
    expected = _pack(codes, bits)
    actual = torch.empty((len(codes), kernel.PAYLOAD[bits]), dtype=torch.uint8)
    host(codes.data_ptr(), actual.data_ptr(), len(codes), bits)
    assert torch.equal(actual, expected)
    if bits == 1:
        assert actual[0, -1] == 26
        assert (actual[:, -1] < 27).all()


def _transform(x):
    y = x.reshape(-1, 128)
    for step in (1, 2, 4, 8, 16, 32, 64):
        a, b = y.reshape(-1, 2, step).unbind(1)
        y = torch.stack((a + b, a - b), dim=1)
    return y.view_as(x) * 0.08838834764831844


def _decode(packed, signs, bits, book, shape):
    groups = shape[1] * shape[2] // 128
    scales = packed[:, : 2 * groups].contiguous().view(torch.float16).float().view(-1, 1)
    payload = packed[:, 2 * groups :].contiguous()
    assert torch.isfinite(scales).all() and (scales > 0).all()
    if bits == 1:
        pages = payload.view(-1, 26).long()
        assert (pages < 243).all() and (pages[:, -1] < 27).all()
        codes = (pages[..., None] // pages.new_tensor([1, 3, 9, 27, 81])) % 3
        codes = codes.view(-1, 130)[:, :128]
    else:
        codes = _unpack_words(payload.flatten().view(torch.int32), bits).view(-1, 128)
    return _transform(book[codes] * scales).reshape(shape) * signs[:, None, :]


def _reference(w, signs, bits, book):
    x = _transform(w * signs[:, None, :]).view(-1, 128)
    starts = [0.85, 1.0, 1.2, 1.6] if bits == 1 else [0.85, 1.0, 1.2]
    rms = x.square().mean(1, keepdim=True).sqrt()
    bounds = (book[:-1] + book[1:]) / 2
    errors = []
    for factor in starts:
        scale = (rms * factor).clamp_min(2**-24)
        for _ in range(4):
            y = book[torch.bucketize(x / scale, bounds)]
            denom = y.square().sum(1, keepdim=True)
            updated = (x * y).sum(1, keepdim=True) / denom.clamp_min(1e-12)
            scale = torch.where(denom > 0, updated, scale).clamp_min(2**-24)
        scale = scale.half().float()
        error = x - book[torch.bucketize(x / scale, bounds)] * scale
        errors.append(error.square().sum(1))
    return torch.stack(errors).amin(0).sum()


@cuda
@pytest.mark.parametrize("bits", [1, 2, 3, 4])
@torch.inference_mode()
def test_cuda_fit_exact_bytes_and_inverse_and_reference_error(bits):
    with torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator(device="cuda").manual_seed(931)
        # Unaligned weight view, odd matrix and group counts, non-default stream.
        raw = torch.randn(3 * 19 * 384 + 1, device="cuda", generator=gen)
        w = raw[1:].view(3, 19, 384)
        w[0, 0].zero_()
        w[0, 1].mul_(1e-10)
        w[1, 0].fill_(0.03)
        signs = torch.randint(2, (3, 384), device="cuda", generator=gen).to(torch.int8) * 2 - 1
        book = _book(bits).cuda()
        packed, actual = kernel.fit(w, signs, bits, book)
        assert packed.dtype == torch.uint8 and packed.shape == (3, 57 * (2 + kernel.PAYLOAD[bits]))
        assert actual.shape == w.shape and actual.dtype == torch.float32
        assert torch.equal(actual, _decode(packed, signs, bits, book, w.shape))
        expected_error = _reference(w, signs, bits, book)
        torch.testing.assert_close(
            (actual - w).square().sum(), expected_error, rtol=1e-4, atol=1e-7
        )
        assert torch.equal(kernel.fit(w, signs, bits, book)[0], packed)


@cuda
def test_cuda_reject_invalid_values():
    w = torch.ones(1, 1, 128, device="cuda")
    signs = torch.ones((1, 128), dtype=torch.int8, device="cuda")
    book = _book(1).cuda()
    for x, s, c in [
        (w, signs, book.flip(0)),
        (w, signs, book * 0.5),
        (w, signs * 0, book),
        (w * torch.nan, signs, book),
        (w * torch.inf, signs, book),
        (w * 1e8, signs, book),
    ]:
        with pytest.raises(ValueError, match="Invalid"):
            kernel.fit(x, s, 1, c)


def test_shape_and_backend_guards():
    w = torch.zeros(2, 5, 128)
    signs = torch.ones(2, 128, dtype=torch.int8)
    book = _book(1)
    for args, match in [
        ((w, signs, 0, book), "ternary"),
        ((w.half(), signs, 1, book), "FP32"),
        ((w.transpose(0, 1), signs, 1, book), "contiguous"),
        ((w[:, :, :-1].contiguous(), signs, 1, book), "128"),
        ((w, signs.float(), 1, book), "signs"),
        ((w, signs, 3, book), "centroids"),
        ((w, signs, 1, book), "CUDA"),
    ]:
        with pytest.raises(ValueError, match=match):
            kernel.fit(*args)
