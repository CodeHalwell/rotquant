"""Portable contract and real CUDA conformance for fused scalar projections."""

import ctypes
import shutil
import subprocess
import sys

import pytest
import torch
from torch import nn

from rotquant import scalar_cuda
from rotquant.linear import QuantLinear
from rotquant.pack import pack_indices
from rotquant.quantize import QuantConfig
from rotquant.rotate import RandomizedHadamard
from rotquant.scalar_cuda import fused_scalar
from rotquant.vocabulary import PackedOutputHead, VocabularyConfig, quantize_vocabulary


def _layer(bits=3, affine=True, width=384):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(102)
        return QuantLinear.from_linear(
            nn.Linear(width, 37, bias=affine),
            QuantConfig(
                bits=bits,
                group_size=128,
                scale_bits=8 if affine else 16,
                scale_quant_group_size=32,
                codebook="gaussian",
            ),
            RandomizedHadamard(width, block=128, seed=717),
        ).eval()


def _head(bits=6, inverse=True, *, width=384, rows=37, chunk_rows=11):
    w = torch.randn(rows, width, generator=torch.Generator().manual_seed(51)) / 20
    owner = quantize_vocabulary(w, VocabularyConfig(bits=bits, chunk_rows=chunk_rows))
    owner.projection_mode = "dense_equivalent" if inverse else "rotated"
    return PackedOutputHead(owner).eval()


@pytest.fixture(scope="module")
def host_read(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler or sys.platform == "win32":
        pytest.skip("host conformance requires a POSIX C++ compiler")
    library = tmp_path_factory.mktemp("cuda-host") / "scalar.so"
    source = """
#include "scalar_kernel.cu"
extern "C" void test_codes(const uint32_t *p, int32_t *y, int bits, int groups) {
    for (int i=0; i<groups; ++i)
        for (int j=0; j<128; ++j)
            y[128*i+j] = scalar::code(p + i*4*bits, j, bits);
}
extern "C" void test_w6(const uint32_t *p, int32_t *y, int groups) {
    for (int i=0; i<groups; ++i) {
        const uint32_t *words = p + 24*i;
        for (int q=0; q<4; ++q)
            for (int lane=0; lane<32; ++lane) {
                const unsigned word = scalar::w6_word(lane, q);
                if (word >= 24) return;
                y[128*i+32*q+lane] = scalar::w6_code(
                    words[word], word < 23 ? words[word+1] : 0u, lane);
            }
    }
}
"""
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(scalar_cuda._SOURCE.parent),
            "-O2",
            "-shared",
            "-fPIC",
            "-x",
            "c++",
            "-",
            "-o",
            str(library),
        ],
        check=True,
        text=True,
        input=source,
    )
    lib = ctypes.CDLL(str(library))
    lib.test_codes.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2
    lib.test_codes.restype = None
    lib.test_w6.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int]
    lib.test_w6.restype = None
    return lib


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_native_code_extraction_including_group_edges(host_read, bits):
    x = torch.randint(1 << bits, (7, 128), dtype=torch.int32)
    x[0, :] = (1 << bits) - 1
    packed = pack_indices(x, bits)
    y = torch.empty_like(x)
    host_read.test_codes(packed.data.data_ptr(), y.data_ptr(), bits, len(x))
    assert torch.equal(x, y)


def test_native_w6_all_codes_in_every_lane_and_quarter(host_read):
    x = ((torch.arange(64)[:, None] + torch.arange(128) * 17) % 64).int()
    packed = pack_indices(x, 6)
    y = torch.full_like(x, -1)
    host_read.test_w6(packed.data.data_ptr(), y.data_ptr(), len(x))
    assert torch.equal(x, y)


def test_w6_variant_scoped():
    assert scalar_cuda._HEAD.get() == "baseline"
    with scalar_cuda.head_variant("w6"):
        with pytest.raises(ValueError, match="head variant"), scalar_cuda.head_variant("invalid"):
            pass
        with pytest.raises(RuntimeError), scalar_cuda.head_variant("baseline"):
            assert scalar_cuda._HEAD.get() == "baseline"
            raise RuntimeError
        assert scalar_cuda._HEAD.get() == "w6"
    assert scalar_cuda._HEAD.get() == "baseline"


@pytest.mark.parametrize("affine", [False, True])
def test_layout_and_rejection_before_launch(affine):
    q = _layer(5, affine).qweight
    assert scalar_cuda._layout(q, 384) is None
    if affine:
        q.scale_offsets = q.scale_offsets[:-1]
    else:
        q.scales = q.scales[:-1]
    with pytest.raises(ValueError, match="layout"):
        scalar_cuda._layout(q, 384)


@pytest.mark.parametrize("module", [_layer, _head])
@torch.inference_mode()
def test_context_falls_back_or_raises_on_cpu(module, monkeypatch):
    layer = module()
    x = torch.randn(1, 384)
    ref = layer(x)
    monkeypatch.setattr(scalar_cuda, "_nvcc", lambda: pytest.fail("unexpected cuda build"))
    with fused_scalar() as stats:
        assert torch.equal(layer(x), ref)
        with fused_scalar(strict=True), pytest.raises(RuntimeError, match="Linux with NVIDIA"):
            layer(x)
        assert torch.equal(layer(x), ref)
    assert stats == {"linear": 0, "head": 0, "cuda": 0, "triton": 0, "fallback": 2}
    assert torch.equal(layer(x), ref)


def test_training_precision_and_backend_guards():
    x = torch.randn(2, 384, requires_grad=True)
    layer = _layer()
    with fused_scalar(strict=True), pytest.raises(RuntimeError, match="no_grad"):
        layer(x)
    with fused_scalar() as stats:
        layer(x).sum().backward()
    assert x.grad.isfinite().all() and stats["fallback"] == 1
    layer.activation_bits = 8
    with fused_scalar(strict=True), pytest.raises(RuntimeError, match="activation quantization"):
        layer(x)
    with pytest.raises(TypeError), fused_scalar(strict=1):
        pass
    with pytest.raises(ValueError), fused_scalar(backend="unknown"):
        pass
    with pytest.raises(TypeError), fused_scalar(replay=1):
        pass
    with pytest.raises(ValueError), fused_scalar(backend="triton", replay=True):
        pass


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.cuda
    or not sys.platform.startswith("linux")
    or torch.cuda.get_device_capability() < (7, 5)
    or not scalar_cuda._nvcc(),
    reason="requires Linux with an NVIDIA SM75+ GPU and nvcc",
)


@torch.inference_mode()
def test_w6_lookup_preserves_public_checks():
    owner = _head().owner
    with scalar_cuda.head_variant("w6"), fused_scalar(backend="cuda") as stats:
        with pytest.raises(TypeError):
            owner.lookup(torch.tensor([1.5]))
        with pytest.raises(IndexError):
            owner.lookup(torch.tensor([-1]))
        assert "lookup_w6" not in stats


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_w6_lookup_bit_exact_without_host_sync(dtype):
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), fused_scalar(backend="cuda", strict=True) as stats:
        module = _head().to(device="cuda", dtype=torch.float16)
        owner = module.owner
        ids = torch.tensor([[0, 10, 11, 36]], dtype=dtype, device="cuda")
        expected = owner.lookup(ids)
        current = ids[:, :1].clone()
        with scalar_cuda.head_variant("w6"):
            module(expected[:, :1])
            # Capture would fail if the lookup copied an ID back to the host.
            with torch.cuda.graph(graph, stream=stream):
                output = owner.lookup(current)
            results = []
            for i in range(ids.size(1)):
                current.copy_(ids[:, i : i + 1])
                graph.replay()
                results.append(output.clone())
            for invalid in [-1, owner.vocab_size, 2**32 if dtype == torch.int64 else 2**30]:
                current.fill_(invalid)
                graph.replay()
                assert torch.isnan(output).all()
            assert stats["lookup_w6"] == 1
            q = owner.chunks[0]
            q.packed.data = q.packed.data.clone()
            assert scalar_cuda.lookup_if_enabled(owner, current) is None
        with scalar_cuda.head_variant("w6-head"), pytest.raises(IndexError):
            owner.lookup(current)
    stream.synchronize()
    assert torch.equal(torch.cat(results, 1).view(torch.int16), expected.view(torch.int16))


@requires_cuda
@pytest.mark.parametrize("width,rows,chunk_rows", [(128, 7, 7), (2560, 485, 2)])
@torch.inference_mode()
def test_w6_head_bit_exact_across_chunks_and_cuda_graph(width, rows, chunk_rows):
    # Match the T4 checkpoint's 243 independent allocations and partial final chunk.
    module = _head(width=width, rows=rows, chunk_rows=chunk_rows)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), fused_scalar(backend="cuda", strict=True) as stats:
        module.to(device="cuda", dtype=torch.float16)
        x = torch.randn(1, 1, width * 2, generator=torch.Generator().manual_seed(7))
        x = x.to(device="cuda", dtype=torch.float16)[..., ::2]
        baseline = module(x)
        prompt = module(x.expand(1, 2, -1))
        with scalar_cuda.head_variant("w6"):
            tuned = module(x)
            prompt_tuned = module(x.expand(1, 2, -1))
            # The cache must track storage relocation before warming for graph capture.
            q = module.owner.chunks[-1]
            q.packed.data = q.packed.data.clone()
            q.scales = q.scales.clone()
            relocated = module(x)
            with torch.cuda.graph(graph, stream=stream):
                captured = module(x)
            graph.replay()
    stream.synchronize()
    assert stats["head"] == stats["cuda"] == 6
    assert stats["head_w6"] == 3
    for result in (tuned, relocated, captured):
        assert torch.equal(result.view(torch.int16), baseline.view(torch.int16))
    assert torch.equal(prompt_tuned.view(torch.int16), prompt.view(torch.int16))


@requires_cuda
@pytest.mark.parametrize(
    "bits,tokens,kind",
    [
        (2, 1, "affine"),
        (3, 1, "affine"),
        (4, 1, "affine"),
        (5, 1, "affine"),
        (3, 4, "affine"),
        (5, 17, "affine"),
        (4, 128, "plain"),
        (8, 3, "plain"),
        (4, 1, "rotated"),
        (5, 5, "dense"),
        (6, 1, "dense"),
        (8, 17, "rotated"),
    ],
)
@torch.inference_mode()
def test_cuda_matches(bits, tokens, kind):
    head = kind in {"dense", "rotated"}
    dtype = torch.float32 if tokens == 3 else torch.float16
    width = 384 if head else 2560
    module = _head(bits, kind == "dense") if head else _layer(bits, kind == "affine", width)
    x = torch.randn(1, tokens, width * 2, generator=torch.Generator().manual_seed(271))
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        module.to(device="cuda", dtype=dtype)
        x = x.to(device="cuda", dtype=dtype)[..., ::2]
        expected = module(x)
        with fused_scalar(strict=True, backend="cuda") as stats:
            actual = module(x)
            if head:
                # Relocating a chunk must invalidate the device pointer table.
                q = module.owner.chunks[1]
                q.packed.data = q.packed.data.clone()
                q.scales = q.scales.clone()
                repeated = module(x)
    stream.synchronize()
    assert stats["fallback"] == 0
    assert stats["cuda"] == stats["head" if head else "linear"] == (2 if head else 1)
    tol = 0.002 if dtype == torch.float16 else 2e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    if head:
        assert torch.equal(actual, repeated)


@requires_cuda
@pytest.mark.parametrize(
    "bits,tokens,kind",
    [
        (3, 1, "affine"),
        (4, 128, "affine"),
        (5, 17, "plain"),
        (6, 1, "dense"),
        (6, 128, "dense"),
        (6, 5, "rotated"),
    ],
)
@torch.inference_mode()
def test_replay_matches_exactly(monkeypatch, bits, tokens, kind):
    monkeypatch.setenv("ROTQUANT_DISABLE_FAST_HADAMARD", "1")
    head = kind in {"dense", "rotated"}
    width = 384 if head else 2560
    module = _head(bits, kind == "dense") if head else _layer(bits, kind == "affine", width)
    module.to(device="cuda", dtype=torch.float16)
    x = torch.randn(1, tokens, 2 * width, generator=torch.Generator().manual_seed(71))
    x = x.to(device="cuda", dtype=torch.float16)[..., ::2]
    linear = torch.nn.functional.linear
    calls = []

    def capture(act, weight, bias=None):
        calls.append((act, weight, bias))
        return linear(act, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", capture)
    expected = module(x)
    reference, calls = calls, []
    with fused_scalar(strict=True, backend="cuda", replay=True) as stats:
        actual = module(x)
    assert stats["cuda"] == stats["head" if head else "linear"] == 1
    assert stats["fallback"] == 0
    assert len(calls) == len(reference) == (len(module.owner.chunks) if head else 1)
    for args, ref in zip(calls, reference):
        assert args[2] is ref[2]
        for got, want in zip(args[:2], ref[:2]):
            torch.testing.assert_close(got, want, atol=0, rtol=0, check_stride=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize("width", [384, 2560])
@torch.inference_mode()
def test_cached_head_is_exact_and_scoped(width):
    head = _head(width=width).to(device="cuda", dtype=torch.float16)
    snapshot = scalar_cuda.CachedW6Head(head.owner)
    assert snapshot.nbytes == width * head.owner.vocab_size * 2
    x = torch.randn(1, 1, width * 2, device="cuda", dtype=torch.float16)[..., ::2]
    with fused_scalar(backend="cuda", strict=True) as stats, scalar_cuda.head_variant("w6"):
        with snapshot.active():
            baseline = head(x)
            cached = head(x)
            head(x.expand(1, 2, -1))
        restored = head(x)
    assert stats["head"] == 4 and stats["cached_head"] == 1 and stats["head_w6"] == 2
    for result in (cached, restored):
        assert torch.equal(result.view(torch.int16), baseline.view(torch.int16))
