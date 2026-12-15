"""Physical KV descriptors, bit extraction, dispatch and native numerical agreement."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5")

from rotquant import kv_cuda
from rotquant.kv_adaptive import AdaptiveKVConfig
from rotquant.kv_cache import KVQuantConfig
from rotquant.kv_cuda import fused_kv
from rotquant.kv_runtime import RotatedKVLayer
from rotquant.pack import pack_indices


def _host_library(tmp, source):
    compiler = shutil.which("c++")
    if not compiler or sys.platform == "win32":
        pytest.skip("host C++ compiler unavailable")
    src, dst = tmp / "test.cpp", tmp / "test.so"
    src.write_text(source)
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-O2",
            "-I",
            str(Path(kv_cuda.__file__).parent),
            str(src),
            "-o",
            str(dst),
        ],
        check=True,
    )
    return ctypes.CDLL(str(dst))


def test_host_decode_export_accepts_opaque_page_table(tmp_path):
    """Compile the real C wrapper with the GPU launch replaced by a host stub."""
    wrapper = re.search(
        r'extern\s+"C"[^{};]*\brq_kv_decode\s*\([^{};]*\)\s*\{.*?^}',
        kv_cuda._SOURCE.read_text(),
        re.MULTILINE | re.DOTALL,
    )
    assert wrapper is not None
    # Some compilers hide a symbol whose signature names an anonymous-namespace
    # type. Check the caller's C declaration as well as dynamic lookup on all hosts.
    lib = _host_library(
        tmp_path,
        """
#include <type_traits>
using cudaStream_t = void*;
constexpr int cudaSuccess = 0;
const char* cudaGetErrorString(int) { return "launch failed"; }
namespace {
struct Page { int tag; };
template<int D>
int launch(const float*, const Page* table, const float*, float*, float* out,
           int, int, int, int, int, float, cudaStream_t) {
    *out = D + table->tag;
    return cudaSuccess;
}
}
"""
        + wrapper.group()
        + """
using Decode = const char* (*)(const float*, const void*, const float*, float*, float*,
                               int, int, int, int, int, int, float, cudaStream_t);
static_assert(std::is_same_v<decltype(&rq_kv_decode), Decode>);
""",
    )
    decode = lib.rq_kv_decode
    decode.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 6 + [ctypes.c_float, ctypes.c_void_p]
    decode.restype = ctypes.c_char_p
    tag, result = ctypes.c_int(17), ctypes.c_float()
    args = (None, ctypes.byref(tag), None, None, ctypes.byref(result))
    assert decode(*args, 1, 1, 1, 128, 6, 1, 1.0, None) is None
    assert result.value == 128 + tag.value


@pytest.fixture(scope="module")
def decoder(tmp_path_factory):
    lib = _host_library(
        tmp_path_factory.mktemp("kv-code"),
        """
#include "kv_kernel.cu"
extern "C" void decode(const uint32_t *row, int n, int bits, int* out) {
    for (int i = 0; i < n; ++i) out[i] = rq_code(row, i, bits);
}
extern "C" void encode(const float *values, const float *bounds, int n, int bits, uint32_t* out) {
    for (int i = 0; i < n; ++i) {
        uint32_t index = rq_index(values[i], bounds, bits);
        for (int w = 0; w < bits; ++w)
            out[(i >> 5) * bits + w] |= rq_part(index, i & 31, bits, w);
    }
}
""",
    )
    fn = lib.decode
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = None
    lib.encode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.encode.restype = None
    return lib


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_kernel_index_extraction(decoder, bits):
    codes = torch.randint(
        1 << bits, (17, 256), generator=torch.Generator().manual_seed(123), dtype=torch.int32
    )
    packed = pack_indices(codes, bits)
    restored = torch.empty_like(codes)
    decoder.decode(packed.data.data_ptr(), codes.numel(), bits, restored.data_ptr())
    assert torch.equal(codes, restored)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_kernel_write_fragments_cover_boundaries_and_ties(decoder, bits):
    bounds = torch.linspace(-1, 1, (1 << bits) - 1)
    values = torch.randn(256 * 5, generator=torch.Generator().manual_seed(126))
    values[: len(bounds)] = bounds
    expected = pack_indices(torch.bucketize(values, bounds), bits).data
    out = torch.zeros_like(expected)
    decoder.encode(values.data_ptr(), bounds.data_ptr(), values.numel(), bits, out.data_ptr())
    assert torch.equal(expected, out)


@torch.inference_mode()
def test_host_page_descriptors_include_exact_tiers_and_track_changed_tail(monkeypatch):
    layer = RotatedKVLayer(AdaptiveKVConfig(sink_tokens=2, recent_window=3), page_size=5)
    keys, vals = torch.randn(2, 2, 2, 22, 128, generator=torch.Generator().manual_seed(126))
    calls = []
    make_row = kv_cuda._packed_row

    def tracked(*args):
        calls.append(args[3])
        return make_row(*args)

    monkeypatch.setattr(kv_cuda, "_packed_row", tracked)
    for start, stop in ((0, 19), (19, 20), (20, 21), (21, 22)):
        layer.update(keys[:, :, start:stop], vals[:, :, start:stop])
        table, keep = kv_cuda._table(layer, None, None)
        assert table.shape == (2 + len(layer.pages), 10)
        assert table[0].tolist() == [0, 0, keep[0].data_ptr(), keep[1].data_ptr(), 0, 0, 0, 0, 2, 0]
        assert table[-1].tolist() == [
            0,
            0,
            keep[2].data_ptr(),
            keep[3].data_ptr(),
            0,
            0,
            0,
            0,
            3,
            stop - 3,
        ]
        for j, page in enumerate(layer.pages):
            k, v = page
            assert table[j + 1].tolist() == [
                k.packed.bits,
                v.packed.bits,
                k.packed.data.data_ptr(),
                v.packed.data.data_ptr(),
                k.scales.data_ptr(),
                v.scales.data_ptr(),
                k.codebook.centroids.data_ptr(),
                v.codebook.centroids.data_ptr(),
                k.out_features // 4,
                2 + j * 5,
            ]
        for idx, pair in enumerate((layer.sinks, layer.recent)):
            for i, x in enumerate(pair):
                expected = layer.rotations[i].rotate_activation(x.float()).movedim(2, 0)
                assert torch.equal(keep[2 * idx + i], expected)
    assert calls == [2, 7, 12, 12, 17, 17]
    layer.reset()
    assert layer._cuda_descriptors is None


def test_disallow_misaligned_raw_metadata():
    layer = RotatedKVLayer(KVQuantConfig(), page_size=32)
    layer.update(*torch.randn(2, 1, 2, 16, 128))
    layer.pages[0][0].scales = torch.ones(32, 7, dtype=torch.float16)
    with pytest.raises(ValueError, match="tensor storage"):
        kv_cuda._table(layer, None, None)


@pytest.mark.parametrize("dtype", [torch.bool, torch.float16, torch.float32])
def test_mask_expansion_matches_head_mapping(dtype):
    q = torch.empty(2, 3, 4, 128)
    if dtype == torch.bool:
        raw = torch.ones(2, 1, 1, 19, dtype=dtype)
        raw[0, :, :, 3] = False
    else:
        raw = torch.zeros(2, 1, 1, 19, dtype=dtype)
        raw[0, :, :, 3] = torch.finfo(dtype).min
        raw[1, :, :, 1] = -1.5
    bias = kv_cuda._mask(raw, q, 19)
    assert bias.shape == (2, 3, 4, 19)
    assert bias.is_contiguous()
    assert torch.isneginf(bias[0, :, :, 3]).all()
    assert torch.isfinite(bias[1]).all()
    if dtype != torch.bool:
        assert (bias[1, :, :, 1] == -1.5).all()


@torch.inference_mode()
def test_cpu_fallback_is_opt_in_and_nested(monkeypatch):
    def fail():
        raise AssertionError("unexpected compiler lookup")

    monkeypatch.setattr(kv_cuda, "_nvcc", fail)
    layer = RotatedKVLayer(KVQuantConfig(bits=3), page_size=16)
    layer.update(*torch.randn(2, 1, 2, 17, 256))
    q = torch.randn(1, 8, 1, 256)
    ref = layer.attend(q, 1 / 16)
    with fused_kv() as stats:
        assert torch.equal(layer.attend(q, 1 / 16), ref)
        with pytest.raises(RuntimeError, match="NVIDIA CUDA"), fused_kv(strict=True):
            layer.attend(q, 1 / 16)
        assert torch.equal(layer.attend(q, 1 / 16), ref)
    assert torch.equal(layer.attend(q, 1 / 16), ref)
    assert stats == {"cuda": 0, "triton": 0, "fallback": 2}
    with pytest.raises(ValueError, match="backend"), fused_kv(backend="bogus"):
        pass
    with pytest.raises(ValueError, match="native CUDA"), fused_kv(backend="triton", replay=True):
        pass


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not kv_cuda._nvcc()
    or torch.cuda.get_device_capability() < (7, 5),
    reason="requires NVIDIA SM75+ and nvcc",
)
@pytest.mark.parametrize(
    "bits,dim,mask_kind",
    [
        (2, 64, "additive"),
        (3, 128, "bool"),
        (4, 256, None),
        ("mixed", 128, "bool"),
        ("adaptive", 256, "additive"),
        ("exact", 256, None),
    ],
)
@torch.inference_mode()
def test_cuda_matches_reference(bits, dim, mask_kind, monkeypatch):
    options = {"sink_tokens": 3, "recent_window": 6, "group_size": dim // 2}
    if bits == "adaptive":
        cfg = AdaptiveKVConfig(target_bits=3.0, **options)
    elif bits == "mixed":
        cfg = KVQuantConfig(key_bits=4, value_bits=3, **options)
    else:
        cfg = KVQuantConfig(bits=4 if bits == "exact" else bits, **options)
    layer = RotatedKVLayer(cfg, page_size=256)
    dtype = torch.float32 if bits == 2 else torch.float16
    prompt = 4 if bits == "exact" else 3 + 6 + 2 * 256 - 1
    gen = torch.Generator().manual_seed(127)
    with torch.cuda.stream(torch.cuda.Stream()):
        keys, values = torch.randn(2, 2, 2, prompt + 3, dim, generator=gen).to("cuda", dtype)
        queries = torch.randn(2, 2, 8, prompt + 3, dim, generator=gen)[0].to("cuda", dtype)
        layer.update(
            keys[:, :, :prompt], values[:, :, :prompt], prefill_queries=queries[:, :, :prompt]
        )
        for i in range(prompt, prompt + 3):
            layer.update(keys[:, :, i : i + 1], values[:, :, i : i + 1])
            q = queries[:, :, i : i + 1]
            mask = None
            if mask_kind is not None:
                mask = torch.ones(2, 1, 1, i + 1, dtype=torch.bool, device="cuda")
                mask[0] = False
                mask[1, :, :, ::3] = False
                if mask_kind == "additive":
                    mask = torch.full_like(mask, -0.25, dtype=dtype).masked_fill_(
                        ~mask, torch.finfo(dtype).min
                    )
            ref = layer.attend(q, dim**-0.5, mask)
            with monkeypatch.context() as scoped, fused_kv(strict=True) as stats:
                scoped.setattr(layer, "_tiles", lambda: pytest.fail("decoded pages in Python"))
                out = layer.attend(q, dim**-0.5, mask)
            assert stats == {"cuda": 1, "triton": 0, "fallback": 0}
            tol = 0.001 if dtype == torch.float16 else 0.00001
            torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
            with monkeypatch.context() as scoped, fused_kv(strict=True, replay=True) as stats:
                if layer.pages:
                    scoped.setattr(
                        type(layer.pages[0][0]),
                        "dequantize",
                        lambda _: pytest.fail("portable unpack"),
                    )
                replay = layer.attend(q, dim**-0.5, mask)
            assert stats == {"cuda": 1, "triton": 0, "fallback": 0}
            assert torch.equal(replay, ref)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not kv_cuda._nvcc()
    or torch.cuda.get_device_capability() < (7, 5),
    reason="requires NVIDIA SM75+ and nvcc",
)
@pytest.mark.parametrize(
    "config",
    [
        KVQuantConfig(key_bits=2, value_bits=4, group_size=32),
        KVQuantConfig(bits=3, group_size=64, sink_tokens=4, recent_window=4),
        AdaptiveKVConfig(target_bits=3.5, group_size=128, sink_tokens=1, recent_window=3),
    ],
)
@torch.inference_mode()
def test_cuda_write_matches_packed_bytes(config, monkeypatch):
    """Compare every packed word and FP16 scale through append and page rollover."""
    reference = RotatedKVLayer(config, page_size=17)
    candidate = RotatedKVLayer(config, page_size=17)
    gen = torch.Generator().manual_seed(127)
    with torch.cuda.stream(torch.cuda.Stream()):
        k, v = torch.randn(2, 2, 3, 64, 256, generator=gen).to("cuda", torch.float16)
        k[..., 0, :] = 0
        v[..., 12, :] = 0
        from rotquant.quantize import Quantizer

        def fail(*args, **kwargs):
            pytest.fail("expected native write dispatch")

        prompt = 34 + config.sink_tokens + config.recent_window - 1
        for start, stop in ((0, prompt), (prompt, prompt + 1), (prompt + 1, prompt + 2)):
            inputs = (k[:, :, start:stop], v[:, :, start:stop])
            reference.update(*inputs)
            with monkeypatch.context() as scoped, fused_kv(strict=True, backend="cuda"):
                scoped.setattr(Quantizer, "quantize_weight", fail)
                candidate.update(*inputs)
            assert len(reference.pages) == len(candidate.pages)
            for a, b in zip(reference.pages, candidate.pages, strict=True):
                for r, c in zip(a, b, strict=True):
                    assert r.packed.bits == c.packed.bits
                    assert r.packed.shape == c.packed.shape
                    assert torch.equal(r.packed.data, c.packed.data)
                    assert torch.equal(r.scales, c.scales)
