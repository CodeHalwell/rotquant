"""Exact C++17 body/PLE parity. ROTQUANT_QWEN4_MODELS optionally lists model roots."""

import ctypes as ct
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("safetensors")

from safetensors import safe_open

from scripts import native_hashing
from scripts import qwen4_small_body as body
from scripts import qwen4_small_table as table

BRIDGE = r"""
#include "qwen4_body.h"

extern "C" int read_rows(size_t n, size_t width, unsigned bits, const rq4::Bytes * p,
                         size_t first, size_t count, uint16_t * dst, float * fp32) {
    try {
        if (bits <= 3) {
            const rq4::NGram shard(n, bits, p[0], p[2], p[3]);
            for (size_t i = 0; i < count; ++i) {
                shard.row_bf16(first + i, dst + i * 128);
                shard.row(first + i, fp32 + i * 128);
            }
        } else {
            const rq4::Body body(n, width, bits, p[0], p[1], p[2], p[3]);
            if (count == 1) body.row_bf16(first, dst);
            else body.decode_bf16(first, count, dst);
            for (size_t i = 0; i < count; ++i)
                body.row(first + i, fp32 + i * width);
        }
        return 0;
    } catch (const std::invalid_argument &) { return 1; }
      catch (const std::out_of_range &) { return 2; }
}

extern "C" int read_sparse(size_t n, size_t kept, unsigned bits, const rq4::Bytes * p,
                           const rq4::Bytes * extra, size_t index, float * out,
                           unsigned part, float amplitude, uint16_t * bf16) {
    try {
        const rq4::NGram shard(n, bits, p[0], p[2], p[3], kept, extra[0], extra[1],
                               extra[2], part, amplitude);
        shard.row(index, out);
        if (bf16) shard.row_bf16(index, bf16);
        return 0;
    } catch (const std::invalid_argument &) { return 1; }
      catch (const std::out_of_range &) { return 2; }
}

extern "C" int read_dense17(size_t n, const rq4::Bytes * p, size_t index, float * out,
                            const rq4::Bytes * hot, size_t row_bytes) {
    try {
        const rq4::Dense17 shard(n, p[0], p[1], p[2], p[3], hot[0], row_bytes);
        shard.row(index, out);
        return 0;
    } catch (const std::invalid_argument &) { return 1; }
      catch (const std::out_of_range &) { return 2; }
}

extern "C" int read_trellis(size_t n, unsigned bits, const rq4::Bytes * p,
                            size_t index, float * out) {
    try {
        const rq4::Trellis shard(n, bits, p[0], p[1], p[2]);
        shard.row(index, out);
        return 0;
    } catch (const std::invalid_argument &) { return 1; }
      catch (const std::out_of_range &) { return 2; }
}

extern "C" int read_mixed(size_t n, size_t kept, unsigned bits, const rq4::Bytes * p,
                          size_t index, float * out) {
    try {
        const rq4::DenseMixed shard(n, kept, bits, p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
        shard.row(index, out);
        return 0;
    } catch (const std::invalid_argument &) { return 1; }
      catch (const std::out_of_range &) { return 2; }
}
"""


class _Bytes(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("size", ct.c_size_t)]


def _descriptor(*tensors):
    return (_Bytes * max(4, len(tensors)))(
        *(_Bytes(t.data_ptr(), t.nbytes) if t is not None else _Bytes() for t in tensors)
    )


@pytest.fixture(scope="module")
def read_rows(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 compiler required")
    output = tmp_path_factory.mktemp("qwen4-body") / "read.so"
    include = Path(__file__).resolve().parents[1] / "native"
    cmd = [compiler, "-std=c++17", "-fPIC", "-shared", "-O3", "-Wall", "-Wextra", "-Werror"]
    subprocess.run(
        [*cmd, f"-I{include}", "-x", "c++", "-", "-o", output], input=BRIDGE.encode(), check=True
    )
    lib = ct.CDLL(str(output))
    run = lib.read_rows
    size, ptr = ct.c_size_t, ct.c_void_p
    run.argtypes = [size, size, ct.c_uint, ct.POINTER(_Bytes), size, size, ptr, ptr]
    run.restype = ct.c_int
    run.sparse = lib.read_sparse
    run.sparse.argtypes = [
        size,
        size,
        ct.c_uint,
        ct.POINTER(_Bytes),
        ct.POINTER(_Bytes),
        size,
        ptr,
        ct.c_uint,
        ct.c_float,
        ptr,
    ]
    run.sparse.restype = ct.c_int
    run.dense17 = lib.read_dense17
    run.dense17.argtypes = [size, ct.POINTER(_Bytes), size, ptr, ct.POINTER(_Bytes), size]
    run.dense17.restype = ct.c_int
    run.trellis = lib.read_trellis
    run.trellis.argtypes = [size, ct.c_uint, ct.POINTER(_Bytes), size, ptr]
    run.trellis.restype = ct.c_int
    run.mixed = lib.read_mixed
    run.mixed.argtypes = [size, size, ct.c_uint, ct.POINTER(_Bytes), size, ptr]
    run.mixed.restype = ct.c_int
    return run


def _compare(read, n, bits, data, first, expected):
    count, width = expected.shape
    bf = torch.empty_like(expected)
    fp = torch.empty_like(expected, dtype=torch.float32)
    assert read(n, width, bits, data, first, count, bf.data_ptr(), fp.data_ptr()) == 0
    assert torch.equal(bf.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(fp.view(torch.int32), expected.float().view(torch.int32))


@torch.inference_mode()
def _body(read, name, bits, words, scales, signs, book, first, count):
    part = slice(first, first + count)
    data = {f"{name}.words": words[part], f"{name}.scales": scales[part], f"{name}.signs": signs}
    handle = SimpleNamespace(get_tensor=data.__getitem__)
    spec = {"bits": bits, "shape": [count, signs.numel()]}
    expected = body._decode(handle, name, spec, book, "cpu")
    _compare(read, len(words), bits, _descriptor(words, scales, signs, book), first, expected)


@pytest.mark.parametrize("bits", [4, 5, 6])
def test_dense_rows_and_chunks(read_rows, bits):
    rng = torch.Generator().manual_seed(400 + bits)
    codes = torch.randint(1 << bits, (5, 384), generator=rng)
    words = body._words(codes, bits).view(5, -1)
    scales = torch.rand(5, 3, generator=rng).half()
    scales[-1] = torch.tensor([0, 2**-24, 65504], dtype=torch.float16)
    signs = torch.randint(2, (384,), generator=rng, dtype=torch.int8) * 2 - 1
    book = body._quantizer(bits, "cpu").codebook.centroids
    for first, count in ((0, 1), (1, 4), (4, 1)):
        _body(read_rows, "projection", bits, words, scales, signs, book, first, count)


@torch.inference_mode()
def _ngram(read, bits, rows, signs, book, first, count):
    expected = table._decode(rows[first : first + count], bits, signs, book)
    _compare(read, len(rows), bits, _descriptor(rows, None, signs, book), first, expected)


@pytest.mark.parametrize("bits", [1, 2, 3])
def test_mixed_ngram_shards(read_rows, bits):
    rng = torch.Generator().manual_seed(900 + bits)
    signs = torch.randint(2, (128,), generator=rng, dtype=torch.int8) * 2 - 1
    x = torch.randn(19, 128, generator=rng)
    x[0].zero_()
    book = table._book(bits) if bits > 1 else None
    rows, _ = table._fit(x, signs, bits, book)
    _ngram(read_rows, bits, rows, signs, book, 0, 19)
    _ngram(read_rows, bits, rows, signs, book, 18, 1)


@pytest.mark.parametrize("bits", [0, 1, 2, 3])
@pytest.mark.parametrize("projected", [False, True])
def test_sparse_ngram_rank_and_fallback(read_rows, bits, projected):
    rng = torch.Generator().manual_seed(150 + bits)
    signs = torch.randint(2, (128,), dtype=torch.int8, generator=rng) * 2 - 1
    x = torch.randn(5, 128, generator=rng)
    book = table._book(bits) if bits > 1 else None
    if bits:
        rows, _ = table._fit(x, signs, bits, book)
        expected = table._decode(rows, bits, signs, book).float()
    else:
        scale = x.abs().mean(1, keepdim=True).half()
        codes = ((x >= 0).view(5, 16, 8) << torch.arange(8)).sum(-1).byte()
        rows = torch.cat((codes, scale.view(torch.uint8)), dim=1)
        expected = (table.fwht(x.sign() * scale.float()) * signs).bfloat16().float()
    # Include both sides of a word boundary, a skipped word and the last valid bit.
    retained = [0, 63, 64, 192, 198]
    mask = torch.zeros(33, dtype=torch.uint8)[1:]
    for i in retained:
        mask[i // 8] |= 1 << (i % 8)
    fallback = torch.randn(4 if projected else 1, 128, generator=rng)
    cold = torch.zeros(50, dtype=torch.uint8) if projected else None
    if projected:
        for i in range(199):
            if i not in retained:
                cold[i // 4] |= (i % 4) << (2 * (i % 4))
    data = _descriptor(rows, None, signs, book)
    extra = _descriptor(mask, fallback, cold)
    out = torch.empty(128)
    bf16 = torch.empty(128, dtype=torch.bfloat16)

    def run(index, kept=5):
        return read_rows.sparse(
            199, kept, bits, data, extra, index, out.data_ptr(), 0, 0.0, bf16.data_ptr()
        )

    for i in [64, 195, 63, 0, 198, 128, 129, 130, 197, 192, 64]:
        assert run(i) == 0
        want = expected[retained.index(i)] if i in retained else fallback[i % len(fallback)]
        assert torch.equal(want.view(torch.int32), out.view(torch.int32))
        assert torch.equal(want.bfloat16().view(torch.int16), bf16.view(torch.int16))
    assert run(199) == 2
    assert run(0, kept=0) == run(0, kept=200) == 1
    mask[0] ^= 1
    assert run(0) == 1
    mask[24] |= 128  # restore the population via an invalid padding bit
    assert run(0) == 1
    mask[24] ^= 128
    mask[0] ^= 1
    if projected:
        cold[-1] |= 64  # unused high bits after row 198
        assert run(0) == 1
        cold[-1] ^= 64
        cold[15] |= 192  # retained row 63 must have code zero
        assert run(0) == 1
        cold[15] ^= 192
        extra[2].size -= 1
        assert run(0) == 1
        extra[2].size += 1
    fallback[-1, -1] = torch.inf
    assert run(0) == 1
    if not bits:
        fallback[-1, -1] = 0
        rows[0, -2:] = 0
        assert run(0) == 1


@pytest.mark.parametrize("projected", [False, True])
def test_sparse_noise_is_keyed_by_original_id_and_shard(read_rows, projected):
    rows = torch.zeros(1, 18, dtype=torch.uint8)
    rows[0, 17] = 60  # FP16 scale 1
    signs = torch.ones(128, dtype=torch.int8)
    mask = torch.zeros(16, dtype=torch.uint8)
    mask[0] = 1
    fallback = torch.arange(512 if projected else 128, dtype=torch.float32).reshape(-1, 128) / 311
    cold = torch.zeros(17, dtype=torch.uint8) if projected else None
    if projected:
        cold[0] = 3 << 2
        cold[-1] = 2 << 2
    data, extra = _descriptor(rows, None, signs, None), _descriptor(mask, fallback, cold)
    out = torch.empty(128)

    def run(part, index, amplitude):
        return read_rows.sparse(66, 1, 0, data, extra, index, out.data_ptr(), part, amplitude, None)

    # SplitMix64 golden words for the two halves of each original row.
    cases = [
        (0, 1, 0x975835DE1C9756CE, 0x1D0B14E4DB018FED),
        (127, 1, 0xFDF1A2428D4B6AE0, 0x85CDC620D40408F9),
        (127, 65, 0xBDD04C02D83090A7, 0x696C8FE826FD4571),
    ]
    for part, index, lo, hi in [*cases, cases[0]]:
        assert run(part, index, 0.1) == 0
        base = fallback[(3 if index == 1 else 2) if projected else 0]
        noise = [0.1 if (word >> j) & 1 else -0.1 for word in (lo, hi) for j in range(64)]
        assert torch.equal(out, base + torch.tensor(noise))
    assert run(127, 0, 0.0) == 0
    baseline = out.clone()
    assert run(127, 0, 1.0) == 0 and torch.equal(baseline, out)
    assert run(128, 1, 0.1) == 1
    for bad in [float("nan"), float("inf"), -0.01, 1.01]:
        assert run(0, 1, bad) == 1


def _dense17(read, rows, lut, scales, bias, indices, *, exact=False, hot=None):
    data = _descriptor(rows, lut, scales, bias)
    out = torch.empty(128, dtype=torch.float32)
    extras = _descriptor(hot)
    if hot is not None:
        ids = hot[:, :4].contiguous().view(torch.int32).flatten()
        assert torch.all(ids[1:] > ids[:-1]) and 0 <= ids[0] and ids[-1] < len(rows)
        indices = [*indices, int(ids[0]), int(ids[len(ids) // 2]), int(ids[-1])]
    for i in indices:
        raw = rows[i].long()
        expected = bias + scales[raw[16] if len(raw) == 17 else 0] * lut[raw[:16]].flatten()
        if hot is not None and (ids == i).any():
            blocks = hot[ids == i, 4:].reshape(4, 18)
            d = blocks[:, :2].contiguous().view(torch.float16).float()
            qs = torch.cat((blocks[:, 2:] & 15, blocks[:, 2:] >> 4), dim=1).long()
            # ggml IQ4_NL nonlinear values in low-half, high-half order.
            values = torch.tensor(
                [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
            )
            expected = (d * values[qs]).flatten()
        assert read.dense17(len(rows), data, i, out.data_ptr(), extras, len(raw)) == 0
        if exact:
            assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
        else:
            torch.testing.assert_close(out, expected)


def _trellis(read, bits, rows, bias, book, indices):
    data = _descriptor(rows, bias, book)
    out = torch.empty(128)
    for i in indices:
        assert read.trellis(len(rows), bits, data, i, out.data_ptr()) == 0
        value = int.from_bytes(bytes(rows[i, :16].tolist()), "little")
        keys = [
            sum(((value >> ((j - b) % 128)) & 1) << b for b in range(bits + 1)) for j in range(128)
        ]
        scale = rows[i, 16].float() * 0.0025
        assert torch.equal(out, bias + scale * book[keys])


@pytest.mark.parametrize("bits", [8, 10, 12])
def test_trellis_wrap_and_row_scale(read_rows, bits):
    generator = torch.Generator().manual_seed(68)
    rows = torch.randint(0, 256, (8, 17), generator=generator, dtype=torch.uint8)
    rows[0, -1], rows[7, -1] = 255, 0
    bias = torch.randn(128, generator=generator)
    book = torch.randn(2 << bits, generator=generator)
    _trellis(read_rows, bits, rows, bias, book, (7, 3, 0, 3))


def test_trellis_invalid_inputs(read_rows):
    rows = torch.zeros(3, 17, dtype=torch.uint8)
    bias = torch.zeros(128)
    book = torch.zeros(2048)
    data = _descriptor(rows, bias, book)
    out = torch.empty(128)

    def run(n=3, bits=10, index=0):
        return read_rows.trellis(n, bits, data, index, out.data_ptr())

    assert run() == 0 and run(index=3) == 2
    assert run(n=0) == run(n=2**63) == run(bits=8) == run(bits=32) == 1
    assert read_rows.trellis(3, 10, data, 0, None) == 1
    for item in data[:3]:
        item.size -= 1
        assert run() == 1
        item.size += 1
    book[-1] = torch.inf
    assert run() == 1
    book[-1] = 0
    bias[0] = torch.nan
    assert run() == 1


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX mmap")
def test_trellis_bundle_settings(tmp_path):
    """Exercise real Bundle manifest and environment checks without a model download."""
    root = Path(__file__).resolve().parents[1]
    llama = root / "third_party/llama.cpp"
    compiler = shutil.which("c++")
    if not compiler or not (llama / "vendor/nlohmann/json.hpp").is_file():
        pytest.skip("C++17 compiler and llama.cpp headers required")
    program = r"""
        #include "qwen4_llama.h"
        // Only non-hybrid experts use the GGML half conversion.
        extern "C" float ggml_fp16_to_fp32(ggml_fp16_t) { std::abort(); }
        int main(int, char ** argv) {
            try {
                rq4::Bundle bundle(argv[1], true);
                float out[128];
                bundle.lookup(128 * rq4::Bundle::rows - 1, out);
                return out[0] == 0.f ? 0 : 2;
            } catch (const std::exception &) { return 1; }
        }
    """
    binary = tmp_path / "bundle"
    includes = [root / "native", llama / "src/models", llama / "ggml/include"]
    subprocess.run(
        [compiler, "-std=c++17", *(f"-I{p}" for p in includes), "-x", "c++", "-", "-o", binary],
        input=program.encode(),
        check=True,
    )
    n = 1_250_028
    layout = {
        "format": "rotquant-qwen4-trellis-v1",
        "row_bytes": 17,
        "rows_per_part": n,
        "width": 128,
        "state_bits": 10,
    }
    # A single sparse file backs all 128 views. No expert weights or GGUF required.
    tensors = {
        "bias": {"dtype": "F32", "shape": [128], "data_offsets": [0, 512]},
        "book": {"dtype": "F32", "shape": [2048], "data_offsets": [512, 8704]},
        "rows": {"dtype": "U8", "shape": [n, 17], "data_offsets": [8704, 8704 + n * 17]},
    }
    header = json.dumps(tensors).encode()
    header += b" " * (-len(header) % 8)
    path = tmp_path / "fixture"
    with path.open("xb") as file:
        file.write(len(header).to_bytes(8, "little") + header)
        file.truncate(file.tell() + 8704 + n * 17)
    digest = native_hashing.digest(path)
    parts = []
    for i in range(128):
        os.link(path, tmp_path / f"{i:03d}-{digest}.safetensors")
        parts.append({"part": i, "bytes": path.stat().st_size, "sha256": digest})

    def run(**settings):
        (tmp_path / "manifest.json").write_text(
            json.dumps({"config": {"layout": layout}, "parts": parts})
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith("RQ4_")}
        env.update(RQ4_DENSE17="trellis10")
        env.update(settings)
        return subprocess.run([binary, tmp_path], check=False, env=env).returncode

    assert run() == 0
    for mode in ("", "1", "trellis8", "trellis010", "trellis10extra"):
        assert run(RQ4_DENSE17=mode) == 1
    assert run(RQ4_HOT_FILE="") == run(RQ4_SPARSE_PLE="2") == 1
    layout["state_bits"] = 10.0
    assert run() == 1
    layout["state_bits"] = 10
    parts[-1]["hot"] = 1
    assert run() == 1


def test_dense17_shared_codebook_and_fp32_output(read_rows):
    # Exercise all codes in each group and every scale, including 0 and 255.
    rows = (torch.arange(256)[:, None] + 13 * torch.arange(17)).to(torch.uint8)
    lut = (torch.arange(2048, dtype=torch.float32).reshape(256, 8) - 1023) / 512
    scales = torch.arange(256, dtype=torch.float32) / 256
    bias = (torch.arange(128, dtype=torch.float32) - 37) / 1024
    _dense17(read_rows, rows, lut, scales, bias, range(len(rows)), exact=True)


@pytest.mark.parametrize("stride", [16, 17])
def test_dense17_iq4_nl_overrides(read_rows, stride):
    rows = (torch.arange(259)[:, None] + 5 * torch.arange(stride)).to(torch.uint8)
    lut = torch.arange(2048, dtype=torch.float32).reshape(256, 8) / 512
    scales = (1 + torch.arange(256, dtype=torch.float32)) / 64
    bias = torch.arange(128, dtype=torch.float32) / 1024
    hot = torch.empty((3, 76), dtype=torch.uint8)
    hot[:, :4] = torch.tensor([0, 17, 257], dtype=torch.int32).view(torch.uint8).reshape(3, 4)
    blocks = hot[:, 4:].view(3, 4, 18)
    d = torch.tensor(
        [[-2.0, 0.25, -0.5, 3.0], [0.0, -0.0, 2**-24, -(2**-24)], [65504, -65504, 1, -1]],
        dtype=torch.float16,
    )
    blocks[:, :, :2] = d.view(torch.uint8).reshape(3, 4, 2)
    q = torch.arange(16)
    blocks[:, :, 2:] = (q + 16 * (15 - q)).to(torch.uint8)
    _dense17(read_rows, rows, lut, scales, bias, (1, 16, 18, 256, 258), hot=hot, exact=True)


def test_dense17_invalid_overrides(read_rows):
    rows = torch.zeros((5, 17), dtype=torch.uint8)
    lut, scales, bias = torch.ones(256, 8), torch.ones(256), torch.ones(128)
    data = _descriptor(rows, lut, scales, bias)
    hot = torch.zeros((2, 76), dtype=torch.uint8)
    extra = _descriptor(hot)
    out = torch.empty(128)

    def run():
        return read_rows.dense17(len(rows), data, 0, out.data_ptr(), extra, 17)

    for ids in ([1, 1], [2, 1], [3, 5]):
        hot[:, 0] = torch.tensor(ids)
        assert run() == 1
    hot[:, 0] = torch.tensor([1, 3])
    assert run() == 0
    extra[0].size -= 1
    assert run() == 1
    extra[0].size += 1
    for bad in (torch.inf, -torch.inf, torch.nan):
        # A bad last block must fail at load, including when row zero is requested.
        hot[-1, -18:-16] = torch.tensor([bad], dtype=torch.float16).view(torch.uint8)
        assert run() == 1


def test_dense17_invalid_inputs(read_rows):
    rows = torch.full((3, 17), 255, dtype=torch.uint8)
    lut = torch.ones(256, 8)
    scales = torch.ones(256)
    bias = torch.zeros(128)
    data = _descriptor(rows, lut, scales, bias)
    out = torch.empty(128)

    def run(n=3, i=2, stride=17):
        return read_rows.dense17(n, data, i, out.data_ptr(), _descriptor(None), stride)

    assert run() == 0
    assert run(i=3) == 2
    assert run(n=0) == run(n=2**63) == 1
    assert run(stride=0) == run(stride=16) == run(stride=18) == 1
    assert read_rows.dense17(3, data, 0, None, _descriptor(None), 17) == 1
    for item in data:
        item.size -= 1
        assert run() == 1
        item.size += 1
    for i, tensor in enumerate((lut, scales, bias), start=1):
        data[i].data += 1
        assert run() == 1
        data[i].data -= 1
        for bad in (torch.inf, -torch.inf, torch.nan):
            tensor.flatten()[-1] = bad
            assert run() == 1
        tensor.flatten()[-1] = 0
    assert run() == 0


def _mixed_data(n, bits, selected):
    rng = torch.Generator().manual_seed(525 + bits)
    mask = torch.zeros(((n + 63) // 64) * 8, dtype=torch.uint8)
    for i in selected:
        mask[i // 8] |= 1 << (i % 8)
    hot = torch.randint(256, (len(selected), 33), dtype=torch.uint8, generator=rng)
    cold = torch.randint(256, (n - len(selected), 2 * bits + 1), dtype=torch.uint8, generator=rng)
    lut = (torch.arange((1 << bits) * 8).reshape(-1, 8) - 301) / 128
    book = torch.tensor([-1.25, -0.125, 0.375, 1.75])
    scales = torch.arange(256) / 64
    bias = (torch.arange(128) - 17) / 1024
    return mask, hot, cold, lut, book, scales, bias


def _mixed(read, n, bits, tensors, indices, *, exact=False):
    mask, hot, cold, lut, book, scales, bias = tensors
    data = _descriptor(*tensors)
    out = torch.empty(128, dtype=torch.float32)
    packed = int.from_bytes(bytes(mask.tolist()), "little")
    assert packed.bit_count() == len(hot) and packed.bit_length() <= n
    for i in indices:
        before = (packed & ((1 << i) - 1)).bit_count()
        selected = (packed >> i) & 1
        raw = hot[before] if selected else cold[i - before]
        width, count = (2, 128) if selected else (bits, 16)
        value = int.from_bytes(bytes(raw[:-1].tolist()), "little")
        codes = [(value >> (j * width)) % (1 << width) for j in range(count)]
        q = book[codes] if selected else lut[codes].flatten()
        expected = bias + scales[int(raw[-1])] * q
        assert read.mixed(n, len(hot), bits, data, i, out.data_ptr()) == 0
        if exact:
            assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
        else:
            torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("bits", [4, 5, 6, 7])
@pytest.mark.parametrize("selected", [(0, 1, 63, 64, 65, 127, 129, 130), (), range(131)])
def test_mixed_ple_compact_indices(read_rows, bits, selected):
    tensors = _mixed_data(131, bits, selected)
    _mixed(read_rows, 131, bits, tensors, range(131), exact=True)


def test_mixed_ple_invalid_inputs(read_rows):
    tensors = _mixed_data(65, 5, (1, 64))
    data = _descriptor(*tensors)
    out = torch.empty(128)

    def run(kept=2, bits=5, index=64):
        return read_rows.mixed(65, kept, bits, data, index, out.data_ptr())

    assert run() == 0 and run(index=65) == 2
    assert run(kept=66) == run(bits=3) == run(bits=8) == 1
    assert read_rows.mixed(65, 2, 5, data, 0, None) == 1
    for item in data:
        item.size -= 1
        assert run() == 1
        item.size += 1
    mask = tensors[0]
    mask[8] = 2  # same population, but the last selected bit is padding
    assert run() == 1
    mask[8] = 0
    assert run() == 1
    mask[8] = 1
    for tensor in tensors[3:]:
        tensor.flatten()[-1] = torch.nan
        assert run() == 1
        tensor.flatten()[-1] = 0.0
    assert run() == 0


def test_bounds_and_bad_values(read_rows):
    words = torch.zeros(96, dtype=torch.uint8)
    scales = torch.ones(1, dtype=torch.float16)
    signs = torch.ones(128, dtype=torch.int8)
    book = torch.arange(64, dtype=torch.float32)
    data = _descriptor(words, scales, signs, book)
    bf, fp = torch.empty(128, dtype=torch.bfloat16), torch.empty(128)

    def run(bits=6, rows=1, start=0):
        return read_rows(rows, 128, bits, data, start, 1, bf.data_ptr(), fp.data_ptr())

    assert run() == 0 and run(start=1) == 2
    assert run(bits=7) == run(rows=2**63) == 1
    for item in data:
        item.size -= 1
        assert run() == 1
        item.size += 1
    signs[0] = 0
    assert run() == 1
    signs[0] = 1
    scales[0] = torch.inf
    assert run() == 1
    raw = torch.zeros(28, dtype=torch.uint8)
    data = _descriptor(raw, None, signs, None)
    raw[25] = 2  # nonzero padded fifth digit
    assert run(bits=1) == 1
    assert run(bits=1, start=1) == 2


@pytest.mark.parametrize("root", os.getenv("ROTQUANT_QWEN4_MODELS", "").split(os.pathsep))
def test_checkpoint_mapped_rows(read_rows, root):
    if not root:
        pytest.skip("Set ROTQUANT_QWEN4_MODELS to test local Qwen4 checkpoints")
    model = Path(root)
    # GGUF hybrids have no standalone RotQuant body archive.
    if not (model / "backbone.gguf").is_file():
        entries = json.loads((model / "body/manifest.json").read_bytes())["entries"]
        with safe_open(model / "body/body.safetensors", framework="pt", device="cpu") as handle:
            for name in (*body.VOCAB, "layers.0.linear_attn.in_proj_qkv.weight"):
                bits = entries[name]["bits"]
                tensors = [handle.get_tensor(name + key) for key in (".words", ".scales", ".signs")]
                book = handle.get_tensor(f"book_{bits}")
                n = len(tensors[0])
                for first in (0, n // 2, n - 2):
                    _body(read_rows, name, bits, *tensors, book, first, 2)
    meta = json.loads((model / "ngram/manifest.json").read_bytes())
    layout = meta["config"]["layout"]
    if layout.get("format") == "rotquant-qwen4-trellis-v1":
        n, bits = layout["rows_per_part"], layout["state_bits"]
        assert bits in (8, 10, 12) and layout["row_bytes"] == 17
        for i in (0, 64, 127):
            part = meta["parts"][i]
            path = model / "ngram" / f"{i:03d}-{part['sha256']}.safetensors"
            with safe_open(path, framework="pt", device="cpu") as handle:
                keys = ("rows", "bias", "book")
                assert set(handle.keys()) == set(keys)
                values = [handle.get_tensor(key) for key in keys]
                assert [v.shape for v in values] == [(n, 17), (128,), (2 << bits,)]
                assert [v.dtype for v in values] == [torch.uint8, torch.float32, torch.float32]
                _trellis(read_rows, bits, *values, (n - 1, 0, n // 2))
        return
    if layout.get("format") == "rotquant-qwen4-dense-mixed-v1":
        n, bits = layout["rows_per_part"], layout["cold_bits"]
        assert 4 <= bits <= 7
        for i in (0, 64, 127):
            part = meta["parts"][i]
            kept = part["kept"]
            path = model / "ngram" / f"{i:03d}-{part['sha256']}.safetensors"
            with safe_open(path, framework="pt", device="cpu") as handle:
                keys = ("mask", "hot", "cold", "lut", "book", "scales", "bias")
                assert set(handle.keys()) == set(keys)
                values = [handle.get_tensor(key) for key in keys]
                assert [v.shape for v in values] == [
                    (((n + 63) // 64) * 8,),
                    (kept, 33),
                    (n - kept, bits * 2 + 1),
                    (1 << bits, 8),
                    (4,),
                    (256,),
                    (128,),
                ]
                assert [v.dtype for v in values] == [torch.uint8] * 3 + [torch.float32] * 4
                _mixed(read_rows, n, bits, values, (0, 63, 64, n // 2, n - 1))
        return
    if layout.get("format") == "rotquant-qwen4-dense17-v1":
        assert "bits" not in layout
        n = layout["rows_per_part"]
        stride = layout.get("row_bytes", 17)
        assert stride in (16, 17)
        for i in (0, 64, 127):
            digest = meta["parts"][i]["sha256"]
            path = model / "ngram" / f"{i:03d}-{digest}.safetensors"
            with safe_open(path, framework="pt", device="cpu") as handle:
                keys = ("rows", "lut", "scales", "bias")
                hot = None
                if "hot" in meta["parts"][i]:
                    count = meta["parts"][i]["hot"]
                    hot = handle.get_tensor("hot")
                    assert 0 < count <= n and hot.shape == (count, 76) and hot.dtype == torch.uint8
                assert set(handle.keys()) == set(keys) | ({"hot"} if hot is not None else set())
                values = [handle.get_tensor(key) for key in keys]
                assert [v.shape for v in values] == [(n, stride), (256, 8), (256,), (128,)]
                assert [v.dtype for v in values] == [torch.uint8] + [torch.float32] * 3
                _dense17(read_rows, *values, (0, n // 2, n - 1), hot=hot)
        return
    for bits in sorted(set(layout["bits"])):
        i = layout["bits"].index(bits)
        digest = meta["parts"][i]["sha256"]
        rows, signs = table._mapped(model / "ngram" / f"{i:03d}-{digest}.safetensors", bits)
        book = torch.tensor(meta["config"]["centroids"][str(bits)]) if bits > 1 else None
        for first in (0, len(rows) // 2, len(rows) - 2):
            _ngram(read_rows, bits, rows, signs, book, first, 2)
