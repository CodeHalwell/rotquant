"""Header-only split-expert conformance against independently unpacked symbols."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_BRIDGE = r"""
#include "qwen4_experts.h"
extern "C" int run(const unsigned char *packed, int size, const signed char *signs,
                   const float *book, int levels, int bits, int rows, int width,
                   const float *x, float *rotated, float *out, int start, int end, int repeats) {
    try {
        rq4::Projection p{packed, signs, book, bits, rows, width};
        rq4::validate(p, size, width, levels);
        rq4::rotate(x, signs, rotated, width);
        if (!repeats) rq4::matvec(p, x, out, start, end);
        for (int i = 0; i < repeats; ++i)
            rq4::project(p, rotated, out, start, end);
        return 0;
    } catch (const std::invalid_argument &) { return 1; }
}
"""
_ROOT = Path(__file__).resolve().parents[1]
_COST = (0, 28, 34, 50, 66)


def _compile(folder, scalar):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler or sys.platform == "win32":
        pytest.skip("Requires a Unix C++17 compiler")
    lib = folder / ("scalar.so" if scalar else "fast.so")
    flags = ["-DRQ4_EXPERT_SCALAR"] if scalar else []
    if not scalar and platform.machine() == "x86_64":
        flags.append("-march=native")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            *flags,
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            "-fPIC",
            "-I",
            str(_ROOT / "native"),
            "-x",
            "c++",
            "-",
            "-o",
            str(lib),
        ],
        check=True,
        text=True,
        input=_BRIDGE,
    )
    call = ctypes.CDLL(str(lib)).run
    p, n = ctypes.c_void_p, ctypes.c_int
    call.argtypes = [p, n, p, p, n, n, n, n, p, p, p, n, n, n]
    call.restype = n
    return call


@pytest.fixture(scope="module", params=[True, False], ids=["portable", "native"])
def kernel(request, tmp_path_factory):
    return _compile(tmp_path_factory.mktemp("experts"), request.param)


def _invoke(kernel, arrays, bits, rows, first, last, repeats=1):
    packed, signs, book, x = arrays
    rotated = np.empty_like(x)
    out = np.full(rows, -987.25, dtype=np.float32)
    status = kernel(
        packed.ctypes.data,
        packed.nbytes,
        signs.ctypes.data,
        book.ctypes.data,
        len(book),
        bits,
        rows,
        len(x),
        x.ctypes.data,
        rotated.ctypes.data,
        out.ctypes.data,
        first,
        last,
        repeats,
    )
    return status, rotated, out


def _oracle(arrays, bits, rows):
    packed, signs, book, x = arrays
    groups = len(x) // 128
    v = (x * signs).reshape(-1, 128)
    for j in range(7):
        view = v.reshape(-1, 2, 1 << j)
        a, b = view[:, 0].copy(), view[:, 1].copy()
        view[:, 0], view[:, 1] = a + b, a - b
    v *= np.float32(1 / np.sqrt(128))
    offset = rows * groups * 2
    scales = packed[:offset].view("<f2").reshape(rows, groups, 1).astype(np.float32)
    raw = packed[offset:].reshape(rows, groups, -1)
    if bits == 1:
        digits = raw[..., None] // np.array([1, 3, 9, 27, 81]) % 3
        codes = digits.reshape(rows, groups, 130)[..., :128]
    else:
        digits = np.unpackbits(raw, axis=-1, bitorder="little")
        codes = digits.reshape(rows, groups, 128, bits) @ (1 << np.arange(bits))
    restored = (book[codes] * scales).reshape(rows, -1, 32)
    # Mirror warp-lane accumulation with one rounding per multiply-add.
    lanes = np.zeros((rows, 32), dtype=np.float32)
    for j, block in enumerate(v.reshape(-1, 32)):
        lanes = (lanes + block.astype(np.float64) * restored[:, j]).astype(np.float32)
    while lanes.shape[1] > 1:
        l, r = np.split(lanes, 2, axis=1)
        lanes = l + r
    return v.flatten(), lanes[:, 0]


def _sample(bits, rows, width):
    rng = np.random.default_rng(777 + bits)
    groups = width // 128 * rows
    levels = 3 if bits == 1 else 2**bits
    signs = rng.choice([-1, 1], size=width).astype(np.int8)
    book = np.linspace(-1.52, 1.72, levels, dtype=np.float32)
    scales = rng.uniform(0.01, 0.17, size=groups).astype("<f2")
    scales[:2] = [2**-24, 0]
    codes = rng.integers(levels, size=(groups, 128), dtype=np.uint8)
    if bits == 1:
        encoded = np.pad(codes, ((0, 0), (0, 2))).reshape(groups, 26, 5)
        data = encoded @ np.array([1, 3, 9, 27, 81], dtype=np.uint8)
    else:
        digits = (codes[..., None] >> np.arange(bits)) & 1
        data = np.packbits(digits, bitorder="little")
    # Offset by one to expose accidental aligned word reads.
    blob = b"!" + scales.tobytes() + data.tobytes()
    packed = np.frombuffer(blob, np.uint8, offset=1)
    return packed, signs, book, rng.normal(size=width).astype(np.float32)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [512, 2048])
def test_split_projections_and_row_bounds(kernel, bits, width):
    rows = 7
    arrays = _sample(bits, rows, width)
    expected_v, expected = _oracle(arrays, bits, rows)
    for start, stop, repeats in ((0, rows, 0), (1, 5, 1), (6, 6, 1)):
        status, v, out = _invoke(kernel, arrays, bits, rows, start, stop, repeats)
        assert status == 0
        np.testing.assert_array_equal(v, expected_v)
        assert (out[:start] == -987.25).all() and (out[stop:] == -987.25).all()
        np.testing.assert_allclose(out[start:stop], expected[start:stop], atol=4e-6, rtol=4e-6)


def test_malformed_views_and_ranges_fail_before_output(kernel):
    packed, signs, book, x = _sample(3, 2, 512)
    for p, s, b, start, end in [
        (packed[:-1], signs, book, 0, 2),
        (packed, signs * 0, book, 0, 2),
        (packed, signs, book[:-1], 0, 2),
        (packed, signs, book[::-1].copy(), 0, 2),
        (packed, signs, book, -1, 1),
        (packed, signs, book, 0, 3),
        (packed, signs, book, 2, 1),
    ]:
        status, _, out = _invoke(kernel, (p, s, b, x), 3, 2, start, end)
        assert status == 1 and (out == -987.25).all()


def _real(path):
    """Read one whole projection per available precision, never an entire model."""
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        base = 8 + size

        def get(name, dtype, offset=0, count=None):
            meta = header[name]
            assert meta["dtype"] == dtype
            first, last = meta["data_offsets"]
            length = last - first - offset if count is None else count
            assert 0 <= offset < last - first and offset + length <= last - first
            f.seek(base + first + offset)
            return np.frombuffer(
                f.read(length), {"I64": "<i8", "F32": "<f4", "I8": "i1", "U8": "u1"}[dtype]
            )

        offset, seen = 0, set()
        for index, value in enumerate(get("bits", "I64")):
            b = int(value)
            length = _COST[b] * 8192
            if b not in seen:
                down = index % 3 == 2
                width = 512 if down else 2048
                packed = get("codes", "U8", offset, length)
                name = "down_signs" if down else "signs"
                signs = get(name, "I8", (index // 3) * width, width)
                book = get(f"book{b}", "F32")
                x = np.random.default_rng(index).normal(size=width).astype(np.float32)
                yield b, 1048576 // width, (packed, signs, book, x)
                seen.add(b)
            offset += length


def test_local_split_checkpoint_if_supplied(kernel):
    path = os.getenv("RQ4_EXPERT_SAMPLE")
    if not path:
        pytest.skip("Set RQ4_EXPERT_SAMPLE to a layerNN.safetensors file")
    seen = set()
    for bits, rows, arrays in _real(Path(path)):
        expected_v, expected = _oracle(arrays, bits, rows)
        status, v, out = _invoke(kernel, arrays, bits, rows, 0, rows)
        assert status == 0
        np.testing.assert_array_equal(v, expected_v)
        np.testing.assert_allclose(out, expected, atol=2e-6, rtol=2e-5)
        seen.add(bits)
    assert seen
