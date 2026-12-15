"""Bit order, native parity and compression checks for 17-byte trellis rows."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts import qwen4_trellis as tr

_HAS_CXX = shutil.which("c++") is not None
_NATIVE = Path(__file__).resolve().parents[1] / "native"


def _golden(row, book, k):
    word = int.from_bytes(row[:16], "little")
    double = word | word << 128
    indices = []
    for i in range(128):
        start = (128 + i - k) % 128
        window = f"{(double >> start) & ((2 << k) - 1):0{k + 1}b}"
        indices.append(int(window[::-1], 2))
    return book[indices] * (np.float32(row[16]) * np.float32(0.0025))


@pytest.mark.parametrize("k", [4, 8, 10, 14])
def test_wraparound_uses_tail_as_most_significant_prefix(k):
    book = np.arange(2 << k, dtype=np.float32)
    bias = np.linspace(-0.1, 0.1, 128, dtype=np.float32)
    rows = np.random.default_rng(k).integers(0, 256, (5, 17), dtype=np.uint8)
    rows[0] = 0
    rows[1] = 255
    rows[2, :16] = 0
    rows[2, 15] = 128
    expected = np.stack([_golden(row, book, k) + bias for row in rows])
    np.testing.assert_array_equal(tr.decode(rows, bias, book), expected)


def test_book_repeats_seed_and_straddles_zero():
    book = tr.codebook(10)
    assert book.shape == (2048,) and book.dtype == np.float32
    np.testing.assert_array_equal(book[:1024], -book[1024:])
    assert (book[::2] * book[1::2] < 0).all()
    np.testing.assert_array_equal(book, tr.codebook(10, "cross", 891))
    assert not np.array_equal(book, tr.codebook(10, seed=892))


def test_rejects_malformed_data_before_invoking_kernel():
    book = tr.codebook()
    bias = np.zeros(128, np.float32)
    rows = np.zeros((2, 17), np.uint8)
    x = np.zeros((2, 128), np.float32)
    for bad_k in (False, 3, 15, 8.0):
        with pytest.raises(ValueError, match="state bits"):
            tr.codebook(bad_k)
    with pytest.raises(ValueError, match="cross"):
        tr.codebook(scheme="invalid")
    for threads in (True, -1, 0, 65, 1.0):
        with pytest.raises(ValueError, match="threads"):
            tr.encode(x, bias, book, threads=threads)
    for bad_book in (book[1:], book.astype(np.float64), book.reshape(-1, 1), book * np.inf):
        with pytest.raises(ValueError, match="book"):
            tr.decode(rows, bias, bad_book)
    with pytest.raises(ValueError, match="bias"):
        tr.decode(rows, bias[1:], book)
    for bad_rows in (rows[:, :-1], rows.astype(np.int8)):
        with pytest.raises(ValueError, match="rows"):
            tr.decode(bad_rows, bias, book)
    with pytest.raises(ValueError, match="rows"):
        tr.encode(x[:, :-1], bias, book)
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        tr.encode(x, bias, book, threads=1)
    assert tr.decode(tr.encode(x[:0], bias, book), bias, book).shape == (0, 128)


@pytest.fixture(scope="module")
def scalar(tmp_path_factory):
    """Force the portable encoder on NEON hosts and expose the serving decoder."""
    if not _HAS_CXX:
        pytest.skip("C++17 compiler required for native parity")
    tmp = tmp_path_factory.mktemp("trellis")
    src, path = tmp / "probe.cpp", tmp / "probe.so"
    src.write_text(
        """
        #undef __ARM_NEON
        #include "qwen4_trellis.cpp"
        #include "qwen4_trellis.h"
        extern "C" void decode(const std::uint8_t *r, const float *b, const float *book,
                               int k, float *out) {
            rq4_trellis_decode(r, b, book, k, out);
        }
        """
    )
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-pthread",
            "-I",
            str(_NATIVE),
            str(src),
            "-o",
            str(path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(path))
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.rq4_trellis_encode.argtypes = [p, p, i, i, i, p]
    lib.rq4_trellis_encode.restype = i
    lib.decode.argtypes = [p, p, p, i, p]
    lib.decode.restype = None
    return lib


@pytest.mark.parametrize("k", [4, 8, 10, 14])
def test_native_rows_match_portable_encoder_and_python_decoder(k, scalar):
    rng = np.random.default_rng(17)
    book = tr.codebook(k)
    bias = rng.normal(0, 0.02, size=128).astype("f")
    x = rng.normal(0, 0.25, size=(98, 128)).astype("f")[::2]
    x[0] = bias
    x[-1] *= 8
    x.flags.writeable = False
    rows = tr.encode(x, bias, book, threads=2)
    assert rows.shape == (49, 17) and rows.dtype == np.uint8
    assert rows[0, 16] == 0 and rows[-1, 16] == 255
    expected = np.empty_like(rows)
    y = x - bias
    assert not scalar.rq4_trellis_encode(
        y.ctypes.data, book.ctypes.data, len(y), k, 1, expected.ctypes.data
    )
    np.testing.assert_array_equal(rows, expected)
    actual = np.empty_like(x)
    for row, out in zip(rows, actual, strict=True):
        scalar.decode(row.ctypes.data, bias.ctypes.data, book.ctypes.data, k, out.ctypes.data)
    np.testing.assert_array_equal(actual, tr.decode(rows, bias, book))
    np.testing.assert_array_equal(actual[0], bias)


@pytest.mark.skipif(not _HAS_CXX, reason="C++17 compiler required for native encoding")
def test_k10_distortion_and_thread_independence():
    rng = np.random.default_rng(53)
    x = rng.normal(size=(256, 128)).astype("f") * 0.245
    bias = np.zeros(128, np.float32)
    book = tr.codebook(10)
    rows = tr.encode(x, bias, book, threads=2)
    np.testing.assert_array_equal(rows, tr.encode(x, bias, book, threads=1))
    recon = tr.decode(rows, bias, book)
    assert np.sum((x - recon) ** 2) / np.sum(x**2) < 0.29
