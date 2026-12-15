"""Circular binary trellis encoder and reference decoder for Qwen4 PLE rows.

Each row consists of 128 little-endian bits plus an eight-bit least-squares
scale. The book and the 128-element bias are shared across rows in a shard.
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


def codebook(k=8, scheme="cross", seed=891):
    """Return a float32 vector indexed by k previous bits and the current bit."""
    if type(k) is not int or not 4 <= k <= 14:
        raise ValueError("Expected 4 to 14 state bits")
    if scheme != "cross":
        raise ValueError("Expected the cross trellis")
    z = np.random.default_rng(seed).normal(size=1 << k)
    # Incoming labels are opposite, outgoing labels straddle zero.
    z[1::2] = -np.sign(z[::2]) * np.abs(z[1::2])
    return np.concatenate((z, -z)).astype(np.float32)


@lru_cache(maxsize=1)
def _kernel():
    src = Path(__file__).resolve().parents[1] / "native" / "qwen4_trellis.cpp"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trellis.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-pthread",
                "-fPIC",
                "-shared",
                str(src),
                "-o",
                str(path),
            ],
            check=True,
        )
        solve = ctypes.CDLL(str(path)).rq4_trellis_encode
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    solve.argtypes = [ptr, ptr, integer, integer, integer, ptr]
    solve.restype = integer
    return solve


def _validate(bias, book):
    if bias.dtype != np.float32 or bias.shape != (128,) or not np.isfinite(bias).all():
        raise ValueError("Expected finite float32[128] bias")
    if book.dtype != np.float32 or book.ndim != 1 or not np.isfinite(book).all():
        raise ValueError("Expected finite float32 codebook")
    k = len(book).bit_length() - 2
    if not 4 <= k <= 14 or len(book) != 2 << k:
        raise ValueError("Expected power-of-two book with 32 to 32768 entries")
    return k


def encode(x, bias, book, *, threads=4):
    """Encode a float32 [N,128] matrix of uncentered IQ4 rows to uint8 [N,17]."""
    k = _validate(bias, book)
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 128 or len(x) > 1_000_000_000:
        raise ValueError("Expected float32 [N,128] rows")
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Expected 1 to 64 threads")
    y = np.ascontiguousarray(x - bias)
    if not np.isfinite(y).all():
        raise ValueError("Non-finite centered rows")
    book = np.ascontiguousarray(book)
    packed = np.empty((len(y), 17), dtype=np.uint8)
    if len(y):
        status = _kernel()(
            y.ctypes.data, book.ctypes.data, len(y), k, min(threads, len(y)), packed.ctypes.data
        )
        if status:
            raise RuntimeError(f"Trellis encoder failed ({status})")
    return packed


def decode(rows, bias, book):
    """Decode circular windows in bounded batches, with separate FP32 multiply and add."""
    k = _validate(bias, book)
    if rows.dtype != np.uint8 or rows.ndim != 2 or rows.shape[1] != 17:
        raise ValueError("Expected uint8 [N,17] rows")
    out = np.empty((len(rows), 128), dtype=np.float32)
    for start in range(0, len(rows), 16384):
        sl = slice(start, start + 16384)
        bits = np.unpackbits(rows[sl, :16], axis=1, bitorder="little")
        indices = np.zeros(bits.shape, dtype=np.uint16)
        for j in range(k, -1, -1):
            indices *= 2
            indices += np.roll(bits, j, axis=1)
        scale = rows[sl, 16, None].astype(np.float32) * np.float32(0.0025)
        out[sl] = book[indices] * scale + bias
    return out
