"""Byte-addressable canonical Huffman pages for rotated 128-weight groups.

Each row is split into independent pages. Trit bytes, tails and FP16 scale
high bytes use separate alphabets as in the PTQ1_0 probe. Interleaving their
codes in group order gives one page offset for all three. A scalar page has
one alphabet. Both CPU and CUDA read the same two-level lookup tables.
"""

from __future__ import annotations

import ctypes
import heapq
import os
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
import torch

# Each first-level lookup consumes up to eight bits. A branch (bit 15 set)
# points at a 16-entry secondary table, so no code exceeds twelve bits.
_BRANCH = 1 << 15
_STRIPE = 8192
_SUPER = 64


@cache
def _compile_host():
    """Use a process-private C++17 library where available. NumPy remains portable."""
    if os.name != "posix":
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="rotquant-pages-") as tmp:
            path = Path(tmp, "pages.so")
            flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    *flags,
                    str(Path(__file__).with_suffix(".cpp")),
                    "-o",
                    str(path),
                ],
                cwd=tmp,
                check=True,
                capture_output=True,
                timeout=45,
            )
            lib = ctypes.CDLL(str(path))
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        common = [ptr, size, ctypes.c_uint, ptr, size, size]
        lib.rq_page_convert.argtypes = [ptr, ptr, size, size, ctypes.c_uint, ctypes.c_uint]
        lib.rq_page_convert.restype = ctypes.c_int
        lib.rq_page_hist.argtypes = [ptr, size, ctypes.c_uint, ptr]
        lib.rq_page_hist.restype = ctypes.c_int
        lib.rq_page_encode.argtypes = common + [ptr, ptr, ptr, ptr, size]
        lib.rq_page_encode.restype = size
        lib.rq_page_decode.argtypes = common + [ptr, ptr, ptr, size]
        lib.rq_page_decode.restype = ctypes.c_int
        return lib
    except (OSError, subprocess.SubprocessError, AttributeError):
        return None


def _host():
    if os.environ.get("ROTQUANT_DISABLE_HUFFMAN_CPP") == "1":
        return None
    return _compile_host()


def convert_scalar(src, dst, bits, *, pack):
    """Convert a checked little-endian scalar stream if the host codec is available."""
    lib = _host()
    if lib is None:
        return False
    if (
        type(pack) is not bool
        or type(bits) is not int
        or not 1 <= bits <= 8
        or src.dtype != np.uint8
        or dst.dtype != np.uint8
        or not src.flags.c_contiguous
        or not dst.flags.c_contiguous
        or not dst.flags.writeable
        or np.shares_memory(src, dst)
    ):
        raise ValueError("invalid scalar conversion layout")
    count, size = (src.size, dst.size) if pack else (dst.size, src.size)
    if not lib.rq_page_convert(src.ctypes.data, dst.ctypes.data, count, size, bits, pack):
        raise ValueError("invalid scalar conversion size")
    return True


def geometry(rows, groups, trits):
    per_page = 8 if trits else 4
    per_row = (groups + per_page - 1) // per_page
    return per_page, per_row, per_row * rows


def offset_words(pages):
    """Count 16-bit words, including the final end-of-payload sentinel."""
    return pages + 1 + 2 * (pages // _SUPER + 1)


def _pack_offsets(offsets):
    """Store one 32-bit base followed by up to 64 unsigned byte deltas.

    Even the largest scalar page holds at most 512 × 12 bits, so the
    largest within-block delta is bounded by 63 × 768 = 48,384 bytes.
    Use signed int16 containers for portable Torch and safetensors support.
    """
    if offsets[0] != 0 or offsets[-1] > 2**31 - 1 or np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("invalid Huffman page offsets")
    base = offsets[::_SUPER]
    indices = np.arange(len(offsets))
    blocks = indices // _SUPER
    deltas = offsets - base[blocks]
    if np.any(deltas > 65535):
        raise ValueError("Huffman page offset delta overflow")
    words = np.empty(offset_words(len(offsets) - 1), dtype=np.uint16)
    words[:: (_SUPER + 2)] = base & 65535
    words[1 :: (_SUPER + 2)] = base >> 16
    words[indices + 2 * (blocks + 1)] = deltas
    return words.view(np.int16)


def _unpack_offsets(stored, pages):
    if stored.dtype != np.int16 or stored.shape != (offset_words(pages),):
        raise ValueError("invalid Huffman superblock layout")
    words = stored.view(np.uint16)
    base = words[:: (_SUPER + 2)].astype(np.int64) | (
        words[1 :: (_SUPER + 2)].astype(np.int64) << 16
    )
    indices = np.arange(pages + 1)
    blocks = indices // _SUPER
    deltas = words[indices + 2 * (blocks + 1)]
    if np.any(deltas[::_SUPER]) or np.any(base > 2**31 - 1):
        raise ValueError("noncanonical Huffman superblock")
    return base[blocks] + deltas


def _lengths(hist):
    # Raise a small floor on active counts only when an unconstrained tree
    # would need a third lookup. No new symbols are introduced.
    active = np.flatnonzero(hist)
    if len(active) == 1:
        # Reserve the sibling as well, giving a complete two-leaf tree.
        active = [int(active[0]), int(active[0]) ^ 1]
    floor = 1
    while True:
        lengths = np.zeros(256, dtype=np.uint8)
        heap = [(max(int(hist[i]), floor), [int(i)]) for i in active]
        heapq.heapify(heap)
        while len(heap) > 1:
            a, left = heapq.heappop(heap)
            b, right = heapq.heappop(heap)
            lengths[left + right] += 1
            heapq.heappush(heap, (a + b, left + right))
        if lengths.max() <= 12:
            return lengths
        floor *= 2


def _canonical(lengths):
    tables = np.zeros((len(lengths), 4096), dtype=np.uint16)
    codes = np.zeros(lengths.shape, dtype=np.uint32)
    for j, row in enumerate(lengths):
        cursor = 0
        for size, symbol in sorted((int(n), i) for i, n in enumerate(row) if n):
            if size > 12:
                raise ValueError("invalid Huffman code length")
            span = 1 << (12 - size)
            if cursor % span or cursor + span > 4096:
                raise ValueError("oversubscribed Huffman tree")
            codes[j, symbol] = cursor << 12
            tables[j, cursor : cursor + span] = (size << 8) | symbol
            cursor += span
        if cursor != 4096:
            raise ValueError("incomplete Huffman tree")
    # Compact a full 12-bit lookup into primary entries and secondary slabs.
    prefix = tables.reshape(-1, 16)
    first = prefix[:, 0].copy()
    branches = (first >> 8) > 8
    second = prefix[branches].ravel()
    first[branches] = _BRANCH + first.size + np.arange(0, second.size, 16)
    return codes, np.concatenate([first, second]).view(np.int16)


def _expand(table, books):
    # Validate branch extents and leaf lengths before dereferencing persisted data.
    lut = table.view(np.uint16)
    roots = lut[: books * 256]
    branches = roots >= _BRANCH
    expected = roots.size + np.arange(0, int(branches.sum()) * 16, 16)
    if (
        roots.size != books * 256
        or lut.size != roots.size + expected.size * 16
        or not np.array_equal(roots[branches] - _BRANCH, expected)
    ):
        raise ValueError("invalid Huffman table offsets")
    full = np.repeat(roots[:, None], 16, axis=1)
    full[branches] = lut[roots.size :].reshape(-1, 16)
    full = full.reshape(books, 4096)
    lengths = np.zeros((books, 256), dtype=np.uint8)
    lengths[np.arange(books)[:, None], full & 255] = full >> 8
    if not np.array_equal(_canonical(lengths)[1], table):
        raise ValueError("noncanonical Huffman table")
    return full


def _alphabet(trits):
    if trits:
        return np.repeat(np.arange(3, dtype=np.uint8), [24, 2, 1])
    return np.zeros(128, dtype=np.uint8)


def _counts(groups, per_page, per_row, width):
    return np.minimum(per_page, groups - np.arange(per_row, dtype=np.int64) * per_page) * width


def encode(symbols, trits):
    """Encode uint8 [row, group, symbol]. Return three persistent CPU tensors."""
    rows, groups, width = symbols.shape
    alphabet = _alphabet(trits)
    if width != alphabet.size or symbols.dtype != np.uint8 or min(rows, groups) <= 0:
        raise ValueError("invalid symbol dimensions")
    per_page, per_row, pages = geometry(rows, groups, trits)
    data = symbols.reshape(-1, width)
    lib = _host()
    if lib is not None:
        data = np.ascontiguousarray(data)
        hist = np.zeros((3 if trits else 1, 256), dtype=np.int64)
        if not lib.rq_page_hist(data.ctypes.data, data.size, width, hist.ctypes.data):
            raise ValueError("invalid Huffman histogram dimensions")
        lengths = np.stack([_lengths(row) for row in hist])
        codes, table = _canonical(lengths)
        counts = _counts(groups, per_page, per_row, width)
        capacity = (int((hist * lengths).sum()) + 7 * pages) // 8
        if capacity > 2**31 - 1:
            raise ValueError("split the projection into smaller Huffman tiles")
        offsets = np.empty(pages + 1, dtype=np.int64)
        payload = np.empty(capacity, dtype=np.uint8)
        written = lib.rq_page_encode(
            data.ctypes.data,
            data.size,
            width,
            counts.ctypes.data,
            per_row,
            pages,
            lengths.ctypes.data,
            codes.ctypes.data,
            offsets.ctypes.data,
            payload.ctypes.data,
            capacity,
        )
        if not written:
            raise ValueError("invalid Huffman encoding")
        return {
            "payload": torch.from_numpy(payload[:written].copy()),
            "offsets": torch.from_numpy(_pack_offsets(offsets)),
            "table": torch.from_numpy(table),
        }
    lengths = np.stack(
        [
            _lengths(np.bincount(data[:, alphabet == i].ravel(), minlength=256))
            for i in range(3 if trits else 1)
        ]
    )
    codes, table = _canonical(lengths)
    group_bits = np.empty(data.shape[0], dtype=np.int32)
    for i in range(0, len(data), _STRIPE):
        group_bits[i : i + _STRIPE] = lengths[alphabet, data[i : i + _STRIPE]].sum(1)
    row_bits = group_bits.reshape(rows, groups)
    page_bits = np.add.reduceat(row_bits, np.arange(0, groups, per_page), axis=1)
    offsets = np.zeros(pages + 1, dtype=np.int64)
    offsets[1:] = ((page_bits.ravel() + 7) // 8).cumsum()
    if offsets[-1] > 2**31 - 1:
        raise ValueError("split the projection into smaller Huffman tiles")
    # Sum lengths inside a row, resetting the bit position at every page.
    starts = row_bits.cumsum(1) - row_bits
    base = offsets[:-1].reshape(rows, per_row) * 8 - starts[:, ::per_page]
    starts += base.repeat(per_page, axis=1)[:, :groups]
    starts = starts.ravel()
    payload = np.zeros(int(offsets[-1]) + 2, dtype=np.uint8)
    for i in range(0, len(data), _STRIPE):
        chunk = data[i : i + _STRIPE]
        sizes = lengths[alphabet, chunk]
        pos = starts[i : i + _STRIPE, None] + sizes.cumsum(1, dtype=np.int32) - sizes
        shifted = codes[alphabet, chunk] >> (pos & 7).astype(np.uint32)
        for k in range(3):
            np.bitwise_or.at(payload, (pos >> 3) + k, (shifted >> (16 - 8 * k)).astype(np.uint8))
    return {
        "payload": torch.from_numpy(payload[:-2].copy()),
        "offsets": torch.from_numpy(_pack_offsets(offsets)),
        "table": torch.from_numpy(table),
    }


def decode(payload, offsets, table, rows, groups, trits):
    """Decode bounded batches, checking page lengths and the final padding bits."""
    if (
        payload.ndim != 1
        or payload.dtype != np.uint8
        or table.ndim != 1
        or table.dtype != np.int16
        or type(rows) is not int
        or type(groups) is not int
        or min(rows, groups) <= 0
    ):
        raise ValueError("invalid Huffman stream layout")
    per_page, per_row, pages = geometry(rows, groups, trits)
    alphabet = _alphabet(trits)
    lut = _expand(table, 3 if trits else 1)
    offsets = _unpack_offsets(offsets, pages)
    if (
        offsets.shape != (pages + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(payload)
        or np.any(offsets[:-1] >= offsets[1:])
    ):
        raise ValueError("invalid Huffman page offsets")
    lengths = np.diff(offsets).reshape(rows, per_row)
    counts = _counts(groups, per_page, per_row, len(alphabet))
    if np.any(lengths < (counts + 7) // 8) or np.any(lengths > (counts * 12 + 7) // 8):
        raise ValueError("invalid Huffman page size")
    output = np.empty((rows * groups, len(alphabet)), dtype=np.uint8)
    lib = _host()
    if lib is not None:
        payload = np.ascontiguousarray(payload)
        status = lib.rq_page_decode(
            payload.ctypes.data,
            payload.size,
            len(alphabet),
            counts.ctypes.data,
            per_row,
            pages,
            lut.ctypes.data,
            offsets.ctypes.data,
            output.ctypes.data,
            output.size,
        )
        if status < 0:
            raise ValueError("noncanonical Huffman page padding")
        if not status:
            raise ValueError("truncated Huffman page")
        return output.reshape(rows, groups, -1)
    # A truncated stream can end exactly between two symbols. Keep the
    # three-byte lookahead bounded even when idx equals len(payload), then
    # reject the symbol when its consumed length crosses the page end.
    data = np.pad(payload, (0, 3))
    for start in range(0, pages, _STRIPE):
        ids = np.arange(start, min(start + _STRIPE, pages))
        local = ids % per_row * per_page
        flat = ids // per_row * groups + local
        pos = offsets[ids].astype(np.int64) * 8
        ends = offsets[ids + 1].astype(np.int64) * 8
        for group in range(min(groups, per_page)):
            active = local + group < groups
            dst = flat[active] + group
            at = pos[active]
            stop = ends[active]
            for n, book in enumerate(alphabet):
                idx = at >> 3
                window = (
                    (data[idx].astype(np.uint32) << 16)
                    | (data[idx + 1].astype(np.uint32) << 8)
                    | data[idx + 2]
                )
                entry = lut[book, (window >> (12 - (at & 7))) & 4095]
                output[dst, n] = entry & 255
                at += entry >> 8
                if (at > stop).any():
                    raise ValueError("truncated Huffman page")
            pos[active] = at
        padding = ends - pos
        if (padding >= 8).any() or (data[(ends >> 3) - 1] & ((1 << padding) - 1)).any():
            raise ValueError("noncanonical Huffman page padding")
    return output.reshape(rows, groups, -1)
