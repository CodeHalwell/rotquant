"""Bit-preserving BF16 blocks with DFloat11 exponent streams.

CPU implementation of the LeanModels/DFloat11 8-byte, 512-thread layout
(https://github.com/LeanModels/DFloat11/tree/4577338). The outer framing,
SHA-256 checks, literal fallback and CPU decoder are specific to RotQuant.
Inputs are little-endian BF16 words, never cast FP16 values. The inverse
returns the original bytes including NaN payloads, subnormals and signed zero.
"""

import ctypes
import hashlib
import heapq
import os
import struct
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

MAGIC = b"RQDF11\x01\0"
HEAD = struct.Struct("<8sIIB32s")
MAX_BYTES = 8 << 20
DIGEST = 32


@lru_cache(maxsize=1)
def _native():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "dfloat11.so"
        flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                *flags,
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(target),
            ],
            check=True,
        )
        library = ctypes.CDLL(str(target))
    p, n = ctypes.c_void_p, ctypes.c_size_t
    library.rq_df11_pack.argtypes = [p, n, p, p, p, n, p, p, p]
    library.rq_df11_unpack.argtypes = [p, n, p, n, p, p, p, p, n]
    for fn in (library.rq_df11_pack, library.rq_df11_unpack):
        fn.restype = ctypes.c_int
    return library


def _tree(frequencies):
    # The reference Huffman codec orders equal frequencies by the leftmost
    # leaf. EOF has a unit count and sorts before every real symbol.
    nodes = [(int(f), i, i) for i, f in enumerate(frequencies) if f]
    nodes.append((1, -1, -1))
    heapq.heapify(nodes)
    while len(nodes) > 1:
        a, b = heapq.heappop(nodes), heapq.heappop(nodes)
        heapq.heappush(nodes, (a[0] + b[0], a[1], (a[2], b[2])))
    lengths = np.zeros(257, dtype=np.uint8)
    values = np.zeros(257, dtype=np.uint32)

    def walk(node, depth, value):
        if isinstance(node, tuple):
            walk(node[0], depth + 1, 2 * value)
            walk(node[1], depth + 1, 2 * value + 1)
        else:
            if depth > 32:
                raise ValueError("Huffman depth exceeds the four-lookup decoder")
            lengths[node] = depth
            values[node] = value

    walk(nodes[0][2], 0, 0)
    return lengths, values


def _tables(lengths, values):
    # Codes sorted by their bits reproduce the left-to-right leaf traversal.
    codes = sorted(
        (format(int(values[i]), f"0{lengths[i]}b"), int(i)) for i in np.flatnonzero(lengths[:256])
    )
    prefixes = {"": 0}
    for code, _ in codes:
        for k in range(8, len(code), 8):
            prefixes.setdefault(code[:k], 0)
    prefixes = {p: i for i, p in enumerate(sorted(prefixes, key=len))}
    if len(prefixes) > 17:
        return None
    lut = np.zeros((len(prefixes) + 1, 256), np.uint8)
    # The reference fills unused EOF entries from the preceding LUT byte.
    current = 0
    for prefix, idx in prefixes.items():
        starts = {}
        for code, symbol in codes:
            if not code.startswith(prefix):
                continue
            suffix = code[len(prefix) :]
            leaf = symbol if len(suffix) <= 8 else 256 - prefixes[prefix + suffix[:8]]
            starts[int(suffix[:8].ljust(8, "0"), 2)] = leaf
        for byte in range(256):
            current = starts.get(byte, current)
            lut[idx, byte] = current
    lut[-1] = lengths[:256]
    return lut


def _addresses(*arrays):
    return [a.ctypes.data for a in arrays]


def _streams(words, freq):
    lengths, values = _tree(freq)
    lut = _tables(lengths, values)
    if lut is None:
        return None
    size = (int(freq @ lengths[:256]) + 7) // 8
    blocks = (size + 4095) // 4096
    other = np.empty(len(words), np.uint8)
    codes = np.empty(size, np.uint8)
    gaps = np.zeros(320 * blocks, np.uint8)
    positions = np.zeros(blocks + 1, np.uint32)
    err = _native().rq_df11_pack(
        words.ctypes.data,
        len(words),
        *_addresses(lengths, values, codes),
        size,
        *_addresses(other, gaps, positions),
    )
    if err:
        raise ValueError(f"Invalid BF16 encoding ({err})")
    return lut, codes, other, positions, gaps


def pack(raw: bytes) -> bytes:
    """Encode one nonempty, even-length BF16 span of at most MAX_BYTES bytes."""
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES or len(raw) % 2:
        raise ValueError("Expected little-endian BF16 bytes within the block limit")
    if sys.byteorder != "little":
        raise RuntimeError("DFloat11 requires a little-endian host")
    words = np.frombuffer(raw, "<u2")
    freq = np.bincount((words >> 7) & 255, minlength=256)
    size = tables = 0
    payload = raw
    # 240–255 are table links, including 255 used for NaN and Inf exponents.
    if len(raw) > 1024 and not freq[240:].any():
        streams = _streams(words, freq)
        if streams and sum(a.nbytes for a in streams) < len(raw):
            size = len(streams[1])
            tables = len(streams[0]) - 1
            payload = b"".join(a.tobytes() for a in streams)
    body = HEAD.pack(MAGIC, len(words), size, tables, hashlib.sha256(raw).digest()) + payload
    return body + hashlib.sha256(body).digest()


def unpack(frame: bytes) -> bytes:
    """Verify compressed and uncompressed hashes and every lane boundary."""
    if (
        type(frame) is not bytes
        or not HEAD.size + DIGEST < len(frame) <= HEAD.size + DIGEST + MAX_BYTES
        or sys.byteorder != "little"
    ):
        raise ValueError("Invalid DFloat11 frame")
    magic, n, size, tables, digest = HEAD.unpack_from(frame)
    view = memoryview(frame)
    if (
        magic != MAGIC
        or not 0 < n <= MAX_BYTES // 2
        or tables > 17
        or hashlib.sha256(view[:-DIGEST]).digest() != frame[-DIGEST:]
    ):
        raise ValueError("Invalid DFloat11 header or digest")
    data = view[HEAD.size : -DIGEST]
    if not tables:
        if size or len(data) != 2 * n:
            raise ValueError("Invalid literal block")
        raw = bytes(data)
    else:
        blocks = (size + 4095) // 4096
        required = (tables + 1) * 256 + size + n + 4 * (blocks + 1) + 320 * blocks
        if not 0 < size < n or len(data) != required or required >= 2 * n:
            raise ValueError("Inconsistent DFloat11 stream lengths")
        start = 0

        def take(count, dtype=np.uint8):
            nonlocal start
            part = np.frombuffer(data, dtype, count=count, offset=start)
            start += part.nbytes
            return part

        lut = take((tables + 1) * 256)
        codes, other = take(size), take(n)
        positions = take(blocks + 1, "<u4").copy()
        gaps = take(320 * blocks)
        out = np.empty(n, "<u2")
        err = _native().rq_df11_unpack(
            lut.ctypes.data,
            tables,
            codes.ctypes.data,
            size,
            *_addresses(other, gaps, positions, out),
            n,
        )
        if err:
            raise ValueError(f"Invalid DFloat11 stream ({err})")
        raw = out.tobytes()
    if hashlib.sha256(raw).digest() != digest:
        raise ValueError("BF16 reconstruction digest mismatch")
    return raw
