"""Optional lossless rANS blocks for the direct Qwen4 transport archive.

The caller owns the lifetime of the existing entropy._compiled() library.
Each frame holds the original byte count, kind and CRC32 of *all* original
bytes, then an rANS stream and the unchanged lanes and incomplete group.
The outer archive supplies the cryptographic file and package identities.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

from . import entropy

MAX_BYTES = entropy._CHUNK
_HEADER = struct.Struct("<IBI")
# (symbol width, stride). For interleaved data only the final byte is coded.
_LAYOUT = {2: (8, 1), 3: (5, 1), 4: (8, 2), 5: (8, 17)}


def _layout(size, kind):
    if type(kind) is not int or kind not in _LAYOUT:
        raise ValueError("Unknown Qwen4 rANS kind")
    bits, stride = _LAYOUT[kind]
    if size > MAX_BYTES or size % stride:
        raise ValueError("Invalid Qwen4 rANS block size or stride")
    # Eight LSB-first symbols occupy exactly 'bits' bytes. The native codec
    # requires complete groups even when the alphabet is byte-sized.
    coded = size // stride // bits * bits
    return bits, stride, coded


def encode(data: bytes, kind: int, lib) -> bytes | None:
    """Encode a block when the entire frame is smaller than the literal bytes."""
    if type(data) is not bytes:
        raise ValueError("Expected a bytes block")
    bits, stride, coded = _layout(len(data), kind)
    if coded <= _HEADER.size:
        return None
    end = coded * stride
    tag, stream = entropy._encode(data[stride - 1 : end : stride], bits, lib)
    if tag != entropy._ANS + bits or len(stream) + _HEADER.size >= coded:
        return None
    plain = b""
    if stride != 1:
        lanes = np.frombuffer(data, dtype=np.uint8, count=end).reshape(coded, stride)
        plain = lanes[:, :-1].tobytes()
    return b"".join((_HEADER.pack(len(data), kind, zlib.crc32(data)), stream, plain, data[end:]))


def decode(payload: bytes, kind: int, lib) -> bytes:
    """Bound all sizes before native decoding and check the restored literal lanes too."""
    if type(payload) is not bytes or not _HEADER.size < len(payload) < MAX_BYTES:
        raise ValueError("Invalid Qwen4 rANS frame length")
    size, stored_kind, crc = _HEADER.unpack_from(payload)
    bits, stride, coded = _layout(size, kind)
    stop = len(payload) - (size - coded)
    if stored_kind != kind or size <= len(payload) or stop <= _HEADER.size:
        raise ValueError("Invalid Qwen4 rANS frame layout")
    block = entropy._decode(entropy._ANS + bits, payload[_HEADER.size : stop], coded, lib)
    if stride == 1:
        data = block + payload[stop:]
    else:
        end = coded * stride
        lanes = np.empty((coded, stride), dtype=np.uint8)
        lanes[:, -1] = np.frombuffer(block, dtype=np.uint8)
        other = np.frombuffer(payload, dtype=np.uint8, offset=stop, count=end - coded)
        lanes[:, :-1] = other.reshape(coded, stride - 1)
        data = lanes.tobytes() + payload[stop + end - coded :]
    if len(data) != size or zlib.crc32(data) != crc:
        raise ValueError("Qwen4 rANS reconstruction checksum mismatch")
    return data
