"""Losslessly package a native export's auxiliary.safetensors for transfer.

RQAUX v1 treats the entire file as little-endian words, including the header.
Each 4 MiB block stores the middle byte verbatim and compresses the high five
and low three bits separately. FP16 weights converted from BF16 often have
zero low bits. No floating-point conversion is performed. A final odd byte
is stored verbatim, followed by the SHA-256 of the complete original file.
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import struct
import tempfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import numpy as np

_MAGIC = b"RQAUX\x01\r\n"
_HEADER = struct.Struct("<8sQ")  # Magic with version, original file length.
_BLOCK = struct.Struct("<III")  # High and low stream lengths, CRC of compressed streams.
_BLOCK_BYTES = 4 << 20


@contextmanager
def _new_file(destination: Path) -> Iterator[BinaryIO]:
    """Publish only a finished file, without replacing a concurrent writer."""
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory) / "payload"
        with staging.open("xb") as stream:
            yield stream
        publish_payload(staging, destination)


def publish_payload(staging: Path, destination: Path):
    """Publish an existing payload without clobbering files, including on FUSE."""
    try:
        os.link(staging, destination)
    except OSError as error:
        # Some mounted filesystems do not implement hard links. Copy
        # only after validation and still insist on exclusive creation.
        if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.ENOSYS, errno.EXDEV):
            raise
        with staging.open("rb") as verified:
            target = destination.open("xb")
            try:
                with target:
                    shutil.copyfileobj(verified, target, length=_BLOCK_BYTES)
            except BaseException:
                destination.unlink(missing_ok=True)
                raise


def _read(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated auxiliary payload")
    return data


def _block_sizes(size: int) -> Iterator[int]:
    even = size - size % 2
    for offset in range(0, even, _BLOCK_BYTES):
        yield min(_BLOCK_BYTES, even - offset)


def _encode(stream: BinaryIO, raw: bytes) -> None:
    words = np.frombuffer(raw, dtype="<u2")
    coder = zlib.compressobj(strategy=zlib.Z_HUFFMAN_ONLY)
    high = coder.compress((words >> 11).astype(np.uint8)) + coder.flush()
    low = zlib.compress((words & 7).astype(np.uint8), level=1)
    # DEFLATE may ignore padding bits. Check compressed bytes as well as raw bytes.
    stream.write(_BLOCK.pack(len(high), len(low), zlib.crc32(low, zlib.crc32(high))))
    stream.write((words >> 3).astype(np.uint8))
    stream.write(high)
    stream.write(low)


def _inflate(data: bytes, count: int, maximum: int) -> np.ndarray:
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data, count + 1)
    except zlib.error as error:
        raise ValueError("invalid compressed auxiliary stream") from error
    if len(raw) != count or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("incorrect auxiliary stream length")
    plane = np.frombuffer(raw, dtype=np.uint8)
    if plane.max() > maximum:
        raise ValueError("invalid auxiliary bit plane")
    return plane


def _decode(stream: BinaryIO, size: int) -> bytes:
    count = size // 2
    high_size, low_size, crc = _BLOCK.unpack(_read(stream, _BLOCK.size))
    # Never allocate or decompress an unchecked length from the package.
    if not all(0 < length <= count * 2 + 64 for length in (high_size, low_size)):
        raise ValueError("invalid auxiliary block length")
    middle = _read(stream, count)
    high, low = _read(stream, high_size), _read(stream, low_size)
    if zlib.crc32(low, zlib.crc32(high)) != crc:
        raise ValueError("corrupt compressed auxiliary block")
    words = np.frombuffer(middle, dtype=np.uint8).astype("<u2")
    words <<= 3
    words |= _inflate(high, count, 31).astype(np.uint16) << 11
    words |= _inflate(low, count, 7)
    return words.tobytes()


def compress_auxiliary(source: Path, destination: Path) -> str:
    """Create a new lossless sidecar package and return the original SHA-256 hex digest."""
    digest = hashlib.sha256()
    with Path(source).open("rb") as src, _new_file(Path(destination)) as dst:
        size = os.fstat(src.fileno()).st_size
        dst.write(_HEADER.pack(_MAGIC, size))
        for length in _block_sizes(size):
            raw = _read(src, length)
            digest.update(raw)
            _encode(dst, raw)
        tail = _read(src, size % 2)
        if src.read(1):
            raise ValueError("auxiliary source grew during compression")
        digest.update(tail)
        dst.write(tail)
        dst.write(digest.digest())
    return digest.hexdigest()


def restore_auxiliary(source: Path, destination: Path) -> str:
    """Restore a new sidecar byte for byte and return the verified SHA-256 hex digest."""
    digest = hashlib.sha256()
    with Path(source).open("rb") as src, _new_file(Path(destination)) as dst:
        magic, size = _HEADER.unpack(_read(src, _HEADER.size))
        if magic != _MAGIC:
            raise ValueError("unsupported auxiliary package")
        for length in _block_sizes(size):
            raw = _decode(src, length)
            digest.update(raw)
            dst.write(raw)
        tail = _read(src, size % 2)
        digest.update(tail)
        dst.write(tail)
        if _read(src, digest.digest_size) != digest.digest():
            raise ValueError("auxiliary SHA-256 mismatch")
        if src.read(1):
            raise ValueError("trailing data after auxiliary payload")
    return digest.hexdigest()
