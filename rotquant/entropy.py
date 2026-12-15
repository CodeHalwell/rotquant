"""Lossless offline packaging for native-v3 GGUF. No changes to inference."""

from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from .native_v3 import NATIVE_V3_HEADER, NATIVE_V3_MAGIC, NativeV3Layout

_MAGIC = b"RQANS1\0\0"
_HEADER = struct.Struct("<8sQ32s")
_RECORD = struct.Struct("<BII")
_CHUNK = 4 << 20
_RAW, _DEFLATE, _SHUFFLE, _ANS = 0, 1, 2, 16


@contextmanager
def _compiled():
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "entropy.so"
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
        lib = ctypes.CDLL(str(target))
        for fn in (lib.rq_entropy_pack, lib.rq_entropy_unpack):
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint,
            ]
            fn.restype = ctypes.c_size_t
        yield lib


def _spans(path, llama_cpp):
    # GGUFReader supplies offsets, alignment and tensor sizes. Never scan
    # user text for magic bytes or interpret metadata as compressed symbols.
    sys.path.insert(0, str(Path(llama_cpp).resolve() / "gguf-py"))
    try:
        from gguf import GGUFReader
    finally:
        sys.path.pop(0)
    reader = GGUFReader(str(path))
    spans = []
    for tensor in reader.tensors:
        if not tensor.name.endswith(".rqv3"):
            continue
        values = NATIVE_V3_HEADER.unpack_from(tensor.data)
        magic, version, header, bits, group, rows, width, sbits, block, flags, reserved, payload = (
            values
        )
        spec = NativeV3Layout(bits, group, rows, width, sbits, block)
        if (
            magic != NATIVE_V3_MAGIC
            or version != 3
            or header != NATIVE_V3_HEADER.size
            or flags
            or reserved
            or payload != spec.payload_bytes
            or tensor.n_bytes != header + payload
        ):
            raise ValueError(f"invalid native-v3 tensor {tensor.name}")
        # Leave incomplete bytes and final word padding in the ordinary stream.
        spans.append((int(tensor.data_offset) + header, (rows * width // 8) * bits, bits))
    if not spans:
        raise ValueError("no native-v3 GGUF tensors found")
    return sorted(spans)


def _segments(spans, total):
    cursor = 0
    for start, length, bits in spans:
        if start < cursor or start + length > total:
            raise ValueError("overlapping or truncated tensor span")
        yield 0, start - cursor
        yield bits, length
        cursor = start + length
    yield 0, total - cursor


def _encode(raw, bits, lib):
    if bits:
        out = ctypes.create_string_buffer(len(raw))
        n = lib.rq_entropy_pack(raw, len(raw), out, len(raw) - 1, bits)
        if n:
            return _ANS + bits, out.raw[:n]
        return _RAW, raw
    choices = [(_RAW, raw), (_DEFLATE, zlib.compress(raw, level=5))]
    if len(raw) >= 256:
        choices.append((_SHUFFLE, zlib.compress(raw[::2] + raw[1::2], level=5)))
    return min(choices, key=lambda pair: len(pair[1]))


def _decode(tag, data, length, lib):
    if tag == _RAW and len(data) == length:
        return data
    if tag in (_DEFLATE, _SHUFFLE):
        inflater = zlib.decompressobj()
        try:
            result = inflater.decompress(data, length + 1)
        except zlib.error as exc:
            raise ValueError("corrupt DEFLATE record") from exc
        if len(result) != length or not inflater.eof or inflater.unused_data:
            raise ValueError("invalid DEFLATE length")
        if tag == _SHUFFLE:
            raw = bytearray(length)
            mid = (length + 1) // 2
            raw[::2], raw[1::2] = result[:mid], result[mid:]
            return raw
        return result
    if _ANS < tag <= _ANS + 8:
        out = ctypes.create_string_buffer(length)
        n = lib.rq_entropy_unpack(data, len(data), out, length, tag - _ANS)
        if n == length:
            return out.raw
    raise ValueError("invalid entropy record")


def _read(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("truncated entropy archive")
    return data


def _destination(target):
    if target.exists() or target.is_symlink():
        raise FileExistsError("choose a fresh output path")
    target.parent.mkdir(parents=True, exist_ok=True)


def pack_gguf(source, archive, *, llama_cpp="third_party/llama.cpp"):
    """Use empirical per-chunk frequencies, retaining bytes when coding loses."""
    start = time.monotonic()
    src, dest = Path(source), Path(archive)
    _destination(dest)
    size = src.stat().st_size
    spans = _spans(src, llama_cpp)
    stats = defaultdict(lambda: {"raw_bytes": 0, "stored_bytes": 0, "chunks": 0})
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp, _compiled() as lib:
        stage = Path(temp) / "archive"
        with src.open("rb") as inp, stage.open("wb") as out:
            out.write(bytes(_HEADER.size))
            for bits, remaining in _segments(spans, size):
                chunk = _CHUNK // (bits or 1) * (bits or 1)
                while remaining:
                    raw = _read(inp, min(chunk, remaining))
                    remaining -= len(raw)
                    digest.update(raw)
                    tag, data = _encode(raw, bits, lib)
                    out.write(_RECORD.pack(tag, len(raw), len(data)))
                    out.write(data)
                    part = stats[f"w{bits}" if bits else "other"]
                    part["raw_bytes"] += len(raw)
                    part["stored_bytes"] += len(data) + _RECORD.size
                    part["chunks"] += 1
            if inp.read(1):
                raise ValueError("GGUF changed during packing")
            out.seek(0)
            out.write(_HEADER.pack(_MAGIC, size, digest.digest()))
        os.link(stage, dest)
    return {
        "original_bytes": size,
        "sha256": digest.hexdigest(),
        "archive_bytes": dest.stat().st_size,
        "segments": dict(stats),
        "matrices": len(spans),
        "seconds": time.monotonic() - start,
    }


def unpack_gguf(archive, output, *, max_bytes=64 << 30, expected_sha256=None):
    """Validate the reconstructed file before publishing it at a fresh path."""
    start = time.monotonic()
    src, dest = Path(archive), Path(output)
    _destination(dest)
    with src.open("rb") as inp:
        magic, size, expected = _HEADER.unpack(_read(inp, _HEADER.size))
        if magic != _MAGIC or not 0 < size <= max_bytes:
            raise ValueError("invalid archive or output size above limit")
        if expected_sha256 is not None and expected.hex() != expected_sha256:
            raise ValueError("unexpected original SHA-256")
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp, _compiled() as lib:
            stage = Path(temp) / "model"
            digest = hashlib.sha256()
            with stage.open("wb") as out:
                remaining = size
                while remaining:
                    tag, length, stored = _RECORD.unpack(_read(inp, _RECORD.size))
                    if not 0 < stored <= length <= min(remaining, _CHUNK):
                        raise ValueError("invalid record size")
                    raw = _decode(tag, _read(inp, stored), length, lib)
                    digest.update(raw)
                    out.write(raw)
                    remaining -= len(raw)
                if inp.read(1) or digest.digest() != expected:
                    raise ValueError("trailing data or original SHA-256 mismatch")
            os.link(stage, dest)
    return {
        "restored_bytes": size,
        "sha256": digest.hexdigest(),
        "seconds": time.monotonic() - start,
    }
