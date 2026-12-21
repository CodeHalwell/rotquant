"""Stream one local pinned GGUF into an exact rANS archive or restore it.

Q4_K, Q5_K, Q6_K, IQ4_NL, NVFP4 and Q8_0 tensors are coded, including dense projections.
Header, alignment, external scales and other formats pass through unchanged.
A new .gguf must be reconstructed before the original server can load it.
"""

import argparse
import hashlib
import json
import os
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from rotquant import entropy
from scripts import shortlist_expert_pilot as pilot
from scripts import shortlist_gguf as hub

MAGIC = b"RQGGEX1\0"
HEADER = struct.Struct("<8sQ32s")
RECORD = struct.Struct("<BII")
KINDS = ("RAW", "NVFP4", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL")
MAX_CHUNK = 4 << 20
BLOCK_BYTES = {"RAW": 1, **{k: v[0] for k, v in pilot._LAYOUT.items()}}
_lock = Lock()
_lib = None
_users = 0


@contextmanager
def backend():
    """Share the native library between streaming workers, closing on last exit."""
    global _lib, _users, _compiler
    with _lock:
        if _users == 0:
            _compiler = entropy._compiled()
            _lib = _compiler.__enter__()
        _users += 1
    try:
        yield
    finally:
        with _lock:
            _users -= 1
            if _users == 0:
                _lib = None
                _compiler.__exit__(None, None, None)


def _check(kind, n):
    if kind not in KINDS or type(n) is not int or not 0 < n <= MAX_CHUNK or n % BLOCK_BYTES[kind]:
        raise ValueError("Expected whole GGML blocks, up to 4 MiB")


def compress(payload: bytes, kind: str) -> bytes:
    """Return an encoded frame or an unmodified literal when compression loses."""
    _check(kind, len(payload))
    if kind == "RAW":
        return payload
    if _lib is None:
        raise RuntimeError("Call compress inside with backend()")
    scales, codes, bits = pilot._split(payload, kind)
    frame = pilot._frame(scales, codes, bits, b"", _lib)
    return frame if len(frame) < len(payload) else payload


def decompress(payload: bytes, kind: str, original_size: int) -> bytes:
    _check(kind, original_size)
    if len(payload) == original_size:
        return payload
    if kind == "RAW" or not pilot._HEADER.size < len(payload) < original_size:
        raise ValueError("Bad chunk length")
    if _lib is None:
        raise RuntimeError("Call decompress inside with backend()")
    scales, codes, signs = pilot._open(payload, _lib)
    block, _, n, bits = pilot._LAYOUT[kind]
    if (
        signs
        or len(scales) != original_size // block * n
        or len(codes) + len(scales) != original_size
        or pilot._HEADER.unpack_from(payload)[1] != bits
    ):
        raise ValueError("Wrong block format or size")
    return pilot._join(scales, codes, kind)


def segments(index):
    """Yield contiguous (absolute offset, size, kind) triples, including gaps."""

    def chunks(start, end, kind):
        block = BLOCK_BYTES[kind]
        if end < start or (end - start) % block:
            raise ValueError("Overlapping or incomplete tensor")
        cap = MAX_CHUNK // block * block
        for i in range(start, end, cap):
            yield i, min(cap, end - i), kind

    cursor = 0
    for item in sorted(index["tensors"].values(), key=lambda t: t["offset"]):
        if item["type"] not in pilot._LAYOUT:
            continue
        start = item["offset"]
        yield from chunks(cursor, start, "RAW")
        cursor = start + item["bytes"]
        yield from chunks(start, cursor, item["type"])
    yield from chunks(cursor, index["bytes"], "RAW")


@contextmanager
def _fresh(path):
    """Publish only a verified file. An existing destination always survives."""
    path = Path(path)
    entropy._destination(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        temp = Path(d) / "stream"
        with temp.open("xb") as out:
            yield out
        os.link(temp, path)


def _header(index):
    return HEADER.pack(MAGIC, index["bytes"], bytes.fromhex(index["sha256"]))


def pack(index, source, destination):
    """Encode from disk and verify every frame before publishing."""
    if Path(source).stat().st_size != index["bytes"]:
        raise ValueError("Original file size mismatch")
    digest = hashlib.sha256()
    with Path(source).open("rb") as inp, _fresh(destination) as out, backend():
        out.write(_header(index))
        for _, n, kind in segments(index):
            raw = entropy._read(inp, n)
            digest.update(raw)
            stored = compress(raw, kind)
            if decompress(stored, kind, n) != raw:
                raise ValueError("Round-trip failure")
            out.write(RECORD.pack(KINDS.index(kind), n, len(stored)))
            out.write(stored)
        if inp.read(1) or digest.hexdigest() != index["sha256"]:
            raise ValueError("Original GGUF SHA-256 mismatch")
        return {
            "gguf_bytes": index["bytes"],
            "sha256": digest.hexdigest(),
            "archive_bytes": out.tell(),
        }


def unpack(index, source, destination):
    """Restore a GGUF, verifying every length and the pinned original hash."""
    digest = hashlib.sha256()
    with Path(source).open("rb") as inp, _fresh(destination) as out, backend():
        if entropy._read(inp, HEADER.size) != _header(index):
            raise ValueError("Archive identity mismatch")
        for _, n, kind in segments(index):
            k, expected, stored = RECORD.unpack(entropy._read(inp, RECORD.size))
            if k != KINDS.index(kind) or n != expected or not 0 < stored <= n:
                raise ValueError("Chunk inventory mismatch")
            raw = decompress(entropy._read(inp, stored), kind, n)
            digest.update(raw)
            out.write(raw)
        if inp.read(1) or digest.hexdigest() != index["sha256"] or out.tell() != index["bytes"]:
            raise ValueError("Restored GGUF SHA-256 mismatch or trailing data")
        return {"gguf_bytes": out.tell(), "sha256": digest.hexdigest(), "archive_bytes": inp.tell()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("pack", "unpack"))
    cli.add_argument("key", choices=hub.KEYS)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--control", action="store_true")
    args = cli.parse_args()
    action = pack if args.mode == "pack" else unpack
    print(
        json.dumps(action(hub.load(args.key, control=args.control), args.source, args.destination))
    )
