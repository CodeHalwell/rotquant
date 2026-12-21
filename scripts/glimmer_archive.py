"""Encode a pinned QAT GGUF into a byte-exact RotQuant archive, or verify it in flight.

Use --archive to keep the result and --restore to recover a llama.cpp GGUF.
The default verifies and measures both codecs without staging a checkpoint.
"""

import argparse
import hashlib
import json
import os
import shutil
import time
import zlib
from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

from rotquant import entropy
from scripts import glimmer_fixed
from scripts import shortlist_archive as base
from scripts import shortlist_expert_pilot as pilot
from scripts import shortlist_gguf as hub
from scripts import shortlist_verify as stream

MAGIC = b"RQGLQK2\0"


def header(index, fixed=False):
    return base.HEADER.pack(
        glimmer_fixed.MAGIC if fixed else MAGIC, index["bytes"], bytes.fromhex(index["sha256"])
    )


def pack_scales(raw):
    """QAT often repeats each of the three scale selectors four times."""
    a = np.frombuffer(raw, "u1").reshape(-1, 16)
    selectors = a[:, 4:].reshape(-1, 3, 4)
    if np.all(selectors == selectors[:, :, :1]):
        a = np.column_stack((a[:, :4], selectors[:, :, 0]))
    return bytes([a.shape[1]]) + zlib.compress(a.T.tobytes(), level=3)


def unpack_scales(data, blocks):
    if not data or data[0] not in (7, 16):
        raise ValueError("Invalid scale stream")
    width = data[0]
    decoded = entropy._decode(entropy._DEFLATE, data[1:], blocks * width, None)
    a = np.frombuffer(decoded, "u1").reshape(width, blocks).T
    if width == 7:
        a = np.column_stack((a[:, :4], a[:, 4:].repeat(4, axis=1)))
    return a.tobytes()


def decode(frame, kind, n):
    base._check(kind, n)
    if len(frame) == n:
        return frame
    if kind != "Q4_K" or not pilot._HEADER.size < len(frame) < n:
        raise ValueError("Unexpected compressed record")
    _, bits, _, ns, count, _, _ = pilot._HEADER.unpack_from(frame)
    if bits != 4 or ns or count != n // 144 * 128:
        raise ValueError("Invalid Q4_K layout")
    aux, codes, _ = pilot._open(frame, base._lib)
    return pilot._join(unpack_scales(aux, n // 144), codes, kind)


def encode(item):
    kind, raw = item
    base._check(kind, len(raw))
    if kind == "RAW":
        return raw, len(raw)
    if kind != "Q4_K":
        raise ValueError("Expected Q4_K or raw")
    scales, codes, bits = pilot._split(raw, kind)
    aux = pack_scales(scales)
    frame = pilot._frame(aux, codes, bits, b"", base._lib)
    # Identical rANS code stream and fixed-size header in the original codec.
    old = min(len(raw), len(frame) - len(aux) + len(scales))
    stored = frame if len(frame) < len(raw) else raw
    if decode(stored, kind, len(raw)) != raw:
        raise ValueError("Failed byte comparison")
    return stored, old


def _write(out, data):
    if out is not None:
        if shutil.disk_usage(Path(out.name).parent).free < len(data) + (6 << 30):
            raise OSError("Less than 6 GiB would remain on the output device")
        out.write(data)


def verify(index, archive=None, read=hub.read, *, fixed=False):
    source, packed = hashlib.sha256(), hashlib.sha256()
    prefix = header(index, fixed)
    packed.update(prefix)
    total = len(prefix)
    prior = 0 if fixed else total
    cursor = records = 0
    batches = iter(stream.groups(index))
    queue = deque()
    start = time.monotonic()
    with (
        glimmer_fixed.backend() if fixed else base.backend() as backend,
        ThreadPoolExecutor(3) as cpu,
        ThreadPoolExecutor(4) as net,
        base._fresh(archive) if archive else nullcontext() as out,
    ):
        _write(out, prefix)
        while True:
            while len(queue) < 6 and (g := next(batches, None)):
                queue.append(net.submit(stream._block, index, g, read))
            if not queue:
                break
            group, data = queue.popleft().result()
            source.update(data)
            pos = cursor
            work = []
            for off, n, kind in group:
                if off != cursor:
                    raise ValueError("Discontinuous payload")
                work.append((kind, data[off - pos : off - pos + n]))
                cursor += n
            for (kind, raw), (frame, old) in zip(
                work, cpu.map(backend.encode if fixed else encode, work), strict=True
            ):
                record = base.RECORD.pack(base.KINDS.index(kind), len(raw), len(frame))
                for part in (record, frame):
                    packed.update(part)
                    _write(out, part)
                prior += old if fixed else len(record) + old
                total += len(record) + len(frame)
                records += 1
            if cursor // (512 << 20) != pos // (512 << 20) or cursor == index["bytes"]:
                print(cursor, total, round(time.monotonic() - start, 1), flush=True)
        if cursor != index["bytes"] or source.hexdigest() != index["sha256"]:
            raise ValueError("Source identity mismatch")
    return {
        "format": "RQGL135" if fixed else "RQGLQK2",
        "source": {k: index[k] for k in ("gguf", "revision", "file", "bytes", "sha256")},
        "archive_bytes": total,
        "archive_sha256": packed.hexdigest(),
        "archive_written": archive is not None,
        ("direct_decoded_values" if fixed else "original_codec_bytes"): prior,
        "record_count": records,
        "round_trip": True,
    }


def _decoder(inp, index):
    prefix = entropy._read(inp, base.HEADER.size)
    if prefix == header(index):
        return decode
    if prefix == header(index, True):
        return glimmer_fixed.expand
    raise ValueError("Wrong archive header")


@contextmanager
def reader(index, archive):
    """Return a thread-safe range reader after checking the restored GGUF hash.

    Callers need no original GGUF or second disk copy. Bind subsequent reads
    to the same checked bytes even if the archive changes on disk.
    """
    digest = hashlib.sha256()
    starts = []
    frames = []
    with Path(archive).open("rb") as inp, base.backend():
        unpack = _decoder(inp, index)
        for start, size, kind in base.segments(index):
            k, n, m = base.RECORD.unpack(entropy._read(inp, base.RECORD.size))
            if k != base.KINDS.index(kind) or size != n or not 0 < m <= n:
                raise ValueError("Wrong chunk inventory")
            pos = inp.tell()
            data = entropy._read(inp, m)
            digest.update(unpack(data, kind, n))
            starts.append(start)
            frames.append((pos, m, kind, n, hashlib.sha256(data).digest()))
        if inp.read(1) or digest.hexdigest() != index["sha256"]:
            raise ValueError("Archive verification failed")

        def read(request, offset, size):
            if (
                request is not index
                or type(offset) is not int
                or type(size) is not int
                or not 0 < size <= hub.LIMIT
                or not 0 <= offset <= index["bytes"] - size
            ):
                raise ValueError("Invalid archive range")
            i = bisect_right(starts, offset) - 1
            stop = offset + size
            result = bytearray()
            while offset < stop:
                pos, m, kind, n, expected = frames[i]
                data = os.pread(inp.fileno(), m, pos)
                if len(data) != m or hashlib.sha256(data).digest() != expected:
                    raise ValueError("Archive frame changed")
                first = offset - starts[i]
                count = min(stop - offset, n - first)
                result.extend(unpack(data, kind, n)[first : first + count])
                offset += count
                i += 1
            return bytes(result)

        yield read


def restore(index, archive, destination):
    source = hashlib.sha256()
    with Path(archive).open("rb") as inp, base._fresh(destination) as out, base.backend():
        unpack = _decoder(inp, index)
        for _, size, kind in base.segments(index):
            k, n, m = base.RECORD.unpack(entropy._read(inp, base.RECORD.size))
            if k != base.KINDS.index(kind) or size != n or not 0 < m <= n:
                raise ValueError("Wrong chunk inventory")
            raw = unpack(entropy._read(inp, m), kind, n)
            source.update(raw)
            _write(out, raw)
        if inp.read(1) or source.hexdigest() != index["sha256"] or out.tell() != index["bytes"]:
            raise ValueError("Restoration mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument(
        "--fixed", action="store_true", help="Use fixed-stride QAT blocks instead of rANS"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--receipt", type=Path)
    action.add_argument("--restore", type=Path)
    args = parser.parse_args()
    index = hub.load("glimmer15")
    if args.restore:
        if not args.archive:
            parser.error("Supply --archive for restoration")
        restore(index, args.archive, args.restore)
    else:
        if args.archive and args.archive.resolve() == args.receipt.resolve():
            parser.error("Use separate archive and receipt paths")
        entropy._destination(args.receipt)
        result = verify(index, args.archive, fixed=args.fixed)
        with args.receipt.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
