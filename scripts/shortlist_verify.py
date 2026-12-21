"""Verify a complete, lossless GGUF archive using bounded streaming and no staging files.

Remote mode hashes the exact same bytes as shortlist_archive.pack, checks the
original file hash and checks each decoded frame. No model is written.
"""

import argparse
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import shortlist_archive as codec
from scripts import shortlist_gguf as hub


def groups(index, limit=32 << 20):
    if not codec.MAX_CHUNK <= limit <= hub.LIMIT:
        raise ValueError("Unexpected transfer size")
    used = 0
    items = []
    for entry in codec.segments(index):
        if used + entry[1] > limit:
            yield items
            items = []
            used = 0
        used += entry[1]
        items.append(entry)
    if items:
        yield items


def _block(index, group, read):
    start = group[0][0]
    size = sum(n for _, n, _ in group)
    raw = read(index, start, size)
    if len(raw) != size:
        raise ValueError("Short transfer")
    return group, raw


def _frame(item):
    kind, data = item
    encoded = codec.compress(data, kind)
    if codec.decompress(encoded, kind, len(data)) != data:
        raise ValueError("Round-trip failure")
    return codec.RECORD.pack(codec.KINDS.index(kind), len(data), len(encoded)), encoded


def verify(index, read=hub.read, workers=3):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 compression threads")
    source = hashlib.sha256()
    packed = hashlib.sha256()
    header = codec._header(index)
    packed.update(header)
    total = len(header)
    cursor = records = transfers = 0
    encoded_by_type = {}
    todo = iter(groups(index))
    t = time.monotonic()
    with (
        codec.backend(),
        ThreadPoolExecutor(max_workers=workers) as cpu,
        ThreadPoolExecutor(max_workers=4) as net,
    ):
        queue = deque()
        while True:
            while len(queue) < 6 and (g := next(todo, None)):
                queue.append(net.submit(_block, index, g, read))
            if not queue:
                break
            group, raw = queue.popleft().result()
            transfers += 1
            start = cursor
            source.update(raw)
            work = []
            for off, size, kind in group:
                if off != cursor:
                    raise ValueError("Discontinuous input")
                work.append((kind, raw[off - start : off - start + size]))
                cursor += size
            for (kind, part), (record, data) in zip(work, cpu.map(_frame, work), strict=True):
                packed.update(record)
                packed.update(data)
                total += len(record) + len(data)
                records += 1
                item = encoded_by_type.setdefault(kind, {"source": 0, "payload": 0, "frames": 0})
                item["source"] += len(part)
                item["payload"] += len(data)
                item["frames"] += 1
            if transfers % 16 == 0 or cursor == index["bytes"]:
                print(
                    index["key"],
                    cursor,
                    index["bytes"],
                    total,
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
    if cursor != index["bytes"] or source.hexdigest() != index["sha256"]:
        raise ValueError("Pinned source SHA-256 mismatch")
    return {
        "format": "rotquant-full-archive-verification-v1",
        "key": index["key"],
        "tier": index["tier"],
        "gguf": index["gguf"],
        "revision": index["revision"],
        "file": index["file"],
        "source_bytes": cursor,
        "source_sha256": source.hexdigest(),
        "archive_bytes": total,
        "archive_sha256": packed.hexdigest(),
        "saved_bytes": cursor - total,
        "record_count": records,
        "framing_bytes": len(header) + records * codec.RECORD.size,
        "by_type": encoded_by_type,
        "round_trip": True,
        "archive_written": False,
        "reference": "pinned GGUF",
        "perplexity": None,
        "promoted": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=hub.KEYS)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source", type=Path, help="Use a local GGUF in place of Hub reads")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.output.exists() or a.output.is_symlink() or not a.output.parent.is_dir():
        raise ValueError("Choose a new output file with existing parent")
    index = hub.load(a.name)
    if a.source is not None:
        if a.source.stat().st_size != index["bytes"]:
            raise ValueError("Unexpected source length")

        def local(_, offset, size):
            with a.source.open("rb") as f:
                f.seek(offset)
                return f.read(size)

        result = verify(index, local, a.workers)
    else:
        result = verify(index, workers=a.workers)
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
