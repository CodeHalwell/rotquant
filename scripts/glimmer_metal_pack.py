"""Measure Glimmer packets, select a vocabulary split by bytes and export a text model."""

import argparse
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts import glimmer_archive as ga
from scripts import glimmer_metal as gm

MAGIC = b"RQGLMT1\0"
BUDGET = 12_000_000_000
TILE = 8192
VOCAB = ("token_embd.weight", "output.weight")
END = 196608


def layout(index):
    cursor = 0
    for name, info in sorted(index["tensors"].items(), key=lambda p: p[1]["offset"]):
        if info["type"] != "Q4_K":
            continue
        if cursor < info["offset"]:
            yield None, cursor, info["offset"] - cursor
        cursor = info["offset"]
        width, rows = info["shape"]
        step = TILE if name in VOCAB else rows
        for row in range(0, rows, step):
            size = min(step, rows - row) * (width // 256) * 144
            yield name, row, size
            cursor += size
        if cursor != info["offset"] + info["bytes"]:
            raise ValueError("Bad tensor size")
    if cursor < index["bytes"]:
        yield None, cursor, index["bytes"] - cursor


def metadata(name):
    return 48 if name.endswith(".attn_gate.weight") else 18


def items(index, archive):
    source = hashlib.sha256()
    with Path(archive).open("rb") as inp, ga.base.backend():
        unpack = ga._decoder(inp, index)
        records = iter(ga.base.segments(index))
        rest = b""
        for name, row, size in layout(index):
            data = bytearray()
            while len(data) < size:
                if not rest:
                    _, n, kind = next(records)
                    k, orig, m = ga.base.RECORD.unpack(ga.entropy._read(inp, ga.base.RECORD.size))
                    if orig != n or k != ga.base.KINDS.index(kind) or not 0 < m <= n:
                        raise ValueError("Bad source inventory")
                    rest = unpack(ga.entropy._read(inp, m), kind, n)
                    source.update(rest)
                count = min(len(rest), size - len(data))
                data.extend(rest[:count])
                rest = rest[count:]
            yield name, row, data
        if rest or next(records, None) or inp.read(1) or source.hexdigest() != index["sha256"]:
            raise ValueError("Wrong source")


def measure(index, archive, encoder):
    start = time.monotonic()

    def work(name, row, data):
        if not name:
            return (None, row, len(data), None)
        width = index["tensors"][name]["shape"][0]
        bits = metadata(name)

        def rate(pair):
            frame, _ = encoder.encode(data, width, bits, pair=pair)
            gm.inspect_packet(frame, width)
            return 4 + len(frame)

        try:
            return name, row, rate(False), rate(True) if name in VOCAB and row < END else None
        except Exception as exc:
            raise ValueError((name, row)) from exc

    queue = deque()
    rows = []
    with ThreadPoolExecutor(3) as pool:
        for item in items(index, archive):
            queue.append(pool.submit(work, *item))
            if len(queue) >= 4:
                rows.append(queue.popleft().result())
            if len(rows) % 32 == 0:
                print(len(rows), item[:2], round(time.monotonic() - start, 1), flush=True)
        rows.extend(f.result() for f in queue)
    return rows


def choose(rows):
    full = len(MAGIC) + 32 + sum(r[2] for r in rows)
    ladder = []
    for cutoff in range(END, -1, -TILE):
        saved = sum(a - b for name, row, a, b in rows if b is not None and row >= cutoff)
        ladder.append([cutoff, full - saved])
    return ladder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("receipt", type=Path)
    args = p.parse_args()
    import tempfile

    index = ga.hub.load("glimmer15")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "encoder.dylib"
        gm.build(path)
        rows = measure(index, args.archive, gm.Encoder(path))
    result = {"source": index["sha256"], "rates": rows, "ladder": choose(rows)}
    print(result["ladder"])
    with args.receipt.open("x") as f:
        json.dump(result, f)
