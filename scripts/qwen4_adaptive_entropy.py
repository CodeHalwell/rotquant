"""Measure an exact byte-stream round trip of the adaptive 12 GB package, without writing an archive.

Use the original DFloat11/rANS blocks for all non-IQ data. Split each IQ block
into byte lanes before rANS. Every encoded, framed block is decoded back into
the running SHA-256 of the original file. This measures storage only.
"""

import argparse
import hashlib
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

from rotquant import entropy, qwen4_ans
from scripts import qwen4_ans_spans as spans
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_df11 as archive
from scripts import qwen4_tier as tier

LANES = {50, 56, 66, 74}
LANE = struct.Struct("<II")
CHUNK = 65536


def groups(width):
    """Group columns sharing a symbol distribution, preserving the exact byte order."""
    idx = np.arange(width)
    if width == 50:
        return (idx[:1], idx[1:2], idx[2:34], idx[34::2], idx[35::2])
    if width == 56:
        return (idx[:32], idx[32:48], idx[48::2], *(idx[i : i + 1] for i in range(49, 56, 2)))
    if width in (66, 74):
        core = idx[2:66].reshape(-1, 8)
        return (
            idx[:1],
            idx[1:2],
            core[:, :4].ravel(),
            core[:, 4:7].ravel(),
            core[:, 7],
            *((idx[66:],) if width == 74 else ()),
        )
    raise ValueError("Unknown IQ block size")


def pack_iq(raw, width, lib):
    x = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)
    if not 0 < len(x) <= CHUNK:
        raise ValueError("Invalid IQ block count")
    out = bytearray(LANE.pack(width, len(x)))
    for part in groups(width):
        symbols = x[:, part].tobytes()
        payload = qwen4_ans.encode(symbols, 2, lib)
        out.extend(
            archive.BLOCK.pack(2, len(payload)) if payload else archive.BLOCK.pack(0, len(symbols))
        )
        out.extend(payload or symbols)
    return bytes(out)


def unpack_iq(src, lib):
    if len(src) < LANE.size:
        raise ValueError("Truncated IQ header")
    width, count = LANE.unpack_from(src)
    parts = groups(width)
    if not 0 < count <= CHUNK:
        raise ValueError("Invalid block count")
    result = np.empty((count, width), dtype=np.uint8)
    p = LANE.size
    for part in parts:
        if p + archive.BLOCK.size > len(src):
            raise ValueError("Truncated IQ lane")
        tag, length = archive.BLOCK.unpack_from(src, p)
        p += archive.BLOCK.size
        if tag not in (0, 2) or not 0 < length <= len(part) * count or p + length > len(src):
            raise ValueError("Invalid IQ lane")
        data = src[p : p + length]
        if tag:
            data = qwen4_ans.decode(data, 2, lib)
        result[:, part] = np.frombuffer(data, dtype=np.uint8).reshape(count, len(part))
        p += length
    if p != len(src):
        raise ValueError("Trailing IQ bytes")
    return result.tobytes()


def segments(path, size):
    if not (path.name.startswith("layer") and path.suffix == ".safetensors"):
        yield from spans.spans(path, size)
        return
    index = int(path.stem[5:])
    with path.open("rb") as src:
        base, header = spans._header(path, src, size)
    yield 0, base
    for name, item in header.items():
        a, b = item["data_offsets"]
        if name in mixed.DIMS:
            kind = mixed.kinds(index)[name]
            width = mixed.iq.BLOCK_BYTES[kind]
            if (
                item["dtype"] != "U8"
                or item["shape"] != list(mixed.shapes(index)[name])
                or (b - a) % width
            ):
                raise ValueError("Unexpected IQ shape")
            yield width, b - a
        elif name in mixed.PROTECTED and item["dtype"] == "BF16":
            yield 1, b - a
        else:
            raise ValueError("Unexpected protected layer data")


def measure(path, lib, stats):
    size = path.stat().st_size
    restored = hashlib.sha256()
    n = archive.FILE.size
    with path.open("rb") as fp:
        for kind, length in segments(path, size):
            label = archive.ANS_KINDS.get(kind, {0: "literal", 1: "bf16"}.get(kind, f"iq{kind}"))
            start = n
            if kind in LANES:
                for offset in range(0, length, CHUNK * kind):
                    block = pack_iq(fp.read(min(length - offset, CHUNK * kind)), kind, lib)
                    restored.update(unpack_iq(block, lib))
                    n += archive.BLOCK.size + len(block)
            else:
                for tag, payload in archive._blocks(fp, kind, length, lib):
                    n += archive.BLOCK.size + len(payload)
                    if tag == 1:
                        payload = archive.df.unpack(payload)
                    elif tag != 0:
                        payload = qwen4_ans.decode(payload, tag, lib)
                    restored.update(payload)
            stats[label] += length - (n - start)
        if fp.tell() != size or restored.hexdigest() != tier.tr.sha(path):
            raise ValueError(f"Round trip failed: {path}")
    return n


def audit(run, output):
    model = run / "refined/study/frozen"
    tier.runtime.load(model, tier.BASE)
    files = [
        model / "manifest.json",
        model / "gains.safetensors",
        *(model / "model" / name for name in archive._paths()),
    ]
    size = tier.tr._bytes(model)
    if size != sum(p.stat().st_size for p in files):
        raise ValueError("Incomplete inventory")
    stats = defaultdict(int)
    total = len(archive.ANS_MAGIC)
    with entropy._compiled() as lib:
        for i, path in enumerate(files):
            total += measure(path, lib, stats)
            if i % 16 == 0:
                print(i, path.name, total, dict(stats), flush=True)
    tier.runtime.load(model, tier.BASE)
    if size - total != sum(stats.values()) - len(archive.ANS_MAGIC) - archive.FILE.size * len(
        files
    ):
        raise ValueError("Unaccounted framing")
    return trace.write(
        output,
        {
            "format": "qwen4-adaptive-entropy-audit-v1",
            "manifest_sha256": tier.BASE,
            "package_bytes": size,
            "framed_bytes": total,
            "net_savings": size - total,
            "savings_by_stream": dict(stats),
            "files": len(files),
            "round_trip": True,
            "archive_written": False,
            "resident_bytes": None,
            "promoted": False,
            "quality_passed": None,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    print(audit(**vars(cli.parse_args())))
