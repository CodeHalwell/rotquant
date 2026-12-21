"""Account for, pack or restore an exported rq-stream-planes-v1 arm.

python -m scripts.shortlist_stream_archive pack model.rqs model.rqz --receipt export.json
python -m scripts.shortlist_stream_archive restore model.rqz restored.rqs --receipt export.json

Provide --scores study/scores.json to match the study's ledger and archive
byte count if recorded. The export receipt must be retained for restoration.

Use shortlist_archive.HEADER with the length and SHA-256 of the decoded arm
file. Feed its bytes in segments(index, arm) order through the existing
RECORD and compress/decompress functions. The directory and each changed
bank begin independent RAW records. Original block, gap and trailer
boundaries survive everywhere else. Accounting alone writes no model files.

The calling Stream must complete its full GGUF SHA-256 check. A layer's
tensor views alone cannot authenticate the original header or padding.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from scripts import shortlist_archive as archive
from scripts import shortlist_gguf as hub
from scripts import shortlist_stream as study
from scripts import shortlist_stream_codec as codec
from scripts import shortlist_stream_export as stream
from scripts import shortlist_verify as verification

PINS = {
    "lfm": "eea5cc6fda3d2e5fd1e8846814700c9a28f8cbcd972cd736ce0a3a91a7829dc0",
    "inkling": "717fef84cfcd1c51bd1d16c378d99486a85be828d047c7c5f35a07a8b9401e76",
    "flint": "174f685555eeb03a006787c0543bd26971208981a12475587cf4327bad147ab6",
}


def _receipt(index):
    key = index["key"]
    if key not in PINS or index != hub.load(key):
        raise ValueError("Expected the pinned primary index")
    raw = (hub.OUT / f"{key}-lossless.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[key]:
        raise ValueError("Changed lossless receipt")
    return json.loads(raw)


def _check_base(index, receipt, chunks):
    if (
        receipt["format"] != "rotquant-full-archive-verification-v1"
        or receipt["round_trip"] is not True
        or receipt["source_sha256"] != index["sha256"]
        or receipt["source_bytes"] != index["bytes"]
        or any(receipt[k] != index[k] for k in ("key", "tier", "gguf", "file", "revision"))
    ):
        raise ValueError("Lossless receipt does not match the source")
    sizes, counts = Counter(), Counter()
    cursor = 0
    for pos, n, kind in chunks:
        if pos != cursor:
            raise ValueError("Discontinuous archive segments")
        archive._check(kind, n)
        counts[kind] += 1
        sizes[kind] += n
        cursor += n
    by_kind = receipt["by_type"]
    framing = archive.HEADER.size + len(chunks) * archive.RECORD.size
    if (
        cursor != index["bytes"]
        or counts.keys() != by_kind.keys()
        or receipt["record_count"] != len(chunks)
        or receipt["framing_bytes"] != framing
        or receipt["archive_bytes"] != framing + sum(d["payload"] for d in by_kind.values())
        or receipt["saved_bytes"] != cursor - receipt["archive_bytes"]
    ):
        raise ValueError("Archive inventory mismatch")
    for kind, d in by_kind.items():
        if (
            d["source"] != sizes[kind]
            or d["frames"] != counts[kind]
            or not counts[kind] <= d["payload"] <= sizes[kind]
            or (kind == "RAW" and d["payload"] != sizes[kind])
        ):
            raise ValueError("Archive type totals mismatch")


def _banks(index, chunks, names):
    """Map changed banks to entire original archive records, never partial ones."""
    by_start = {pos: (n, kind) for pos, n, kind in chunks}
    result = {}
    for name in names:
        t = index["tensors"][name]
        if not name.endswith("_exps.weight") or len(t["shape"]) != 3:
            raise ValueError("Expected a routed expert bank")
        cursor = t["offset"]
        stop = cursor + t["bytes"]
        pieces = []
        while cursor < stop:
            n, kind = by_start.get(cursor, (0, None))
            if not n or cursor + n > stop or kind != t["type"] or kind == "RAW":
                raise ValueError(f"Partial or misaligned source records for {name}")
            pieces.append((cursor - t["offset"], n, kind))
            cursor += n
        result[name] = pieces
    return result


def _literal(start, length):
    for pos in range(0, length, archive.MAX_CHUNK):
        yield start + pos, min(archive.MAX_CHUNK, length - pos), "RAW"


def _literal_size(length):
    return sum(n + archive.RECORD.size for _, n, _ in _literal(0, length))


def _size(t, mode):
    w, h, experts = t["shape"]
    return experts * codec._check((h, w), abs(mode))


def segments(index, arm):
    """Yield (offset in decoded arm, length, kind) for each archive record."""
    header, modes = study.directory(index, arm)
    chunks = list(archive.segments(index))
    _banks(index, chunks, modes)
    changes = {index["tensors"][name]["offset"]: name for name in modes}
    yield from _literal(0, len(header))
    dest, skip = len(header), 0
    for pos, n, kind in chunks:
        if pos < skip:
            continue
        if pos in changes:
            name = changes[pos]
            t = index["tensors"][name]
            skip = pos + t["bytes"]
            n = _size(t, modes[name])
            yield from _literal(dest, n)
        else:
            yield dest, n, kind
        dest += n


class Accounting:
    """Single-threaded. Add each physical layer once, then finalize after Ledger."""

    def __init__(self, index, ledger):
        self.index = index
        self.ledger = ledger
        self.receipt = _receipt(index)
        chunks = list(archive.segments(index))
        _check_base(index, self.receipt, chunks)
        self.headers = {a: study.directory(index, a) for a in ledger.arms}
        if ledger.index != index or ledger.headers != self.headers:
            raise ValueError("Ledger does not match indexed arms")
        names = {name for _, specs in self.headers.values() for name in specs}
        self.banks = _banks(index, chunks, names)
        self.removed = {}
        self.backend = None

    def __enter__(self):
        if self.backend is not None:
            raise RuntimeError("Accounting already active")
        self.backend = archive.backend()
        self.backend.__enter__()
        return self

    def __exit__(self, *exc):
        backend, self.backend = self.backend, None
        backend.__exit__(*exc)

    def add(self, raw):
        if self.backend is None:
            raise RuntimeError("Call add inside the Accounting context")
        for name in self.banks.keys() & raw.keys():
            if name in self.removed:
                raise ValueError(f"Duplicate bank {name}")
            data = memoryview(raw[name]).cast("B")
            if len(data) != self.index["tensors"][name]["bytes"]:
                raise ValueError(f"Unexpected source length for {name}")
            total = 0
            for off, n, kind in self.banks[name]:
                record, payload = verification._frame((kind, bytes(data[off : off + n])))
                total += len(record) + len(payload)
                del payload
            self.removed[name] = total

    def summary(self):
        if self.removed.keys() != self.banks.keys():
            raise ValueError("Missing changed banks")
        sizes = self.ledger.summary()
        totals = {}
        for arm, (header, modes) in self.headers.items():
            total = self.receipt["archive_bytes"] + _literal_size(len(header))
            decoded = self.index["bytes"] + len(header)
            for name, mode in modes.items():
                t = self.index["tensors"][name]
                n = self.ledger.count[name, mode]
                if n != _size(t, mode):
                    raise ValueError(f"Wrong encoded length for {name}")
                decoded += n - t["bytes"]
                total += _literal_size(n) - self.removed[name]
            if decoded != sizes[arm]["bytes"] or total < archive.HEADER.size:
                raise ValueError("Inconsistent decoded or archived size")
            totals[arm] = total
        return totals


def _identity(receipt, scores):
    if receipt.get("format") != "rq-stream-export-v1" or receipt.get("key") not in PINS:
        raise ValueError("Expected an rq-stream export receipt")
    plan = stream.Plan(hub.load(receipt["key"]), receipt["arm"], scores)
    if receipt.get("source_sha256") != plan.index["sha256"] or any(
        receipt.get(k) != v for k, v in plan.metadata.items()
    ):
        raise ValueError("Export receipt does not match source or directory")
    pin = receipt.get("artifact_sha256")
    if not isinstance(pin, str) or len(pin) != 64 or bytes.fromhex(pin).hex() != pin:
        raise ValueError("Invalid export SHA-256")
    header = archive.HEADER.pack(archive.MAGIC, plan.metadata["bytes"], bytes.fromhex(pin))
    expected = scores["scores"][plan.arm].get("archive_bytes") if scores is not None else None
    if expected is not None and (type(expected) is not int or expected <= len(header)):
        raise ValueError("Invalid study archive bytes")
    return plan, header, expected


def _check_banks(reader, receipt):
    if reader.receipt["bank_sha256"] != receipt.get("bank_sha256"):
        raise ValueError("Export receipt bank SHA-256 mismatch")


def _prepare(destination, required):
    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream._reserve(path, required, stream.RESERVE)
    return path


def _finish(out, destination):
    out.flush()
    os.fsync(out.fileno())
    stream._reserve(destination, 0, stream.RESERVE)


def _report(receipt, size, digest):
    return {
        "format": "rq-stream-archive-v1",
        "key": receipt["key"],
        "arm": receipt["arm"],
        "artifact_sha256": receipt["artifact_sha256"],
        "artifact_bytes": receipt["bytes"],
        "archive_sha256": digest.hexdigest(),
        "archive_bytes": size,
    }


def pack(source, destination, receipt, *, scores=None):
    """Pack a verified local RQS, decoding each chosen record before publication."""
    plan, header, expected = _identity(receipt, scores)
    spans = list(segments(plan.index, plan.arm))
    limit = len(header) + len(spans) * archive.RECORD.size + plan.metadata["bytes"]
    if expected is not None and expected > limit:
        raise ValueError("Study archive bytes exceed the literal bound")
    destination = _prepare(destination, expected or limit)
    packed = hashlib.sha256(header)
    decoded = hashlib.sha256()
    with stream.Reader(plan, source, receipt["artifact_sha256"]) as reader:
        _check_banks(reader, receipt)
        src = reader.f
        src.seek(0)
        with archive._fresh(destination) as out, archive.backend():
            out.write(header)
            for offset, n, kind in spans:
                if src.tell() != offset:
                    raise ValueError("Noncontiguous arm segments")
                data = stream._take(src, n)
                decoded.update(data)
                record, payload = verification._frame((kind, data))
                stream._reserve(destination, len(record) + len(payload), stream.RESERVE)
                for part in (record, payload):
                    packed.update(part)
                    out.write(part)
            if src.read(1) or decoded.hexdigest() != receipt["artifact_sha256"]:
                raise ValueError("Source arm changed during packing")
            if expected is not None and out.tell() != expected:
                raise ValueError("Study archive bytes mismatch")
            _finish(out, destination)
            if stream.ev.digest(Path(out.name)) != packed.hexdigest():
                raise ValueError("Staged archive SHA-256 mismatch")
            result = _report(receipt, out.tell(), packed)
    return result


def restore(source, destination, receipt, *, scores=None, archive_sha256=None):
    """Restore the exact exported arm, never the pre-quantization GGUF."""
    plan, header, expected = _identity(receipt, scores)
    destination = _prepare(destination, plan.metadata["bytes"])
    packed = hashlib.sha256(header)
    with Path(source).open("rb") as src:
        if expected is not None and os.fstat(src.fileno()).st_size != expected:
            raise ValueError("Study archive bytes mismatch")
        if stream._take(src, len(header)) != header:
            raise ValueError("Archive header does not match the pinned export")
        with archive._fresh(destination) as out, archive.backend():
            for offset, n, kind in segments(plan.index, plan.arm):
                record = stream._take(src, archive.RECORD.size)
                k, length, stored = archive.RECORD.unpack(record)
                if (out.tell(), k, length) != (
                    offset,
                    archive.KINDS.index(kind),
                    n,
                ) or not 0 < stored <= n:
                    raise ValueError("Invalid archive record")
                payload = stream._take(src, stored)
                packed.update(record)
                packed.update(payload)
                data = archive.decompress(payload, kind, n)
                stream._reserve(destination, n, stream.RESERVE)
                out.write(data)
            if src.read(1) or out.tell() != plan.metadata["bytes"]:
                raise ValueError("Unexpected archive length or trailing data")
            if archive_sha256 is not None and archive_sha256 != packed.hexdigest():
                raise ValueError("Archive SHA-256 mismatch")
            _finish(out, destination)
            with stream.Reader(plan, out.name, receipt["artifact_sha256"]) as reader:
                _check_banks(reader, receipt)
            result = _report(receipt, src.tell(), packed)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for name in ("pack", "restore"):
        sub = commands.add_parser(name)
        sub.add_argument("source", type=Path)
        sub.add_argument("destination", type=Path)
        sub.add_argument("--receipt", required=True, type=Path, help="Original RQS export JSON")
        sub.add_argument("--scores", type=Path)
        if name == "restore":
            sub.add_argument("--archive-sha256")
    args = cli.parse_args()
    receipt = json.loads(args.receipt.read_bytes())
    scores = json.loads(args.scores.read_bytes()) if args.scores else None
    if args.action == "pack":
        report = pack(args.source, args.destination, receipt, scores=scores)
    else:
        report = restore(
            args.source,
            args.destination,
            receipt,
            scores=scores,
            archive_sha256=args.archive_sha256,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
