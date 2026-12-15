"""Freeze a disjoint Qwen4 calibration and evaluation split from the existing C4 archive.

Run python -m scripts.qwen4_fresh --inputs inputs.zip --tokenizer tokenizer.json
--output DIRECTORY. The first 16 records are calibration, the next 32 are test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_confirm as confirm
from scripts.audit_qwen4_moe import MODEL, REVISION

FRESH = "0abfe2f8492db911bc8bc315812d72ba7c151300fb1ba188dd83c3e2509c7230"
CALIBRATION = "8af0155aac5cb89acc4d2c66abadecf4e20dffbcdf3136a643c6b0b3ce4aba76"
TEST = "cb83683da543087a85effe4e090440696983764afba65785d8aee3fd2c63041e"
C4_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
# Source partitions and half-open spans, fixed before Qwen4 scoring.
SPANS = (
    ("calibration", "calibration", 8, 24),
    ("test", "recovery_validation", 0, 8),
    ("test", "recovery_selection", 0, 8),
    ("test", "selection", 0, 16),
)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _valid(record):
    return (
        isinstance(record, dict)
        and set(record) == {"row", "split", "ids"}
        and type(record["row"]) is int
        and record["row"] >= 0
        and isinstance(record["ids"], list)
        and len(record["ids"]) == 128
        and all(type(i) is int and 0 <= i < 248320 for i in record["ids"])
    )


def validate(records, previous=()):
    if not isinstance(records, list) or not all(_valid(r) for r in records):
        raise ValueError("Invalid 128-token C4 record")
    if [r["split"] for r in records] != ["calibration"] * 16 + ["test"] * 32:
        raise ValueError("Expected 16 calibration followed by 32 test windows")
    combined = [*previous, *records]
    if len({r["row"] for r in combined}) != len(combined):
        raise ValueError("Overlapping C4 source rows")
    if len({tuple(r["ids"]) for r in combined}) != len(combined):
        raise ValueError("Overlapping token windows")
    if (
        confirm._digest(records) != FRESH
        or confirm._digest(records[:16]) != CALIBRATION
        or confirm._digest(records[16:]) != TEST
    ):
        raise ValueError("Unexpected fresh C4 record digest")


def load(path):
    """Return only the 48 frozen records, after verifying the file and split hashes."""
    raw = Path(path).read_bytes()
    if _sha(raw) != FRESH:
        raise ValueError("Unexpected fresh C4 file digest")
    records = json.loads(raw)
    validate(records)
    return records


def _records(documents, before, after):
    def span(split, key, start, end):
        out = []
        for row in documents[key][start:end]:
            if row["domain"] != "c4" or len(row["input_ids"]) != 512:
                raise ValueError("Expected archived 512-token C4 sources")
            text = before.decode(row["input_ids"], skip_special_tokens=True)
            ids = after.encode(text, add_special_tokens=False).ids[:128]
            out.append({"row": row["source_row"], "split": split, "ids": ids})
        return out

    original = span("calibration", "calibration", 0, 8) + span("test", "test", 0, 8)
    extra = span("test", "test", 8, 24)
    confirm._validate(original, extra)
    fresh = [r for selection in SPANS for r in span(*selection)]
    validate(fresh, previous=original + extra)
    return fresh, original + extra


def _longest_shared(records):
    """Longest contiguous ID sequence shared by two distinct source rows."""

    def shared(n):
        seen = set()
        for record in records:
            ids = record["ids"]
            phrases = {tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)}
            if not seen.isdisjoint(phrases):
                return True
            seen.update(phrases)
        return False

    lo, hi = 0, 129
    while hi - lo > 1:
        middle = (lo + hi) // 2
        if shared(middle):
            lo = middle
        else:
            hi = middle
    return lo


def _write(path, data):
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.read_bytes() != data:
            raise FileExistsError(path)
        return
    with path.open("xb") as stream:
        stream.write(data)


def prepare(inputs: Path, tokenizer: Path, output: Path):
    """Reproduce both existing receipts, then freeze new records and provenance."""
    from tokenizers import Tokenizer, __version__

    with zipfile.ZipFile(inputs) as archive:
        raw = archive.read("data.json")
        source = archive.read("qwen/tokenizer.json")
    target = Path(tokenizer).read_bytes()
    if (_sha(raw), _sha(source), _sha(target)) != (
        prep.DATA,
        prep.SOURCE_TOKENIZER,
        prep.TOKENIZER,
    ):
        raise ValueError("Unexpected C4 or tokenizer digest")
    data = json.loads(raw)
    before, after = Tokenizer.from_str(source.decode()), Tokenizer.from_str(target.decode())
    fresh, previous = _records(data["documents"], before, after)
    report = {
        "model": MODEL,
        "revision": REVISION,
        "archive_sha256": _sha(Path(inputs).read_bytes()),
        "data_sha256": prep.DATA,
        "dataset": {
            "repo": "allenai/c4",
            "config": "en",
            "split": "train",
            "revision": C4_REVISION,
        },
        "source_model_revision": data["model_revision"],
        "source_tokenizer_sha256": prep.SOURCE_TOKENIZER,
        "tokenizer_sha256": prep.TOKENIZER,
        "tokenizers_version": __version__,
        "method": "Decode 512 archived IDs with special tokens skipped. Encode plain Qwen4 text without added special tokens. Keep the first 128 IDs.",
        "spans": [
            {
                "split": split,
                "source_partition": key,
                "start": start,
                "stop_exclusive": end,
                "source_rows": [r["source_row"] for r in data["documents"][key][start:end]],
            }
            for split, key, start, end in SPANS
        ],
        "previous_sha256": [confirm.ORIGINAL, confirm.EXTRA],
        "previous_rows": [r["row"] for r in previous],
        "unique_rows_and_windows": len(previous) + len(fresh),
        "longest_shared_span_tokens": _longest_shared(previous + fresh),
        "fresh_sha256": FRESH,
        "calibration_sha256": CALIBRATION,
        "test_sha256": TEST,
        "calibration_targets": 16 * 127,
        "test_targets": 32 * 127,
    }
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    _write(output / "fresh.json", confirm._canonical(fresh))
    _write(
        output / "fresh.provenance.json",
        (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
    )
    return fresh


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "tokenizer", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    prepare(**vars(parser.parse_args()))
    print("fresh.json", FRESH)
