"""Freeze disjoint Qwen4 recovery, selection and final C4 evaluation records.

The inputs follow qwen4_unseen. Row labels are zero-based JSONL line numbers
on distinct English shards. This split concerns RotQuant only. Model pretraining
overlap is unknown. Only load the final split after choosing a frozen candidate.
"""

from __future__ import annotations

import argparse
import json
import zipfile
import zlib
from collections import Counter
from itertools import chain, pairwise
from pathlib import Path
from urllib.request import Request, urlopen

from scripts import qwen4_unseen as base
from scripts import qwen4_unseen15 as second

WIDTH = base.WIDTH
DOCUMENTS = {"train": 64, "dev": 32, "final": 256}
LABELS = {"train": "calibration", "dev": "validation", "final": "test"}
FIRST = {"train": 3072, "dev": 4096, "final": 5120}
SHARDS = {"archive": 0, "train": 514, "dev": 515, "final": 516}
PREFIX_SHA = {
    "archive": "57860fc6417c605d92606dd2ad1490bab9f619cc0f5cbf49117dc520e8f65403",
    "train": "899d4e483c6220ec8339ed7caf3daa29ac5723e3d46db2952fb04c527123bed3",
    "dev": "9252ba276cd3e4f69c50e8baa64d042d78c2f905f7236f255fcd6d78f121c25e",
    "final": "664c795db2a593e1660fc96173f58bfa64870ade04a0032ddbf2c3758df12758",
}
RECORDS = {
    "train": "16b9b6d3696a5b3038ea94b5fdd8bc71f99bbb90f8485847388b9bd207064562",
    "dev": "0bc812d48468f846d3c97627a30edced80cd2c35758d29a5b48e593d5061b936",
    "final": "f5d4a2d13e4887e4c4d2a2ea9570320c06d87e6dbb62b9d33f18549305f1ce3c",
}


def _shard(split):
    return f"en/c4-train.{SHARDS[split]:05d}-of-01024.json.gz"


def _prefix_size(split):
    return (2 if split == "archive" else 8) << 20


def _prefix(output, split):
    folder = output / split
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "shard-prefix.bin"
    size = _prefix_size(split)
    if path.is_symlink():
        raise ValueError("C4 prefixes must be regular files")
    if path.exists():
        raw = path.read_bytes()
    else:
        url = (
            "https://huggingface.co/datasets/allenai/c4/resolve/"
            f"{base.fresh.C4_REVISION}/{_shard(split)}"
        )
        headers = {"Range": f"bytes=0-{size - 1}", "Accept-Encoding": "identity"}
        with urlopen(Request(url, headers=headers), timeout=90) as response:
            if response.status != 206:
                raise ValueError("Expected a bounded C4 response")
            raw = response.read(size + 1)
    if len(raw) != size or base.fresh._sha(raw) != PREFIX_SHA[split]:
        raise ValueError(f"Wrong C4 prefix for {split}")
    base.fresh._write(path, raw)
    # Drop the unterminated row at the end of the compressed byte range.
    return zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw).split(b"\n")[:-1]


def _archive_urls(inputs, lines, before):
    """Also exclude the original URLs, which were absent from the token archive."""
    with zipfile.ZipFile(inputs) as archive:
        raw = archive.read("data.json")
    if base.fresh._sha(raw) != base.fresh.prep.DATA:
        raise ValueError("Unexpected C4 archive")
    urls = set()
    for row in chain.from_iterable(json.loads(raw)["documents"].values()):
        item = json.loads(lines[row["source_row"]])
        ids = row["input_ids"]
        if before.encode(item["text"], add_special_tokens=False).ids[: len(ids)] != ids:
            raise ValueError("Archived C4 token IDs differ from their source")
        urls.add(item["url"])
    return urls


def _holdout(directory, dataset, before, after):
    rows = dataset.load(directory / "records.json")
    prefix = directory / "shard-prefix.bin"
    if not prefix.is_file() or prefix.is_symlink():
        raise ValueError("Missing prior C4 prefix")
    lines = base._prefix(prefix, shard=dataset.SHARD, digest=dataset.PREFIX_SHA)
    for row in rows:
        item = json.loads(lines[row["row"]])
        ids = base._eligible(item, before, after)
        if ids is None or ids[:WIDTH] != row["ids"]:
            raise ValueError("Previous holdout did not match its shard")
        yield row["row"], ids, item["url"]


def _history(inputs, tokenizer, previous, output):
    before, after, history, excluded = base._archive(inputs, tokenizer)
    urls = _archive_urls(inputs, _prefix(output, "archive"), before)
    for folder, dataset in (("holdout", base), ("holdout15", second)):
        for row, ids, url in _holdout(previous / folder, dataset, before, after):
            if row in excluded:
                raise ValueError("Previous holdout and archive labels collide")
            history[row] = ids
            excluded.add(row)
            urls.add(url)
    return before, after, history, excluded, urls


def _select(split, lines, before, after, history, excluded, urls):
    """Update exclusions with the full converted 512-token inputs, even across splits."""
    seen = set().union(*(base._spans(ids) for ids in history.values()))
    selected, rejected = [], Counter()
    start = FIRST[split]
    for row, line in enumerate(lines[start:], start):
        if row in excluded:
            rejected["previous_row_label"] += 1
            continue
        item = json.loads(line)
        if item["url"] in urls:
            rejected["duplicate_url"] += 1
            continue
        ids = base._eligible(item, before, after)
        if ids is None:
            rejected["short"] += 1
            continue
        spans = base._spans(ids)
        if not seen.isdisjoint(spans):
            rejected["shared_span"] += 1
            continue
        seen.update(spans)
        history[row] = ids
        excluded.add(row)
        urls.add(item["url"])
        selected.append({"row": row, "split": LABELS[split], "ids": ids[:WIDTH]})
        if len(selected) == DOCUMENTS[split]:
            return selected, dict(rejected)
    raise ValueError(f"Insufficient eligible rows for {split}")


def _validate(rows, split):
    count = DOCUMENTS[split]
    if (
        not isinstance(rows, list)
        or len(rows) != count
        or not all(base.fresh._valid(r) and r["split"] == LABELS[split] for r in rows)
        or rows[0]["row"] < FIRST[split]
        or any(a["row"] >= b["row"] for a, b in pairwise(rows))
        or len({tuple(r["ids"]) for r in rows}) != count
    ):
        raise ValueError(f"Invalid or unordered {split} windows")
    if base.confirm._digest(rows) != RECORDS[split]:
        raise ValueError(f"Unexpected {split} records digest")


def load(path, split):
    """Validate and return only the specified split. Never open the other splits."""
    if split not in RECORDS:
        raise ValueError("Expected train, dev or final")
    raw = Path(path).read_bytes()
    if base.fresh._sha(raw) != RECORDS[split]:
        raise ValueError(f"Unexpected {split} file digest")
    rows = json.loads(raw)
    _validate(rows, split)
    return rows


def _report(split, rows, rejected, counts, longest):
    from tokenizers import __version__

    return {
        "model": base.MODEL,
        "revision": base.REVISION,
        "dataset": {
            "repo": "allenai/c4",
            "revision": base.fresh.C4_REVISION,
            "config": "en",
            "split": "train",
            "shard": _shard(split),
            "prefix_bytes": _prefix_size(split),
            "prefix_sha256": PREFIX_SHA[split],
        },
        "method": "First eligible rows from the fixed zero-based starting line. Require "
        "512 original tokenizer IDs. Decode the first 512 skipping special tokens and "
        "re-encode with Qwen4 without added special tokens. Reject a previous row number, "
        "duplicate URL or any shared 13-token span before truncation to 128 IDs. Each "
        "new row is checked against archived documents, holdouts A and B, and every "
        "earlier selected row including other splits.",
        "scope": "RotQuant split only. Model pretraining overlap is unknown.",
        "role": split,
        "record_split": LABELS[split],
        "first_row_checked": FIRST[split],
        "last_row_checked": rows[-1]["row"],
        "rejected": rejected,
        "archive_data_sha256": base.fresh.prep.DATA,
        "archive_url_shard": _shard("archive"),
        "archive_url_prefix_sha256": PREFIX_SHA["archive"],
        "prior_rows_sha256": base._HISTORY,
        "previous_holdout_sha256": [base.RECORDS, second.RECORDS],
        "previous_holdout_prefix_sha256": [base.PREFIX_SHA, second.PREFIX_SHA],
        "prior_documents_checked": counts[0],
        "prior_labels_checked": counts[1],
        "prior_urls_checked": counts[2],
        "longest_shared_span_tokens": longest,
        "source_tokenizer_sha256": base.fresh.prep.SOURCE_TOKENIZER,
        "tokenizer_sha256": base.fresh.prep.TOKENIZER,
        "tokenizers_version": __version__,
        "records_sha256": RECORDS[split],
        "rows": [r["row"] for r in rows],
        "documents": DOCUMENTS[split],
        "tokens_per_document": WIDTH,
        "targets": DOCUMENTS[split] * (WIDTH - 1),
    }


def _freeze(path, report):
    raw = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    base.fresh._write(path, raw)
    return base.fresh._sha(raw)


def prepare(inputs, tokenizer, previous, output):
    """Reproduce all three frozen inputs and their provenance without overwriting data."""
    previous, output = Path(previous), Path(output)
    before, after, history, excluded, urls = _history(inputs, tokenizer, previous, output)
    reports = {}
    for split in DOCUMENTS:
        prior = history.copy()
        counts = len(history), len(excluded), len(urls)
        lines = _prefix(output, split)
        rows, rejected = _select(split, lines, before, after, history, excluded, urls)
        _validate(rows, split)
        longest = base._shared(prior, rows)
        if longest >= base.SPAN:
            raise ValueError("Contiguous overlap with previous or newly selected windows")
        report = _report(split, rows, rejected, counts, longest)
        folder = output / split
        base.fresh._write(folder / "records.json", base.confirm._canonical(rows))
        reports[split] = _freeze(folder / "provenance.json", report)
        print(split, RECORDS[split], "longest shared span", longest, flush=True)
    seal = {
        "records_sha256": RECORDS,
        "provenance_sha256": reports,
        "documents": DOCUMENTS,
        "final_targets": DOCUMENTS["final"] * (WIDTH - 1),
        "protocol": "Fit only on train, select on dev, then score one frozen candidate "
        "on all final documents against the original using mean paired next-token NLL. "
        "Report percent perplexity change and its two-sided 95% paired document bootstrap "
        "interval using 2000 draws and seed 17. No exclusions after scoring.",
    }
    return _freeze(output / "seal.json", seal)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "tokenizer", "previous", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    print("seal.json", prepare(**vars(cli.parse_args())))
