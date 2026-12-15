"""Freeze the separate 15 GB C4 holdout after checking the first holdout's source.

The original and new row numbers are zero-based JSONL lines in different shards.
Both sets exclude earlier calibration, validation, selection and evaluation text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import qwen4_unseen as base

SHARD = "en/c4-train.00513-of-01024.json.gz"
PREFIX_SHA = "34c82e103669814b41b05297700b61b2c2471ba7dd347c8d1491c694c3dae791"
FIRST = 2048
RECORDS = "0433de7786767843183590bbe26a0237ec93c9d10a717ff515b46337bf488f56"


def _prior(directory, before, after):
    rows = base.load(directory / "records.json")
    path = directory / "shard-prefix.bin"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected the first holdout's verified shard prefix")
    lines = base._prefix(path)
    prior, urls = {}, set()
    for r in rows:
        item = json.loads(lines[r["row"]])
        ids = base._eligible(item, before, after)
        if ids is None or ids[: base.WIDTH] != r["ids"] or item["url"] in urls:
            raise ValueError("First holdout source mismatch")
        urls.add(item["url"])
        prior[r["row"]] = ids
    return prior, urls


def load(path):
    raw = Path(path).read_bytes()
    if base.fresh._sha(raw) != RECORDS:
        raise ValueError("Unexpected 15 GB holdout file digest")
    rows = json.loads(raw)
    base._validate(rows, first=FIRST, digest=RECORDS)
    return rows


def paired(original_nll, candidate_nll):
    quality = base.paired(original_nll, candidate_nll)
    quality["records_sha256"] = RECORDS
    return quality


def _build(inputs, tokenizer, previous, output):
    before, after, history, excluded = base._archive(inputs, tokenizer)
    prior, urls = _prior(previous, before, after)
    if not excluded.isdisjoint(prior):
        raise ValueError("First holdout overlaps archived rows")
    history.update(prior)
    excluded.update(prior)
    lines = base._prefix(output / "shard-prefix.bin", shard=SHARD, digest=PREFIX_SHA)
    rows, rejected = base._select(
        lines, before, after, history, excluded, first=FIRST, prior_urls=urls
    )
    return rows, rejected, history, excluded


def prepare(inputs, tokenizer, previous, output):
    from tokenizers import __version__

    previous, output = Path(previous), Path(output)
    output.mkdir(exist_ok=True, parents=True)
    rows, rejected, history, excluded = _build(inputs, tokenizer, previous, output)
    base._validate(rows, first=FIRST, digest=RECORDS)
    longest = base._shared(history, rows)
    if longest >= base.SPAN:
        raise ValueError("Contiguous overlap with prior windows")
    report = {
        "model": base.MODEL,
        "revision": base.REVISION,
        "dataset": {
            "repo": "allenai/c4",
            "revision": base.fresh.C4_REVISION,
            "config": "en",
            "split": "train",
            "shard": SHARD,
            "prefix_bytes": base.PREFIX_BYTES,
            "prefix_sha256": PREFIX_SHA,
        },
        "method": "Take the first 128 eligible documents from zero-based line 2048. Require "
        "512 original tokenizer IDs. Decode the first 512 skipping special tokens, "
        "re-encode with Qwen4 without special tokens and keep the first 128. Exclude "
        "earlier row labels, duplicate URLs including those from the first holdout, "
        "and any 13-token match before truncation to 128 against archived documents, "
        "first holdout sources and previously selected rows.",
        "scope": "For the 15 GB confirmation only. RotQuant holdout, pretraining overlap unknown.",
        "previous_holdout_sha256": base.RECORDS,
        "previous_holdout_source_sha256": base.PREFIX_SHA,
        "first_row_checked": FIRST,
        "last_row_checked": rows[-1]["row"],
        "rejected": rejected,
        "archive_data_sha256": base.fresh.prep.DATA,
        "prior_rows_sha256": base._HISTORY,
        "prior_labels_checked": len(excluded),
        "prior_documents_checked": len(history),
        "longest_shared_span_tokens": longest,
        "source_tokenizer_sha256": base.fresh.prep.SOURCE_TOKENIZER,
        "tokenizer_sha256": base.fresh.prep.TOKENIZER,
        "tokenizers_version": __version__,
        "records_sha256": RECORDS,
        "rows": [r["row"] for r in rows],
        "documents": base.DOCUMENTS,
        "tokens_per_document": base.WIDTH,
        "targets": base.DOCUMENTS * (base.WIDTH - 1),
        "comparison": "Mean paired next-token NLL difference, transformed to percent "
        "perplexity change vs original. Report strict <2% on the point estimate and "
        "separately on the upper endpoint of a paired two-sided 95% document bootstrap "
        "interval (2,000 draws, seed 17). No exclusions after scoring.",
    }
    base.fresh._write(output / "records.json", base.confirm._canonical(rows))
    base.fresh._write(
        output / "provenance.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "tokenizer", "previous", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    print("records.json", prepare(**vars(parser.parse_args()))["records_sha256"])
