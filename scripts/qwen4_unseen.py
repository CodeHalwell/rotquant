"""Freeze one disjoint C4 shard sample and compare two sets of paired Qwen4 losses.

The row number is the zero-based JSONL line in the specified English train shard.
The holdout is unseen by the RotQuant fitting and selection procedures. Nothing
here establishes whether the model developer used the text for pretraining.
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

import torch

from scripts import qwen4_confirm as confirm
from scripts import qwen4_fresh as fresh
from scripts import qwen4_full_metrics as metrics
from scripts.audit_qwen4_moe import MODEL, REVISION

SHARD = "en/c4-train.00512-of-01024.json.gz"
PREFIX_BYTES = 4 * 1024 * 1024
PREFIX_SHA = "2246cbbdc0669e53bffa29570688106a4345deccb130710ac56469865ec5e155"
FIRST, DOCUMENTS, WIDTH, SPAN = 1024, 128, 128, 13
RECORDS = "d2ea6f433d4646df7c83c8570058593bfb3dc69c299d996cc2f48c6d4896da89"
_HISTORY = "04f2993defd6ef60c1bf376356d78c286a7860dc76ba9a561ea502e8d60bdc15"
_HISTORY_FILE = (
    Path(__file__).resolve().parents[1] / "research/eval_suites/w4_prior_c4_rows_v1.json"
)


def _prefix(path, *, shard=SHARD, digest=PREFIX_SHA):
    if path.is_file() and not path.is_symlink():
        data = path.read_bytes()
    else:
        url = f"https://huggingface.co/datasets/allenai/c4/resolve/{fresh.C4_REVISION}/{shard}"
        headers = {"Range": f"bytes=0-{PREFIX_BYTES - 1}", "Accept-Encoding": "identity"}
        with urlopen(Request(url, headers=headers), timeout=90) as response:
            if response.status != 206:
                raise ValueError("C4 server did not honour the bounded request")
            data = response.read(PREFIX_BYTES + 1)
    if len(data) != PREFIX_BYTES or fresh._sha(data) != digest:
        raise ValueError("Wrong C4 shard prefix")
    fresh._write(path, data)
    # The byte range deliberately ends inside the gzip stream. Discard the
    # incomplete final JSONL row, without fetching the remainder of the shard.
    raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(data)
    return raw.split(b"\n")[:-1]


def _convert(tokens, before, after):
    text = before.decode(tokens, skip_special_tokens=True)
    return after.encode(text, add_special_tokens=False).ids


def prior_source_rows():
    """Validate the repository inventory even on a selectively uploaded worker."""
    if not _HISTORY_FILE.is_file():
        raise FileNotFoundError(
            "Include research/eval_suites/w4_prior_c4_rows_v1.json from the pinned "
            "RotQuant checkout on the evaluation host"
        )
    history = _HISTORY_FILE.read_bytes()
    if fresh._sha(history) != _HISTORY:
        raise ValueError("Unexpected prior C4 row inventory")
    return set(json.loads(history)["source_rows"])


def _archive(inputs, tokenizer):
    from tokenizers import Tokenizer

    with zipfile.ZipFile(inputs) as z:
        data, source = z.read("data.json"), z.read("qwen/tokenizer.json")
    target = Path(tokenizer).read_bytes()
    if (fresh._sha(data), fresh._sha(source), fresh._sha(target)) != (
        fresh.prep.DATA,
        fresh.prep.SOURCE_TOKENIZER,
        fresh.prep.TOKENIZER,
    ):
        raise ValueError("Unexpected C4 archive or tokenizer")
    before, after = Tokenizer.from_str(source.decode()), Tokenizer.from_str(target.decode())
    documents = json.loads(data)["documents"]
    new, old = fresh._records(documents, before, after)
    # Check full archived documents, including unused training and long-context
    # rows. The earlier 80 Qwen4 128-token rows must be exact prefixes of these.
    previous = {
        r["source_row"]: _convert(r["input_ids"], before, after)
        for r in chain.from_iterable(documents.values())
    }
    if any(previous[r["row"]][:WIDTH] != r["ids"] for r in new + old):
        raise ValueError("Inconsistent previous Qwen4 windows")
    excluded = set(previous) | prior_source_rows()
    return before, after, previous, excluded


def _spans(ids, n=SPAN):
    return {tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)}


def _eligible(item, before, after):
    tokens = before.encode(item["text"], add_special_tokens=False).ids
    if len(tokens) < 512:
        return None
    # Match qwen4_fresh's conversion from the archived Qwen3.5 512-token rows.
    converted = _convert(tokens[:512], before, after)
    return converted if len(converted) >= WIDTH else None


def _select(lines, before, after, previous, excluded, *, first=None, prior_urls=()):
    first = FIRST if first is None else first
    seen = set().union(*(_spans(ids) for ids in previous.values()))
    rejected = Counter()
    urls, selected = set(prior_urls), []
    for i, line in enumerate(lines[first:], first):
        item = json.loads(line)
        if i in excluded:
            rejected["previous_row_label"] += 1
            continue
        if item["url"] in urls:
            rejected["duplicate_url"] += 1
            continue
        ids = _eligible(item, before, after)
        if ids is None:
            rejected["short"] += 1
            continue
        spans = _spans(ids)
        if not seen.isdisjoint(spans):
            rejected["shared_span"] += 1
            continue
        urls.add(item["url"])
        seen.update(spans)
        selected.append({"row": i, "split": "test", "ids": ids[:WIDTH]})
        if len(selected) == DOCUMENTS:
            return selected, dict(rejected)
    raise ValueError("Insufficient eligible rows in the frozen C4 shard prefix")


def _shared(previous, rows):
    """Longest exact contiguous span touching a holdout prefix, including prior text."""
    for n in range(SPAN, 0, -1):
        seen = set().union(*(_spans(ids, n) for ids in previous.values()))
        for row in rows:
            spans = _spans(row["ids"], n)
            if not seen.isdisjoint(spans):
                return n
            seen.update(spans)
    return 0


def _validate(rows, *, first=None, digest=None):
    first = FIRST if first is None else first
    digest = RECORDS if digest is None else digest
    if (
        not isinstance(rows, list)
        or len(rows) != DOCUMENTS
        or not all(fresh._valid(r) and r["split"] == "test" for r in rows)
        or rows[0]["row"] < first
        or any(x["row"] >= y["row"] for x, y in pairwise(rows))
        or len({tuple(r["ids"]) for r in rows}) != DOCUMENTS
    ):
        raise ValueError("Expected 128 ordered, distinct 128-token test windows")
    if confirm._digest(rows) != digest:
        raise ValueError("Unexpected holdout digest")


def load(path):
    """Load the exact frozen JSON record list, in the prespecified order."""
    raw = Path(path).read_bytes()
    if fresh._sha(raw) != RECORDS:
        raise ValueError("Unexpected holdout file digest")
    rows = json.loads(raw)
    _validate(rows)
    return rows


def prepare(inputs, tokenizer, output):
    """Reproduce the held-out inputs. Never replace existing results."""
    from tokenizers import __version__

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    lines = _prefix(output / "shard-prefix.bin")
    before, after, previous, excluded = _archive(inputs, tokenizer)
    rows, rejected = _select(lines, before, after, previous, excluded)
    _validate(rows)
    longest = _shared(previous, rows)
    if longest >= SPAN:
        raise ValueError("Contiguous overlap with earlier or other holdout windows")
    provenance = {
        "model": MODEL,
        "revision": REVISION,
        "dataset": {
            "repo": "allenai/c4",
            "revision": fresh.C4_REVISION,
            "config": "en",
            "split": "train",
            "shard": SHARD,
            "prefix_bytes": PREFIX_BYTES,
            "prefix_sha256": PREFIX_SHA,
        },
        "method": "First 128 eligible documents from zero-based shard row 1024. Require "
        "512 original tokenizer IDs. Decode the first 512 skipping special tokens, "
        "re-encode with Qwen4 without special tokens, and keep the first 128. Reject "
        "previous numerical row labels, repeated URLs and any common 13-token span "
        "against archived documents or earlier selected rows before truncation to 128.",
        "scope": "Unseen by RotQuant compression and selection. Pretraining overlap is unknown.",
        "first_row_checked": FIRST,
        "last_row_checked": rows[-1]["row"],
        "rejected": rejected,
        "archive_data_sha256": fresh.prep.DATA,
        "prior_rows_sha256": _HISTORY,
        "prior_labels_checked": len(excluded),
        "archived_documents_checked": len(previous),
        "longest_shared_span_tokens": longest,
        "source_tokenizer_sha256": fresh.prep.SOURCE_TOKENIZER,
        "tokenizer_sha256": fresh.prep.TOKENIZER,
        "tokenizers_version": __version__,
        "records_sha256": RECORDS,
        "rows": [r["row"] for r in rows],
        "documents": DOCUMENTS,
        "tokens_per_document": WIDTH,
        "targets": DOCUMENTS * (WIDTH - 1),
        "comparison": "Mean paired next-token NLL difference, transformed to percent "
        "perplexity change vs original. Report strict <2% on the point estimate and "
        "separately on the upper endpoint of a paired two-sided 95% document bootstrap "
        "interval (2,000 draws, seed 17). No exclusions after scoring.",
    }
    fresh._write(output / "records.json", confirm._canonical(rows))
    fresh._write(
        output / "provenance.json",
        (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode(),
    )
    return provenance


def paired(original_nll, candidate_nll):
    """Use one pair per document for uncertainty and all targets for perplexity."""
    for t in (original_nll, candidate_nll):
        if t.device.type != "cpu" or t.dtype != torch.float32 or t.shape != (DOCUMENTS, WIDTH - 1):
            raise ValueError("Expected 128 by 127 FP32 CPU losses per model")
    result = metrics._paired(original_nll, candidate_nll)
    upper = result["paired_bootstrap"]["ppl_change_percent_ci95"][1]
    result.update(
        records_sha256=RECORDS,
        limit_percent=2.0,
        point_below_2_percent=result["ppl_change_percent"] < 2,
        upper_95_below_2_percent=upper < 2,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "tokenizer", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    report = prepare(**vars(parser.parse_args()))
    print("records.json", report["records_sha256"])
