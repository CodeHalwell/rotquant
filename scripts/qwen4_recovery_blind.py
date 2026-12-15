"""Freeze new Qwen4 C4 windows after excluding earlier splits and frequency training.

prepare --inputs ZIP --tokenizer JSON --previous HOLDOUT_ROOT --held RECOVERY_ROOT
        [--extra EXTRA_ROOT] --output NEW_ROOT
teacher --cache DIR --records NEW_ROOT --output DIR
score, lock and compare accept the same arguments as scripts.qwen4_recovery_eval.
compare-replay compares the two streamed T4 passes using a frozen native lock.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import qwen4_recovery_data as original
from scripts import qwen4_recovery_extra as extra

FIRST = {"dev": 5120, "final": 7145}
DOCUMENTS = {"dev": 64, "final": 512}
RECORDS = {
    "dev": "5d1fe4337290480ce2ce42b214b0fd4d0c4e40200b82e31deb5e6d809822d588",
    "final": "845da8b7eaf842b3c80627ea401f6a19f01c6c86e123548537ca2327d79a79b1",
}
TRAIN = {
    "documents": 9558,
    "tokens": 4460494,
    "token_ids_u32_sha256": "68c74fa237bf6908115a0a3520b20e6eba5bb311f4144e71cde62f6674da36d7",
    "document_lengths_u32_sha256": "3f56e189993bdd264b8822375678fa864802f27cef047edbc5b7d8b2f8c0afc0",
}


def _data():
    data = extra._data()
    data.FIRST = FIRST.copy()
    data.DOCUMENTS = DOCUMENTS.copy()
    data.RECORDS = RECORDS.copy()
    return data


def _history(inputs, tokenizer, previous, held, extra_root):
    state = extra._history(inputs, tokenizer, previous, held)
    earlier = extra._data()
    for split in earlier.DOCUMENTS:
        rows, _ = earlier._select(split, earlier._prefix(held, split), *state)
        earlier._validate(rows, split)
        if extra_root is not None and rows != earlier.load(
            extra_root / split / "records.json", split
        ):
            raise ValueError("Earlier extra windows changed")
    return state


def _spans(ids, width=original.base.SPAN):
    # Exact byte keys bound memory for 4.3 million spans. Never cross a document.
    raw = np.asarray(ids, dtype="<u4").tobytes()
    size = width * 4
    return (raw[i : i + size] for i in range(0, len(raw) - size + 1, 4))


def _training(held, tokenizer):
    from scripts.qwen4_ten_frequency import encode

    lines = original._prefix(held, "train")
    raw = (held / "train" / "shard-prefix.bin").read_bytes()
    ids, lengths, _ = encode(raw, tokenizer)
    if (
        len(lines) != TRAIN["documents"]
        or len(lengths) != len(lines)
        or len(ids) != TRAIN["tokens"]
        or hashlib.sha256(ids).hexdigest() != TRAIN["token_ids_u32_sha256"]
        or hashlib.sha256(lengths).hexdigest() != TRAIN["document_lengths_u32_sha256"]
    ):
        raise ValueError("Training-frequency documents or tokenizer changed")
    docs = np.split(ids, np.cumsum(lengths, dtype=np.int64)[:-1])
    urls = {json.loads(line)["url"] for line in lines}
    return docs, urls, {span for doc in docs for span in _spans(doc)}


def _longest(docs, rows):
    """Audit the actual scored prefixes against all training text in a second pass."""
    for width in range(original.base.SPAN, 0, -1):
        spans = {span for row in rows for span in _spans(row["ids"], width)}
        if any(not spans.isdisjoint(_spans(doc, width)) for doc in docs):
            return width
    return 0


def _select(split, lines, state, train_urls, train_spans, *, first=None):
    before, after, history, excluded, urls = state
    seen = {span for ids in history.values() for span in _spans(ids)}
    selected, rejected = [], Counter()
    for row in range(FIRST[split] if first is None else first, len(lines)):
        if row in excluded:
            rejected["previous_row_label"] += 1
            continue
        item = json.loads(lines[row])
        if item["url"] in urls:
            rejected["duplicate_url"] += 1
            continue
        if item["url"] in train_urls:
            rejected["training_url"] += 1
            continue
        ids = original.base._eligible(item, before, after)
        if ids is None:
            rejected["short"] += 1
            continue
        spans = set(_spans(ids))
        if not seen.isdisjoint(spans):
            rejected["shared_span"] += 1
            continue
        if not train_spans.isdisjoint(spans):
            rejected["training_span"] += 1
            continue
        history[row] = ids
        seen.update(spans)
        excluded.add(row)
        urls.add(item["url"])
        selected.append({"row": row, "split": original.LABELS[split], "ids": ids[: original.WIDTH]})
        if len(selected) == DOCUMENTS[split]:
            return selected, dict(rejected)
    raise ValueError(f"Not enough eligible {split} windows")


def prepare(inputs, tokenizer, previous, held, output, extra_root=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    data = _data()
    state = _history(inputs, tokenizer, previous, held, extra_root)
    _, after, history, excluded, urls = state
    docs, train_urls, train_spans = _training(held, after)
    exclusions = {
        "previous_recovery_sha256": original.RECORDS,
        "previous_extra_sha256": extra.RECORDS,
        "frequency_training": {
            **TRAIN,
            "prefix_sha256": original.PREFIX_SHA["train"],
            "shard": original._shard("train"),
            "distinct_spans": len(train_spans),
            "distinct_urls": len(train_urls),
        },
    }
    batches = {}
    for split in DOCUMENTS:
        prior = history.copy()
        counts = len(history), len(excluded), len(urls)
        url_count = len(urls | train_urls)
        rows, rejected = _select(split, data._prefix(held, split), state, train_urls, train_spans)
        data._validate(rows, split)
        training_match = _longest(docs, rows)
        longest = max(training_match, data.base._shared(prior, rows))
        if longest >= data.base.SPAN:
            raise ValueError("Found a shared span in a selected window")
        report = data._report(split, rows, rejected, counts, longest)
        report.update(exclusions)
        report["distinct_prior_and_training_urls"] = url_count
        report["longest_frequency_span_tokens"] = training_match
        report["method"] += (
            " Reproduce the earlier recovery and extra windows first. Also reject URLs or "
            "13-token spans matching any complete, directly tokenized frequency-training "
            "document. Check all converted IDs before keeping 128."
        )
        batches[split] = rows, report
    output.mkdir(parents=True)
    reports = {}
    for split, (rows, report) in batches.items():
        folder = output / split
        folder.mkdir()
        data.base.fresh._write(folder / "records.json", data.base.confirm._canonical(rows))
        reports[split] = data._freeze(folder / "provenance.json", report)
        print(split, len(rows), RECORDS[split], report["rejected"], flush=True)
    return data._freeze(
        output / "seal.json",
        {
            **exclusions,
            "records_sha256": RECORDS,
            "provenance_sha256": reports,
            "documents": DOCUMENTS,
            "final_targets": DOCUMENTS["final"] * (data.WIDTH - 1),
            "protocol": "Select on development only. Lock one checkpoint before final scoring. "
            "Compare all paired targets against BF16 with a 2,000-draw document bootstrap, seed 17.",
        },
    )


def _runtime(action):
    teacher = extra._private("teacher")
    teacher.data = _data()
    if action == "teacher":
        return teacher
    engine = extra._private("eval")
    engine.data = teacher.data
    engine.save_scores = teacher.save_scores
    return engine


def compare_replay(
    records,
    original,
    candidate,
    selection,
    output,
    original_sha256,
    candidate_sha256,
    selection_sha256,
    split="final",
):
    """Compare the exact selected weights against the source under one Torch runtime."""
    from scripts import qwen4_hybrid_teacher as replay

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    ev = _runtime("compare")
    ids = ev._inputs(records, split)
    a, teacher = ev._read(original, split, "original", ids, original_sha256)
    b, student = ev._read_scores(candidate, split, "candidate", ids, candidate_sha256)
    dev = replay._selection(
        selection,
        selection_sha256,
        ev.data,
        student["manifest_sha256"],
        student["body_sha256"],
        student["artifact_bytes"],
    )
    if (
        student["kind"] != "hybrid-teacher"
        or student["native_selection_sha256"] != selection_sha256
        or student["native_development_receipt"] != dev
        or student["arithmetic"] != "GGUF weights decoded to FP32, streamed Torch teacher forward"
        or teacher["arithmetic"] != "BF16 source, FP32 streamed forward and cross entropy"
        or any(student[k] != teacher[k] for k in ("source_sha256", "torch", "device"))
    ):
        raise ValueError("Mismatched replay model, development lock or teacher runtime")
    replay.bb._valid(student["ggml_sha256"])
    report = ev.metrics._paired(a, b)
    report.update(
        point_below_2_percent=report["ppl_change_percent"] < 2,
        upper_95_below_2_percent=report["paired_bootstrap"]["ppl_change_percent_ci95"][1] < 2,
    )
    return ev.write(output, {"original": teacher, "candidate": student, "quality": report})


def main():
    if sys.argv[1:2] and sys.argv[1] in ("score", "lock", "compare"):
        _runtime(sys.argv[1]).main()
        return
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    for action, names in (
        ("prepare", ("inputs", "tokenizer", "previous", "held", "output")),
        ("teacher", ("cache", "records", "output")),
        ("compare-replay", ("records", "original", "candidate", "selection", "output")),
    ):
        sub = modes.add_parser(action)
        for name in names:
            sub.add_argument("--" + name, type=Path, required=True)
        if action == "prepare":
            sub.add_argument("--extra", dest="extra_root", type=Path)
        elif action == "compare-replay":
            sub.add_argument("--split", choices=("dev", "final"), default="final")
            for name in ("original", "candidate", "selection"):
                sub.add_argument("--" + name + "-sha256", required=True)
    args = vars(cli.parse_args())
    action = args.pop("action")
    if action == "prepare":
        print("seal.json", prepare(**args))
    elif action == "compare-replay":
        print("comparison", compare_replay(**args))
    else:
        _runtime("teacher").score(**args)


if __name__ == "__main__":
    main()
