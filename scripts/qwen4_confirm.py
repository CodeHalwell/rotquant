"""Confirm a frozen Qwen4 candidate on the 16 unused 128-token C4 test windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save, save_file

from scripts import prepare_qwen4_prefix as prep
from scripts.audit_qwen4_moe import MODEL, REVISION
from scripts.optimise_qwen4_full import _state
from scripts.optimise_qwen4_prefix import Original, Source, advance, protected, sha, write
from scripts.qwen4_full_context import finish
from scripts.qwen4_full_metrics import _drift, _paired, _score

ORIGINAL = "998dae341e42b90628f930cc06c58f117173e46c51a04bf5053a212f4a8a6d80"
EXTRA = "815e153fc692a476986631e95abd32e255e7163846f9487fde133321fdf1b466"
DOCS, WIDTH, LAYERS = 16, 128, 40


def _canonical(records):
    return json.dumps(records, sort_keys=True, separators=(",", ":")).encode()


def _digest(records):
    return hashlib.sha256(_canonical(records)).hexdigest()


def _validate(original, extra):
    prep.validate(original)
    if len(extra) != DOCS or any(r["split"] != "test" for r in extra):
        raise ValueError("Expected 16 additional test windows")
    combined = [*original, *extra]
    if len({r["row"] for r in combined}) != len(combined):
        raise ValueError("Overlapping C4 source rows")
    if len({tuple(r["ids"]) for r in combined}) != len(combined):
        raise ValueError("Overlapping token windows")
    if _digest(original) != ORIGINAL or _digest(extra) != EXTRA:
        raise ValueError("Unexpected C4 window digest")


def prepare(inputs, tokenizer, output):
    """Reproduce the original text conversion on the remainder of the pinned test split."""
    from tokenizers import Tokenizer

    original = prep.documents(inputs, Path(tokenizer))
    with zipfile.ZipFile(inputs) as archive:
        data = json.loads(archive.read("data.json"))
        before = Tokenizer.from_str(archive.read("qwen/tokenizer.json").decode())
    after = Tokenizer.from_file(str(tokenizer))
    extra = []
    for row in data["documents"]["test"][8:]:
        text = before.decode(row["input_ids"], skip_special_tokens=True)
        ids = after.encode(text, add_special_tokens=False).ids[:WIDTH]
        if row["domain"] != "c4" or len(ids) != WIDTH:
            raise ValueError("Expected 128-token C4 windows")
        extra.append({"row": row["source_row"], "split": "test", "ids": ids})
    _validate(original, extra)
    with Path(output).open("xb") as f:
        f.write(_canonical(extra))
    return extra


def _source(cache, records):
    """Use a private view so the calibration/test cache remains unchanged."""
    source = copy(Source(cache))
    _validate(source.records, records)
    meta = source.metadata
    if (
        source.layers != LAYERS
        or meta["tokenizer"] != prep.TOKENIZER
        or meta["source_data"] != prep.DATA
    ):
        raise ValueError("Unexpected source model or dataset")
    inventory = meta["inventory"]
    prefix = prep.PREFIX + "1."
    buffers = {
        name.removeprefix(prefix): prep.tensor(source.root, desc)
        for name, desc in inventory.items()
        if name.startswith(prefix + "ple.") and desc["dtype"] == "I64"
    }
    docs = [r["ids"] for r in records]
    rows = torch.tensor(docs).unique(sorted=True)
    ids = prep.ple_rows(source.config, 1, buffers, docs)
    source.records = records
    source.rows = {
        "ids": rows,
        "embeddings": prep.tensor(source.root, inventory[prep.EMBED])[rows],
        "ple_row_ids": ids,
        "ple_row_weights": prep._rows(source.root, inventory, ids),
    }
    return source


def _verify_table(source):
    # _rows performs sparse reads. Verify all the corresponding files in
    # parallel with decoder execution, before writing any teacher output.
    inventory = source.metadata["inventory"]
    for i in (source.rows["ple_row_ids"] // 1250028).unique().tolist():
        spec = inventory[f"{prep.PREFIX}1.{prep.TABLE}{i}.weight"]
        prep._check(prep._file(source.root, spec), spec, spec["sha256"])


def _losses(source, hidden, docs):
    # Transfer the untied vocabulary head once for all 16 independent documents.
    tail = _state(source.root, source.metadata["inventory"], final=True)
    device = docs[0].device
    state = {name: value.to(device, torch.float32) for name, value in tail}
    losses = []
    for h, doc in zip(hidden, docs, strict=True):
        logits = finish(source.config, state, h, device=device)
        losses.append(F.cross_entropy(logits[:-1], doc[1:], reduction="none").cpu())
        del logits
    return torch.stack(losses)


def _stream(source):
    docs, hidden = source.inputs("test")
    ids, scores = [], []
    start = time.monotonic()
    for i in range(LAYERS):
        layer, mlp = source.load(i)
        hidden, trace = advance(layer, docs, hidden, *protected(mlp), Original(mlp))
        ids.append(trace[1].cpu())
        scores.append(trace[2].cpu())
        del layer, mlp, trace
        if i == 0 or (i + 1) % 4 == 0:
            print("teacher layer", i + 1, "seconds", round(time.monotonic() - start, 2), flush=True)
    return {
        "ids": torch.stack(ids),
        "scores": torch.stack(scores),
        "input_ids": torch.stack(docs).cpu(),
        "nll": _losses(source, hidden, docs),
    }


def _check_tensors(tensors, records):
    if _digest(records) != EXTRA:
        raise ValueError("Unexpected confirmation windows")
    routes = (LAYERS, DOCS * WIDTH, 8)
    expected = {
        "input_ids": ((DOCS, WIDTH), torch.long),
        "ids": (routes, torch.long),
        "scores": (routes, torch.float32),
        "nll": ((DOCS, WIDTH - 1), torch.float32),
    }
    for k, (shape, dtype) in expected.items():
        t = tensors[k]
        if t.shape != shape or t.dtype != dtype or not torch.isfinite(t).all():
            raise ValueError(f"Invalid teacher tensor {k}")
    if not torch.equal(tensors["input_ids"], torch.tensor([r["ids"] for r in records])):
        raise ValueError("Teacher and confirmation windows differ")
    if (tensors["nll"] < 0).any() or tensors["ids"].min() < 0 or tensors["ids"].max() >= 256:
        raise ValueError("Invalid teacher loss or expert choice")


@torch.inference_mode()
def teacher(cache, records, output):
    """Stream the original model once and save teacher routes and next-token losses."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    extra = json.loads(Path(records).read_bytes())
    source = _source(cache, extra)
    with ThreadPoolExecutor(max_workers=1) as pool, torch.autocast("cuda", enabled=False):
        verification = pool.submit(_verify_table, source)
        values = _stream(source)
        verification.result()
    _check_tensors(values, extra)
    metadata = {
        "revision": REVISION,
        "source_sha256": source.digest,
        "original_sha256": ORIGINAL,
        "records": _canonical(extra).decode(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(save(values, metadata=metadata))
    result = {
        "sha256": sha(output),
        "source_sha256": source.digest,
        "records_sha256": EXTRA,
        "targets": values["nll"].numel(),
        "ppl": math.exp(values["nll"].double().mean().item()),
    }
    print("teacher", result, flush=True)
    return result


def _read_teacher(path):
    with safe_open(path, framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if meta.get("revision") != REVISION or meta.get("original_sha256") != ORIGINAL:
            raise ValueError("Unexpected teacher source")
        records = json.loads(meta["records"])
        tensors = {k: handle.get_tensor(k) for k in ("input_ids", "ids", "scores", "nll")}
    _check_tensors(tensors, records)
    return tensors, records, meta["source_sha256"]


@torch.inference_mode()
def score(model, branches, teacher_path, output):
    """Score the fixed candidate and persist the paired document and router comparison."""
    output, teacher_path = Path(output), Path(teacher_path)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if getattr(model, "training", False):
        raise ValueError("Expected a frozen evaluation model")
    baseline, records, source_digest = _read_teacher(teacher_path)
    device = torch.device(branches[0].device)
    docs = list(baseline["input_ids"].to(device))
    with torch.autocast(device.type, enabled=False):
        trial, _ = _score(model, docs, branches)
    quality = _paired(baseline["nll"], trial["nll"])
    drift = _drift(baseline, trial)
    output.mkdir(parents=True)
    path = output / "routes.safetensors"
    save_file(
        {
            **trial,
            "input_ids": baseline["input_ids"],
            **{"teacher_" + k: baseline[k] for k in ("ids", "scores", "nll")},
        },
        path,
    )
    report = {
        "model": MODEL,
        "revision": REVISION,
        "source_sha256": source_digest,
        "records_sha256": EXTRA,
        "teacher_sha256": sha(teacher_path),
        "routes_sha256": sha(path),
        "rows": [r["row"] for r in records],
        "held_out_tokens": DOCS * WIDTH,
        "quality": quality,
        "routing": drift,
    }
    print("confirmation", write(output / "quality.json", report), quality, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    for name, keys in (("prepare", ("inputs", "tokenizer")), ("teacher", ("cache", "records"))):
        command = commands.add_parser(name)
        for key in (*keys, "output"):
            command.add_argument("--" + key, type=Path, required=True)
    options = vars(parser.parse_args())
    {"prepare": prepare, "teacher": teacher}[options.pop("task")](**options)
