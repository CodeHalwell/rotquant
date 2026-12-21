"""Measure the published 12 GB hybrid separately from the direct study.

The reference implementation decodes the published GGUF and its n-gram
table. Save just the routed states for reserved development documents and
compute comparison metrics only after a direct export has been frozen.
"""

import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_chat as releases
from scripts import qwen4_gain_compare as paired
from scripts import qwen4_hybrid_teacher as hybrid
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_check as check
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_search as search
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr

PIN = releases.RELEASES["12gb"].manifest


def _source(cache, model, tokens):
    lib = Path(mixed.iq._library()._name)
    rows = [{"ids": v} for v in tokens.tolist()]
    src = hybrid.HybridSource(cache, model, PIN, lib, rows)
    if tr._bytes(model) != mixed.CAP or src.mode != "confidence-v1":
        raise ValueError("Expected published 12 GB hybrid")
    return src


@torch.inference_mode()
def capture(cache, model, records, output):
    tokens = replay.documents(records)[search.N :]
    src = _source(cache, model, tokens)
    rows = src.rows
    indices = torch.searchsorted(rows["ids"], tokens)
    if not torch.equal(rows["ids"][indices], tokens):
        raise ValueError("Missing embedding row")
    output.mkdir(parents=True)
    hidden, routes = paired._run(
        tokens,
        src.config,
        rows["embeddings"][indices],
        lambda i: src.block(i, device="cpu"),
        "Published 12GB",
    )
    trace.check_hidden(hidden, len(tokens))
    pin = trace.store(output, "hybrid", {"hidden": hidden, "routes": routes})
    return trace.write(
        output / "receipt.json",
        {
            "format": "qwen4-published-hybrid-control-v1",
            "source": tr.SOURCE,
            "manifest_sha256": PIN,
            "artifact_bytes": mixed.CAP,
            "records": mixed.stream.RECORDS,
            "start": search.N,
            "documents": len(tokens),
            "hidden_sha256": pin,
            "library_sha256": tr.sha(Path(mixed.iq._library()._name)),
            "revision": mixed.iq.REVISION,
            "split": "development",
        },
    )


def paired_change(candidate, control):
    values = torch.tensor([candidate, control], dtype=torch.float64)
    if values.shape != (2, 64 - search.N) or not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected aligned 16-document losses")
    delta = values[0] - values[1]
    effect = paired.study._effect(delta)
    return {
        "change_percent": 100 * math.expm1(effect["mean"]),
        "ci95": [100 * math.expm1(x) for x in effect["ci95"]],
        "wins": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
    }


@torch.inference_mode()
def compare(cache, model, records, output, *, run, hybrid_pin, summary_pin):
    """Score the published head and its raw output on the very same BF16 rows."""
    receipt = output / "receipt.json"
    if tr.sha(receipt) != hybrid_pin or tr.sha(run / "summary.json") != summary_pin:
        raise ValueError("Changed control or direct study")
    info = tr._read(receipt)
    summary = tr._read(run / "summary.json")
    path = run / "check/comparison.json"
    rows = output / "hybrid.safetensors"
    if (
        info["manifest_sha256"] != PIN
        or info["artifact_bytes"] != mixed.CAP
        or info["source"] != tr.SOURCE
        or info["records"] != mixed.stream.RECORDS
        or info["start"] != search.N
        or info["documents"] != 64 - search.N
        or info["split"] != "development"
        or tr.sha(rows) != info["hidden_sha256"]
        or info["library_sha256"] != tr.sha(Path(mixed.iq._library()._name))
        or tr.sha(path) != summary["comparison_sha256"]
    ):
        raise ValueError("Inconsistent hybrid comparison")
    direct = tr._read(path)
    if any(info[k] != direct[k] for k in ("source", "records", "start", "documents", "split")):
        raise ValueError("Window mismatch")
    ref = replay.validate_payloads(run, run / "replay", summary["replay_sha256"])
    data = load_file(rows)
    tokens = replay.documents(records)[search.N :]
    src = _source(cache, model, tokens)
    head, bias = src.final(device="cpu")
    teacher = run / "traces/reference.safetensors"
    states = {
        "bf16": check._slice(teacher, "hidden", False),
        "parent": data["hidden"],
        "candidate": data["hidden"],
    }
    routes = {
        "bf16": check._slice(teacher, "routes", True),
        "parent": data["routes"],
        "candidate": data["routes"],
    }
    scores = check._score(
        src.config,
        check.teacher_head(cache),
        head,
        states,
        tokens,
        1.0,
        parent_transform=lambda z: hybrid.output_logits(z, bias, src.mode),
    )
    metrics = paired._metrics(scores, routes, documents=len(tokens))
    if metrics["arms"]["bf16"] != direct["arms"]["bf16"]:
        raise ValueError("Teacher mismatch")
    target = direct["arms"]["candidate"]["per_document_nll"]
    return trace.write(
        output / "comparison.json",
        {
            **info,
            "summary_sha256": summary_pin,
            "hybrid_receipt_sha256": hybrid_pin,
            "reference_sha256": ref["reference_sha256"],
            "quality_passed": None,
            "promoted": False,
            "published": metrics["arms"]["parent"],
            "unadjusted_logits": metrics["arms"]["candidate"],
            "published_vs_bf16": metrics["parent_vs_bf16"],
            "unadjusted_vs_bf16": metrics["candidate_vs_bf16"],
            "direct_vs_published": paired_change(
                target, metrics["arms"]["parent"]["per_document_nll"]
            ),
            "direct_vs_unadjusted": paired_change(
                target, metrics["arms"]["candidate"]["per_document_nll"]
            ),
            "paired_document_bootstrap": metrics["paired_document_bootstrap"],
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "model", "records", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--hybrid-pin")
    cli.add_argument("--summary-pin")
    args = vars(cli.parse_args())
    optional = ("run", "hybrid_pin", "summary_pin")
    if all(args[k] for k in optional):
        print(compare(**args))
    elif any(args[k] is not None for k in optional):
        cli.error("Supply --run, --hybrid-pin and --summary-pin together for comparison")
    else:
        print(capture(**{k: v for k, v in args.items() if k not in optional}))
