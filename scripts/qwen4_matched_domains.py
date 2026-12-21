"""Cross-domain development replay, independent of C4 search and selection.

Use the same prefix length on each authored text. This is language modelling
on short passages. No completions are generated or judged here.
"""

import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_gain_compare as paired
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_check as check
from scripts import qwen4_matched_hybrid as hybrid
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr

SUITE = (
    Path(__file__).resolve().parents[1] / "research/eval_suites/qwen35_diverse_development_v1.json"
)
SUITE_PIN = "3e0cc423084e0ea793be89aa32e78f1a57797ab7a3a2d239dfdf5e427539323a"
DOMAINS = ("agentic", "code", "math", "multilingual", "long_document")
LENGTH = 90


def inputs(cache):
    from tokenizers import Tokenizer

    if tr.sha(cache / "sources.json") != tr.SOURCE or tr.sha(SUITE) != SUITE_PIN:
        raise ValueError("Expected pinned Qwen4 source and development passages")
    tokenizer = cache / "tokenizer.json"
    if tr.sha(tokenizer) != tr.prep.TOKENIZER:
        raise ValueError("Expected original Qwen4 tokenizer")
    items = tr._read(SUITE)["prompts"]
    groups = [item["domain"] for item in items]
    tok = Tokenizer.from_file(str(tokenizer))
    ids = [tok.encode(item["text"], add_special_tokens=False).ids[:LENGTH] for item in items]
    if (
        Counter(groups) != dict.fromkeys(DOMAINS, 5)
        or any(len(row) != LENGTH for row in ids)
        or len(set(map(tuple, ids))) != 25
    ):
        raise ValueError("Expected 25 distinct unpadded passages")
    tokens = torch.tensor(ids)
    return (
        tokens,
        groups,
        {
            "suite_sha256": SUITE_PIN,
            "source": tr.SOURCE,
            "tokenizer_sha256": tr.prep.TOKENIZER,
            "tokens_sha256": hashlib.sha256(tokens.numpy().astype("<i8").tobytes()).hexdigest(),
            "split": "development",
            "domains": groups,
            "window_length": LENGTH,
            "documents": len(items),
            "scored_tokens": (LENGTH - 1) * len(items),
            "hybrid_manifest_sha256": hybrid.PIN,
        },
    )


class _Teacher(mixed.rec.Originals):
    def __init__(self, cache, tokens):
        self.root = cache
        self.wait = False
        self.metadata = tr._read(cache / "sources.json")
        self.config = self.metadata["config"]
        self.inventory = self.metadata["inventory"]
        ids = mixed.stream._row_ids(cache, self.metadata, tokens.tolist())
        rows = tr.prep._rows(cache, self.inventory, ids, verify=True)
        self.table = {"ple_row_ids": ids, "ple_row_weights": rows}


def _validate(tensors):
    h, ids = tensors["hidden"], tensors["routes"]
    if (
        set(tensors) != {"hidden", "routes"}
        or h.shape != (25, LENGTH, trace.HIDDEN * trace.STREAMS)
        or h.dtype != torch.float32
        or not torch.isfinite(h).all()
        or ids.shape != (40, 25 * LENGTH, 8)
    ):
        raise ValueError("Invalid transfer trajectory")
    for layer in ids:
        trace.check_routes(layer, 25 * LENGTH)


@torch.inference_mode()
def capture(cache, output, *, model=None):
    tokens, _, meta = inputs(cache)
    role = "bf16" if model is None else "hybrid"
    output.mkdir(parents=True, exist_ok=True)
    trace.write(output / (role + "-inputs.json"), meta)
    if model is None:
        source = _Teacher(cache, tokens)
        first = source.tensor(tr.prep.EMBED)[tokens]
        block = source.block
    else:
        source = hybrid._source(cache, model, tokens)
        rows = source.rows
        index = torch.searchsorted(rows["ids"], tokens)
        if not torch.equal(rows["ids"][index], tokens):
            raise ValueError("Missing embedding row")
        first = rows["embeddings"][index]

        def block(i):
            return source.block(i, device="cpu")

    hidden, routes = paired._run(tokens, source.config, first, block, role)
    tensors = {"hidden": hidden, "routes": routes}
    _validate(tensors)
    return trace.write(
        output / (role + ".json"),
        {
            **meta,
            "role": role,
            "payload_sha256": trace.store(output, role, tensors),
        },
    )


def _read(output, role, pin, meta):
    path = output / (role + ".json")
    payload = output / (role + ".safetensors")
    if (
        tr.sha(path) != pin
        or payload.is_symlink()
        or tr._read(path) != {**meta, "role": role, "payload_sha256": tr.sha(payload)}
    ):
        raise ValueError("Invalid domain reference")
    data = load_file(payload)
    _validate(data)
    return data


def _breakdown(metrics, domains):
    out = {}
    for group in DOMAINS:
        idx = [i for i, v in enumerate(domains) if v == group]
        if len(idx) != 5:
            raise ValueError("Unbalanced domain")

        def mean(key, field, idx=idx):
            row = metrics["arms"][key]["per_document_" + field]
            return math.fsum(row[i] for i in idx) / len(idx)

        losses = {k: mean(k, "nll") for k in metrics["arms"]}
        out[group] = {
            k: {
                "ppl": math.exp(loss),
                "vs_bf16_percent": 100 * math.expm1(loss - losses["bf16"]),
                "teacher_kl": mean(k, "teacher_kl"),
                "top1_agreement": mean(k, "top1_agreement"),
            }
            for k, loss in losses.items()
        }
    return out


@torch.inference_mode()
def compare(cache, model, output, *, run, bf16_pin, hybrid_pin, summary_pin):
    if tr.sha(run / "summary.json") != summary_pin:
        raise ValueError("Invalid study pin")
    summary = tr._read(run / "summary.json")
    folder = run / "study"
    sealed, _ = check.check_export(folder, summary["export_sha256"])
    if (
        sealed["manifest_sha256"] != summary["frozen_sha256"]
        or sealed["artifact_bytes"] != summary["artifact_bytes"]
    ):
        raise ValueError("Study and export differ")
    tokens, domains, meta = inputs(cache)
    ref = _read(output, "bf16", bf16_pin, meta)
    published = _read(output, "hybrid", hybrid_pin, meta)
    direct, m, profile, gains, overlay = runtime.load(folder / "frozen", summary["frozen_sha256"])
    hidden, ids, head = runtime.forward(
        direct, m, tokens, gains, profile=profile, overlay=overlay, threads=summary["threads"]
    )
    src = hybrid._source(cache, model, tokens)
    parent_head, bias = src.final(device="cpu")
    states = {"bf16": ref["hidden"], "parent": published["hidden"], "candidate": hidden}
    routes = {"bf16": ref["routes"], "parent": published["routes"], "candidate": ids}
    scores = check._score(
        m["config"],
        check.teacher_head(cache),
        head,
        states,
        tokens,
        profile[-1],
        parent_head=parent_head,
        parent_transform=lambda z: hybrid.hybrid.output_logits(z, bias, src.mode),
    )
    metrics = paired._metrics(scores, routes, documents=len(tokens), window_length=LENGTH)
    return trace.write(
        output / "comparison.json",
        {
            "format": "qwen4-matched-domains-v1",
            **meta,
            "bf16_receipt_sha256": bf16_pin,
            "hybrid_receipt_sha256": hybrid_pin,
            "study_sha256": summary_pin,
            "frozen_sha256": sealed["manifest_sha256"],
            "parent": "published-12gb",
            "candidate": "direct",
            "by_domain": _breakdown(metrics, domains),
            **metrics,
            "promoted": False,
            "quality_passed": None,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--bf16-pin")
    cli.add_argument("--hybrid-pin")
    cli.add_argument("--summary-pin")
    args = vars(cli.parse_args())
    optional = ("run", "bf16_pin", "hybrid_pin", "summary_pin")
    if all(args[k] for k in optional) and args["model"]:
        print(compare(**args))
    elif any(args[k] is not None for k in optional):
        cli.error("Supply --model, --run, --bf16-pin, --hybrid-pin and --summary-pin together")
    else:
        print(capture(**{k: v for k, v in args.items() if k not in optional}))
