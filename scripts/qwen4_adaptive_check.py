"""Compare two frozen direct IQ packages on previously used development passages.

Replay each model with its own routing, vocabulary head and final logit scale.
The BF16 states and routes are pinned to the original matched experiment. No
model selection, confirmation data or release decision enters this comparison.
"""

import argparse
import math
import re
import time
from pathlib import Path

import torch

from rotquant.eval.statistics import bootstrap_mean_interval
from scripts import qwen4_gain_compare as paired
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_check as check
from scripts import qwen4_matched_domains as domains
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr

PARENT = "fe47d63e5bf6f0f527dca5b0e77df740fcbaabd38c1769150c7c7c27880be17c"
C4_RECEIPT = "fa29d37b91c3becb2b8d5bdf0e3ca0c8df927416ee8e00ef1c75f9809ae13b47"
C4_STATES = "546517f5721808f4a7acb6c307fe0e8d036eacee91f22f448e4fa9da6ca9056b"
DOMAIN_RECEIPT = "111d47533adbf1e03e5ea95c6f06356b57149f7134976709c4dbaa798d17fd16"
DOMAIN_STATES = "f6f543a0f83639eb71e34f3dfb1f9380e0d7135d8e3f6a0e16d73b737adaddac"
START = 32


def _pin(path, expected):
    if path.is_symlink() or not path.is_file() or tr.sha(path) != expected:
        raise ValueError(f"Invalid direct comparison input: {path}")


def _references(parent, cache, records):
    """Pair the previous cached teacher with the exact original document order."""
    tokens = replay.documents(records)[START:]
    folder = parent / "traces"
    _pin(folder / "receipt.json", C4_RECEIPT)
    src = tr._read(folder / "receipt.json")
    if src["config"] != trace.config() or src["files"]["reference"] != C4_STATES:
        raise ValueError("Unexpected C4 teacher split or trajectory")
    cached = trace.load_reference(folder, C4_STATES)
    reference = {
        "hidden": cached["hidden"][START:],
        "routes": cached["routes"][:, START * 128 :],
    }
    docs, groups, meta = domains.inputs(cache)
    folder = parent / "domains"
    _pin(folder / "bf16.json", DOMAIN_RECEIPT)
    if tr._read(folder / "bf16.json")["payload_sha256"] != DOMAIN_STATES:
        raise ValueError("Unexpected domain teacher trajectory")
    passages = domains._read(folder, "bf16", DOMAIN_RECEIPT, meta)
    if tokens.shape != (32, 128) or docs.shape != (25, 90) or groups != meta["domains"]:
        raise ValueError("Mismatched development windows")
    return {
        "c4": (
            tokens,
            reference,
            {
                "windows": [START, 64],
                "records": mixed.stream.RECORDS,
                "bf16_receipt_sha256": C4_RECEIPT,
                "bf16_states_sha256": C4_STATES,
            },
        ),
        "domains": (
            docs,
            passages,
            {
                "suite_sha256": meta["suite_sha256"],
                "tokens_sha256": meta["tokens_sha256"],
                "domains": groups,
                "bf16_receipt_sha256": DOMAIN_RECEIPT,
                "bf16_states_sha256": DOMAIN_STATES,
            },
        ),
    }


def _model(root, pin, config):
    frozen = root / "study/frozen"
    _pin(frozen / "manifest.json", pin)
    loaded = runtime.load(frozen, pin)
    model, manifest, profile, _, _ = loaded
    size = tr._bytes(frozen)
    if (
        model != frozen / "model"
        or manifest["config"] != config
        or manifest["source"] != tr.SOURCE
        or not 0 < size <= mixed.CAP
    ):
        raise ValueError("Inconsistent direct package source, configuration or size")
    return loaded, {"manifest_sha256": pin, "artifact_bytes": size, "profile": profile}


def _metrics(scores, routes, count, length):
    result = paired._metrics(scores, routes, documents=count, window_length=length)
    settings = result["paired_document_bootstrap"]
    for name, baseline in (("parent", "bf16"), ("candidate", "bf16"), ("candidate", "parent")):
        values = result[name + "_vs_" + baseline]
        delta = [a[0] - b[0] for a, b in zip(scores[name], scores[baseline], strict=True)]
        # A central 90% percentile interval ends at the one-sided 95th percentile.
        _, upper = bootstrap_mean_interval(
            delta, confidence=0.90, seed=settings["seed"], draws=settings["draws"]
        )
        values["one_sided_upper_95_percent"] = 100 * math.expm1(upper)
        values["losses"] = count - values["wins"] - values["ties"]
    return result


def _suite(cache, packages, tokens, reference, meta, threads):
    states, routes, heads, scales = (
        {"bf16": reference["hidden"]},
        {"bf16": reference["routes"]},
        {},
        {},
    )
    for name in ("parent", "candidate"):
        model, manifest, profile, gains, overlay = packages[name]
        config = manifest["config"]
        print("Replaying", name, len(tokens), tokens.shape[1], flush=True)
        hidden, ids, head = runtime.forward(
            model, manifest, tokens, gains, profile=profile, overlay=overlay, threads=threads
        )
        if (
            hidden.shape != states["bf16"].shape
            or hidden.dtype != torch.float32
            or not all(torch.isfinite(v) for v in torch.aminmax(hidden))
            or ids.shape != routes["bf16"].shape
        ):
            raise ValueError("Incomplete or non-finite direct trajectory")
        states[name], routes[name], heads[name], scales[name] = hidden, ids, head, profile[-1]
    # _score applies scale to the candidate only. Apply the parent's independent
    # multiplier to its own head exactly once, before computing KL, top-1 and NLL.
    scores = check._score(
        config,
        check.teacher_head(cache),
        heads["candidate"],
        states,
        tokens,
        scales["candidate"],
        parent_head=heads["parent"],
        parent_transform=lambda logits: logits * scales["parent"],
    )
    count, length = tokens.shape
    metrics = _metrics(scores, routes, count, length)
    if "domains" in meta:
        metrics["by_domain"] = domains._breakdown(metrics, meta["domains"])
    return {
        **meta,
        "documents": count,
        "window_length": length,
        "scored_tokens": count * (length - 1),
        **metrics,
    }


@torch.inference_mode()
def compare(run, manifest_pin, parent, cache, records, output, *, threads=4):
    """Write an exclusive comparison receipt. Neither package is modified."""
    run, parent, cache, records, output = map(Path, (run, parent, cache, records, output))
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Expected 1 to 64 codec threads")
    if (
        not isinstance(manifest_pin, str)
        or not re.fullmatch("[a-f0-9]{64}", manifest_pin)
        or manifest_pin == PARENT
        or run.resolve() == parent.resolve()
    ):
        raise ValueError("Expected a distinct pinned direct candidate")
    if any(
        p.is_symlink()
        for p in (
            run,
            parent,
            cache,
            run / "study",
            parent / "study",
            parent / "traces",
            parent / "domains",
            domains.SUITE,
        )
    ) or any(
        output.resolve().is_relative_to(p.resolve())
        for p in (cache, parent, run / "study", run / "model", run / "traces")
    ):
        raise ValueError("Use direct local inputs and a separate output directory")
    _pin(cache / "sources.json", tr.SOURCE)
    _pin(cache / "tokenizer.json", tr.prep.TOKENIZER)
    _pin(records, mixed.stream.RECORDS)
    config = tr._read(cache / "sources.json")["config"]
    roots = {"parent": (parent, PARENT), "candidate": (run, manifest_pin)}
    packages, details = {}, {}
    for name, (root, pin) in roots.items():
        packages[name], details[name] = _model(root, pin, config)
    suites = _references(parent, cache, records)
    output.mkdir(parents=True)
    context = {
        "format": "qwen4-adaptive-comparison-v1",
        "source": tr.SOURCE,
        "split": "development",
        "selection": False,
        "threads": threads,
        "packages": details,
        "inputs": {name: meta for name, (_, _, meta) in suites.items()},
        "quality_passed": None,
        "promoted": False,
    }
    frozen = trace.write(output / "frozen.json", context)
    start = time.monotonic()
    results = {}
    for name, (tokens, reference, meta) in suites.items():
        result = _suite(cache, packages, tokens, reference, meta, threads)
        results[name] = result
        print(
            "Compared",
            name,
            round(time.monotonic() - start, 2),
            result["candidate_vs_bf16"],
            result["candidate_vs_parent"],
            flush=True,
        )
    # Revalidate both complete exports after the two long forward passes.
    for name, (root, pin) in roots.items():
        if _model(root, pin, config)[1] != details[name]:
            raise ValueError("Changed direct package during comparison")
    # The reference tensors stay memory-mapped while the two models run.
    _pin(parent / "traces/reference.safetensors", C4_STATES)
    _pin(parent / "domains/bf16.safetensors", DOMAIN_STATES)
    _pin(cache / "sources.json", tr.SOURCE)
    _pin(records, mixed.stream.RECORDS)
    _pin(output / "frozen.json", frozen)
    return trace.write(output / "comparison.json", {**context, "frozen_sha256": frozen, **results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "parent", "cache", "records", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--manifest-pin", required=True)
    cli.add_argument("--threads", type=int, default=4)
    print(compare(**vars(cli.parse_args())))
