"""Measure a frozen projection package against direct adaptive IQ and BF16.

Replay C4 development windows 32–63 and the 25 domain passages separately,
without padding. The original document order, teacher states and direct scores
are pinned to the adaptive comparison. This is neither selection nor confirmation.
"""

import argparse
import re
from pathlib import Path

import torch

from scripts import qwen4_adaptive_check as adaptive
from scripts import qwen4_budget_check as scoring
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_check as check
from scripts import qwen4_matched_domains as domains
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_projection as proj
from scripts import qwen4_source_train as tr
from scripts import qwen4_tier_check as tiers

BASELINE = "cdd1208279cfa72c2489d8e60797ee5be9b92054fe83cd1cb4aa994c0ed56091"


def _package(root, pin, config):
    manifest = proj.load(root, pin)
    size = tr._bytes(root)
    if (
        manifest["source"] != tr.SOURCE
        or manifest["config"] != config
        or manifest["base"] != tiers.DIRECT
        or not 0 < size <= mixed.CAP
    ):
        raise ValueError("Unexpected projection source, direct base or byte count")
    return manifest, {
        "manifest_sha256": pin,
        "artifact_bytes": size,
        "budget_bytes": mixed.CAP,
        "profile": list(manifest["profile"]),
        "ple_gain": manifest["ple_gain"],
        "corrections": sum(row.get("corrections", 0) for row in manifest["layers"]),
    }


def _validate(root, manifest_pin, baseline, parent, cache, output, threads):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    inputs = (root, baseline.parent, parent, cache)
    if (
        type(threads) is not int
        or not 1 <= threads <= 64
        or not isinstance(manifest_pin, str)
        or not re.fullmatch("[a-f0-9]{64}", manifest_pin)
        or any(p.is_symlink() for p in (*inputs, parent / "traces", parent / "domains"))
        or any(output.resolve().is_relative_to(p.resolve()) for p in inputs)
    ):
        raise ValueError("Expected valid threads, manifest pin and separate local paths")


def _inputs(baseline, parent, cache, records):
    pins = (
        (cache / "sources.json", tr.SOURCE),
        (cache / "tokenizer.json", tr.prep.TOKENIZER),
        (records, mixed.stream.RECORDS),
        (baseline, BASELINE),
        (domains.SUITE, domains.SUITE_PIN),
    )
    for path, digest in pins:
        adaptive._pin(path, digest)
    config = tr._read(cache / "sources.json")["config"]
    suites = adaptive._references(parent, cache, records)
    reference = tiers._baseline(baseline, BASELINE, suites)
    return (
        config,
        suites,
        reference,
        (
            *pins,
            (baseline.with_name("frozen.json"), reference["frozen_sha256"]),
            (parent / "traces/receipt.json", adaptive.C4_RECEIPT),
            (parent / "traces/reference.safetensors", adaptive.C4_STATES),
            (parent / "domains/bf16.json", adaptive.DOMAIN_RECEIPT),
            (parent / "domains/bf16.safetensors", adaptive.DOMAIN_STATES),
        ),
    )


def _freeze(output, details, reference, threads):
    output.mkdir(parents=True)
    context = {
        "format": "qwen4-projection-comparison-v1",
        "source": tr.SOURCE,
        "split": "development",
        "selection": False,
        "threads": threads,
        "manifest_sha256": details["manifest_sha256"],
        "baseline_sha256": BASELINE,
        "inputs": reference["inputs"],
        "packages": {"candidate": details, "direct": reference["packages"]["candidate"]},
        "quality_passed": None,
        "promoted": False,
    }
    return {**context, "frozen_sha256": trace.write(output / "frozen.json", context)}


def _score(config, teacher, head, scale, suite, hidden, ids, prior):
    tokens, original, meta = suite
    if (
        hidden.shape != original["hidden"].shape
        or hidden.dtype != torch.float32
        or not all(torch.isfinite(v) for v in torch.aminmax(hidden))
        or ids.shape != original["routes"].shape
    ):
        raise ValueError("Incomplete or non-finite projection trajectory")
    return scoring._suite(config, teacher, head, scale, tokens, original, meta, hidden, ids, prior)


def _verify(root, manifest, context, output):
    details = context["packages"]["candidate"]
    if _package(root, context["manifest_sha256"], manifest["config"]) != (manifest, details):
        raise ValueError("Frozen projection package changed during replay")
    adaptive._pin(output / "frozen.json", context["frozen_sha256"])


@torch.inference_mode()
def compare(root, manifest_pin, baseline, parent, cache, records, output, *, threads=4):
    """Freeze the candidate and write only a fresh development comparison."""
    root, baseline, parent, cache, records, output = map(
        Path, (root, baseline, parent, cache, records, output)
    )
    _validate(root, manifest_pin, baseline, parent, cache, output, threads)
    config, suites, reference, pins = _inputs(baseline, parent, cache, records)
    manifest, details = _package(root, manifest_pin, config)
    context = _freeze(output, details, reference, threads)
    results = {}
    for name, suite in suites.items():
        tokens = suite[0]
        print("Replaying", name, *tokens.shape, flush=True)
        hidden, ids, head = proj.forward(root, manifest, tokens.clone(), threads=threads)
        result = _score(
            config,
            check.teacher_head(cache),
            head,
            details["profile"][-1],
            suite,
            hidden,
            ids,
            reference[name],
        )
        del head, hidden, ids
        results[name] = result
        print(name, result["candidate_vs_bf16"], result["candidate_vs_direct"], flush=True)
    _verify(root, manifest, context, output)
    for path, digest in pins:
        adaptive._pin(path, digest)
    return trace.write(output / "comparison.json", {**context, **results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "parent", "cache", "records", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--manifest-pin", required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(compare(**vars(args)))
