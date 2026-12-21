"""Compare one frozen residual package with direct IQ and BF16 on development data.

Only the candidate requires a decoder forward. Both unpadded suites share one
body and one expert-bank decode per layer. Cached direct scores and BF16
trajectories must match the previous development comparison exactly.
"""

import argparse
import math
import time
from pathlib import Path

import torch

from scripts import qwen4_adaptive_check as adaptive
from scripts import qwen4_entropy_budget as budget
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_check as check
from scripts import qwen4_matched_domains as domains
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_train as tr
from scripts import qwen4_tier as tier
from scripts import qwen4_tier_check as tiers


def _package(root, pin, config, direct):
    adaptive._pin(root / "base/manifest.json", tiers.DIRECT)
    package = budget.load(root, pin)
    receipt = tr._read(root / "budget.json")
    model, manifest, profile, gains, adapters = package
    runtime._verify_profile(list(profile), gains)
    size = tr._bytes(root)
    if (
        model.resolve() != (root / "base/model").resolve()
        or manifest["config"] != config
        or manifest["source"] != tr.SOURCE
        or set(adapters) != set(range(40))
        or tr._read(root / "base/manifest.json")["last_layer"] != direct["profile"]
        or tr._bytes(root / "base") != direct["artifact_bytes"]
        or size <= direct["artifact_bytes"]
    ):
        raise ValueError("Candidate and pinned direct package differ in source or layout")
    return package, {
        "manifest_sha256": pin,
        "artifact_bytes": size,
        "stream_bytes": receipt["stream_bytes"],
        "base_stream_bytes": receipt["base_stream_bytes"],
        "residual_experts": receipt["count"],
        "profile": list(profile),
    }


def _forward(package, suites, threads):
    model, manifest, profile, gains, adapters = package
    config = manifest["config"]
    body, table = tiers._body(model, manifest, suites)
    embed = body.pop("embed_tokens.weight")
    states, routes = {}, {}
    for name, (tokens, original, _) in suites.items():
        states[name] = embed[tokens].float().repeat(1, 1, config["hc_count"])
        if states[name].shape != original["hidden"].shape:
            raise ValueError("Unaligned comparison windows")
        routes[name] = []
    del embed
    start = time.monotonic()
    early = profile[:3] if len(profile) == 7 else (1.0, 1.0, 1.0)
    for i in range(40):
        layer = screen.batched.make_layer(
            config, i, screen.layer_state(body, i, table), device="cpu"
        )
        bank = mixed.unpack(model / f"layer{i:02}.safetensors", i, threads)
        tier.patch(bank, adapters[i])
        router, routed, shared = profile[-4:-1] if i == 39 else early
        coeff = gains[i] * routed
        for name, (tokens, _, _) in suites.items():
            states[name], ids = replay.advance(
                layer, bank, tokens, states[name], coeff, router, shared
            )
            routes[name].append(ids)
        del bank, layer
        print("Replayed", i + 1, round(time.monotonic() - start, 2), flush=True)
    return (
        states,
        {name: torch.stack(rows) for name, rows in routes.items()},
        screen.final_state(body),
    )


def _suite(config, teacher, head, scale, tokens, original, meta, hidden, ids, prior):
    # The two student slots in the shared scorer evaluate the same final states.
    # Only the scaled result belongs to the frozen candidate.
    scores = check._score(
        config,
        teacher,
        head,
        {"bf16": original["hidden"], "parent": hidden, "candidate": hidden},
        tokens,
        scale,
    )
    expected = prior["arms"]["bf16"]["per_document_nll"]
    if any(
        not math.isclose(a[0], b, rel_tol=1e-6, abs_tol=1e-7)
        for a, b in zip(scores["bf16"], expected, strict=True)
    ):
        raise ValueError("BF16 document scores differ from the pinned comparison")
    scores["bf16"] = [(v, 0.0, 1.0) for v in expected]
    data = adaptive._metrics(
        scores, {"bf16": original["routes"], "parent": ids, "candidate": ids}, *tokens.shape
    )
    direct = prior["arms"]["candidate"]
    candidate, bf16 = data["arms"]["candidate"], data["arms"]["bf16"]
    settings = data["paired_document_bootstrap"]
    result = {
        **meta,
        "documents": len(tokens),
        "window_length": tokens.shape[1],
        "scored_tokens": len(tokens) * (tokens.shape[1] - 1),
        "paired_document_bootstrap": settings,
        "arms": {"bf16": bf16, "direct": direct, "candidate": candidate},
        "candidate_vs_bf16": data["candidate_vs_bf16"],
        "candidate_vs_direct": tiers._against_direct(candidate, direct, settings),
        "direct_vs_bf16": tiers._against_direct(direct, bf16, settings),
    }
    if "domains" in meta:
        result["by_domain"] = domains._breakdown(result, meta["domains"])
    return result


@torch.inference_mode()
def compare(root, manifest_pin, parent, cache, records, baseline_pin, output, *, threads=3):
    """Verify the sealed package and write a new, development-only receipt."""
    root, parent, cache, records, output = map(Path, (root, parent, cache, records, output))
    baseline = root.parent / "refined/check/comparison.json"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    inputs = (root, parent, cache, baseline.parent)
    if (
        type(threads) is not int
        or not 1 <= threads <= 64
        or any(
            p.is_symlink()
            for p in (
                *inputs,
                root / "base",
                parent / "traces",
                parent / "domains",
                baseline.parent.parent,
                domains.SUITE,
            )
        )
        or any(output.resolve().is_relative_to(p.resolve()) for p in inputs)
    ):
        raise ValueError("Expected separate local input and output paths and CPU threads")
    pins = (
        (cache / "sources.json", tr.SOURCE),
        (cache / "tokenizer.json", tr.prep.TOKENIZER),
        (records, mixed.stream.RECORDS),
        (baseline, baseline_pin),
        (domains.SUITE, domains.SUITE_PIN),
    )
    for path, digest in pins:
        adaptive._pin(path, digest)
    config = tr._read(cache / "sources.json")["config"]
    suites = adaptive._references(parent, cache, records)
    reference = tiers._baseline(baseline, baseline_pin, suites)
    direct = reference["packages"]["candidate"]
    package, details = _package(root, manifest_pin, config, direct)
    output.mkdir(parents=True)
    context = {
        "format": "qwen4-budget-comparison-v1",
        "source": tr.SOURCE,
        "split": "development",
        "selection": False,
        "threads": threads,
        "manifest_sha256": manifest_pin,
        "baseline_sha256": baseline_pin,
        "inputs": reference["inputs"],
        "packages": {"candidate": details, "direct": direct},
        "quality_passed": None,
        "promoted": False,
    }
    frozen = trace.write(output / "frozen.json", context)
    states, routes, head = _forward(package, suites, threads)
    del package
    teacher = check.teacher_head(cache)
    results = {}
    for name, (tokens, original, meta) in suites.items():
        result = _suite(
            config,
            teacher,
            head,
            details["profile"][-1],
            tokens,
            original,
            meta,
            states.pop(name),
            routes.pop(name),
            reference[name],
        )
        results[name] = result
        print(name, result["candidate_vs_bf16"], result["candidate_vs_direct"], flush=True)
    del teacher, head
    if _package(root, manifest_pin, config, direct)[1] != details:
        raise ValueError("Frozen candidate changed during comparison")
    for path, digest in (
        *pins,
        (baseline.with_name("frozen.json"), reference["frozen_sha256"]),
        (parent / "traces/receipt.json", adaptive.C4_RECEIPT),
        (parent / "traces/reference.safetensors", adaptive.C4_STATES),
        (parent / "domains/bf16.json", adaptive.DOMAIN_RECEIPT),
        (parent / "domains/bf16.safetensors", adaptive.DOMAIN_STATES),
        (output / "frozen.json", frozen),
    ):
        adaptive._pin(path, digest)
    return trace.write(output / "comparison.json", {**context, "frozen_sha256": frozen, **results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "cache", "records", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--manifest-pin", required=True)
    cli.add_argument("--baseline-pin", required=True)
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(compare(**vars(args)))
