"""Paired development replay of two frozen, nested binary-residual tiers.

Both variants use one decoded expert bank, first with the smaller residual
prefix and then with the extra experts. The original direct model's scores
come from its pinned comparison. Nothing is fitted or selected here.
"""

import argparse
import math
import time
from pathlib import Path

import torch

from rotquant.eval.statistics import bootstrap_mean_interval
from scripts import qwen4_adaptive_check as adaptive
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_check as check
from scripts import qwen4_matched_domains as domains
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_train as tr
from scripts import qwen4_tier as tier

DIRECT = tier.BASE
BUDGETS = {"tier13": 13_000_000_000, "tier14": 14_000_000_000}


def _baseline(path, pin, suites):
    """Match the exact prior input order and package, before loading scores."""
    adaptive._pin(path, pin)
    report = tr._read(path)
    frozen = path.with_name("frozen.json")
    adaptive._pin(frozen, report["frozen_sha256"])
    context = tr._read(frozen)
    direct = context["packages"]["candidate"]
    if (
        context["format"] != "qwen4-adaptive-comparison-v1"
        or context["source"] != tr.SOURCE
        or context["split"] != "development"
        or context["selection"] is not False
        or context["quality_passed"] is not None
        or context["promoted"] is not False
        or context["packages"]["parent"]["manifest_sha256"] != adaptive.PARENT
        or direct["manifest_sha256"] != DIRECT
        or context["inputs"] != {name: meta for name, (_, _, meta) in suites.items()}
        or any(report.get(k) != v for k, v in context.items())
    ):
        raise ValueError("Mismatched direct comparison context")
    for name, (tokens, _, meta) in suites.items():
        prior = report[name]
        n, t = tokens.shape
        if (
            any(prior.get(k) != v for k, v in meta.items())
            or prior["documents"] != n
            or prior["window_length"] != t
            or prior["scored_tokens"] != n * (t - 1)
            or prior["paired_document_bootstrap"] != adaptive.paired.study.BOOTSTRAP
        ):
            raise ValueError("Mismatched direct comparison documents")
        for role in ("bf16", "candidate"):
            arm = prior["arms"][role]
            for field in ("nll", "teacher_kl", "top1_agreement"):
                vals = arm["per_document_" + field]
                if (
                    len(vals) != n
                    or any(type(v) not in (int, float) or not 0 <= v < math.inf for v in vals)
                    or (field == "top1_agreement" and max(vals) > 1)
                    or not math.isclose(math.fsum(vals) / n, arm[field], abs_tol=1e-12)
                ):
                    raise ValueError("Invalid per-document baseline scores")
    return report


def _suffix(small, large):
    """Permit sharing a bank only for byte-identical, strictly nested rows."""
    a, p = small
    b, q = large
    if (
        a.dtype != torch.long
        or b.dtype != torch.long
        or a.ndim != 1
        or b.ndim != 1
        or not 0 < len(a) < len(b) <= 256
        or (b < 0).any()
        or (b >= 256).any()
        or len(b.unique()) != len(b)
        or not torch.equal(a, b[: len(a)])
        or not p
        or p.keys() != q.keys()
    ):
        raise ValueError("Tiers must have strictly nested unique expert IDs")
    for key, v in p.items():
        w = q[key]
        if (
            v.dtype != w.dtype
            or v.shape[:1] != (len(a),)
            or w.shape[:1] != (len(b),)
            or v.shape[1:] != w.shape[1:]
            or not torch.equal(
                v.contiguous().view(torch.uint8), w[: len(a)].contiguous().view(torch.uint8)
            )
        ):
            raise ValueError("Residual prefix differs between tiers")
    return b[len(a) :], {k: v[len(a) :] for k, v in q.items()}


def _packages(roots, config, direct):
    loaded, details = {}, {}
    for name, (root, pin) in roots.items():
        adaptive._pin(root / "tier.json", pin)
        adaptive._pin(root / "base/manifest.json", DIRECT)
        receipt = tr._read(root / "tier.json")
        model, manifest, profile, gains, adapters = tier.load(root, pin)
        runtime._verify_profile(list(profile), gains)
        size = tr._bytes(root)
        if (
            model.resolve() != (root / "base/model").resolve()
            or manifest["config"] != config
            or manifest["source"] != tr.SOURCE
            or receipt["tier"] * 10**9 != BUDGETS[name]
            or tr._read(root / "base/manifest.json")["last_layer"] != direct["profile"]
            or set(adapters) != set(range(40))
            or tr._bytes(root / "base") != direct["artifact_bytes"]
            or not direct["artifact_bytes"] < size <= BUDGETS[name]
        ):
            raise ValueError("Mismatched tier base, layer set, profile or budget")
        loaded[name] = (model, manifest, profile, gains, adapters)
        details[name] = {
            "manifest_sha256": pin,
            "allocation_sha256": receipt["allocation"],
            "study_sha256": receipt["study"],
            "base_manifest_sha256": DIRECT,
            "artifact_bytes": size,
            "budget_bytes": BUDGETS[name],
            "profile": list(profile),
        }
    model, manifest, first, gains, small = loaded["tier13"]
    _, other, second, extra, large = loaded["tier14"]
    if (
        manifest != other
        or not torch.equal(gains, extra)
        or details["tier13"]["allocation_sha256"] != details["tier14"]["allocation_sha256"]
        or details["tier13"]["artifact_bytes"] >= details["tier14"]["artifact_bytes"]
    ):
        raise ValueError("Tiers require the same decoded base and nested sizes")
    patches = [(small[i], _suffix(small[i], large[i])) for i in range(40)]
    return (model, manifest, {"parent": first, "candidate": second}, gains, patches), details


def _body(model, manifest, suites):
    """Union the actual n-gram addresses without concatenating or padding passages."""
    body = tr.budgeter.load_body(model / "body", manifest["body"]["manifest_sha256"], device="cpu")
    table = tr.ple.load_table(model / "ple", manifest["ple"]["manifest_sha256"])
    docs = [doc.tolist() for tokens, _, _ in suites.values() for doc in tokens]
    ids = tr.prep.ple_rows(manifest["config"], 1, screen.layer_state(body, 1, {}), docs)
    return body, {"ple_row_ids": ids, "ple_row_weights": table(ids)}


def _forward(package, suites, threads):
    model, manifest, profiles, gains, patches = package
    cfg = manifest["config"]
    body, table = _body(model, manifest, suites)
    embed = body.pop("embed_tokens.weight")
    states, routes = {}, {}
    for key, (tokens, ref, _) in suites.items():
        h = embed[tokens].float().repeat(1, 1, cfg["hc_count"])
        if h.shape != ref["hidden"].shape:
            raise ValueError("Expected aligned teacher and tier inputs")
        states[key] = {"bf16": ref["hidden"], "parent": h, "candidate": h}
        routes[key] = {"bf16": ref["routes"], "parent": [], "candidate": []}
    del embed, h
    start = time.monotonic()
    for i, pair in enumerate(patches):
        layer = screen.batched.make_layer(cfg, i, screen.layer_state(body, i, table), device="cpu")
        bank = mixed.unpack(model / f"layer{i:02}.safetensors", i, threads)
        for role, patch in zip(("parent", "candidate"), pair, strict=True):
            tier.patch(bank, patch)
            profile = profiles[role]
            early = profile[:3] if len(profile) == 7 else (1.0, 1.0, 1.0)
            router, routed, shared = profile[-4:-1] if i == 39 else early
            for key, (tokens, _, _) in suites.items():
                states[key][role], ids = replay.advance(
                    layer, bank, tokens, states[key][role], gains[i] * routed, router, shared
                )
                routes[key][role].append(ids)
        del layer, bank
        print("Replayed tiers", i + 1, round(time.monotonic() - start, 2), flush=True)
    for rows in routes.values():
        for role in ("parent", "candidate"):
            rows[role] = torch.stack(rows[role])
    return states, routes, screen.final_state(body)


def _against_direct(arm, direct, settings):
    """Paired NLL statistics when the direct model has scores but no route tensor."""
    diff = torch.tensor(
        [x - y for x, y in zip(arm["per_document_nll"], direct["per_document_nll"], strict=True)],
        dtype=torch.float64,
    )
    ci = bootstrap_mean_interval(diff, **settings)
    _, upper = bootstrap_mean_interval(diff, **{**settings, "confidence": 0.90})
    return {
        "change_percent": 100 * math.expm1(float(diff.mean())),
        "ci95": [100 * math.expm1(x) for x in ci],
        "one_sided_upper_95_percent": 100 * math.expm1(upper),
        "wins": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff > 0).sum()),
    }


def _suite(tokens, meta, prior, scores, routes):
    count, length = tokens.shape
    teacher = prior["arms"]["bf16"]
    if any(
        not math.isclose(a[0], b, rel_tol=1e-6, abs_tol=1e-7)
        for a, b in zip(scores["bf16"], teacher["per_document_nll"], strict=True)
    ):
        raise ValueError("BF16 per-document scores differ from the pinned comparison")
    # Anchor every paired NLL to the identical saved BF16 values.
    scores["bf16"] = [(nll, 0.0, 1.0) for nll in teacher["per_document_nll"]]
    result = adaptive._metrics(scores, routes, count, length)
    direct = prior["arms"]["candidate"]
    arms = {
        "bf16": result["arms"]["bf16"],
        "direct": direct,
        "tier13": result["arms"]["parent"],
        "tier14": result["arms"]["candidate"],
    }
    settings = result["paired_document_bootstrap"]
    metrics = {
        **meta,
        "documents": count,
        "window_length": length,
        "scored_tokens": count * (length - 1),
        "arms": arms,
        "paired_document_bootstrap": settings,
        "direct_vs_bf16": _against_direct(direct, teacher, settings),
        "tier13_vs_bf16": result["parent_vs_bf16"],
        "tier14_vs_bf16": result["candidate_vs_bf16"],
        "tier14_vs_tier13": result["candidate_vs_parent"],
    }
    for name in BUDGETS:
        metrics[name + "_vs_direct"] = _against_direct(arms[name], direct, settings)
    if "domains" in meta:
        metrics["by_domain"] = domains._breakdown(metrics, meta["domains"])
    return metrics


@torch.inference_mode()
def compare(
    small,
    small_pin,
    large,
    large_pin,
    baseline,
    baseline_pin,
    cache,
    parent,
    records,
    output,
    *,
    threads=4,
):
    small, large, baseline, cache, parent, records, output = map(
        Path, (small, large, baseline, cache, parent, records, output)
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    roots = {"tier13": (small, small_pin), "tier14": (large, large_pin)}
    inputs = (small, large, baseline.parent, cache, parent)
    if (
        type(threads) is not int
        or not 1 <= threads <= 64
        or small_pin == large_pin
        or small.resolve() == large.resolve()
        or any(
            p.is_symlink()
            for p in (
                *inputs,
                small / "base",
                large / "base",
                parent / "traces",
                parent / "domains",
                domains.SUITE,
            )
        )
        or any(output.resolve().is_relative_to(p.resolve()) for p in inputs)
    ):
        raise ValueError("Expected distinct tier packages, direct local paths and CPU threads")
    pins = (
        (cache / "sources.json", tr.SOURCE),
        (cache / "tokenizer.json", tr.prep.TOKENIZER),
        (records, mixed.stream.RECORDS),
        (baseline, baseline_pin),
    )
    for path, pin in pins:
        adaptive._pin(path, pin)
    config = tr._read(cache / "sources.json")["config"]
    suites = adaptive._references(parent, cache, records)
    prior = _baseline(baseline, baseline_pin, suites)
    direct = prior["packages"]["candidate"]
    package, details = _packages(roots, config, direct)
    output.mkdir(parents=True)
    context = {
        "format": "qwen4-tier-comparison-v1",
        "source": tr.SOURCE,
        "split": "development",
        "selection": False,
        "quality_passed": None,
        "promoted": False,
        "threads": threads,
        "baseline_sha256": baseline_pin,
        "packages": {"direct": direct, **details},
        "inputs": prior["inputs"],
    }
    frozen = trace.write(output / "frozen.json", context)
    states, routes, head = _forward(package, suites, threads)
    scales = {role: profile[-1] for role, profile in package[2].items()}
    del package
    teacher = check.teacher_head(cache)
    results = {}
    for key, (tokens, _, meta) in suites.items():
        scores = check._score(
            config,
            teacher,
            head,
            states[key],
            tokens,
            scales["candidate"],
            parent_transform=lambda z: z * scales["parent"],
        )
        result = _suite(tokens, meta, prior[key], scores, routes[key])
        results[key] = result
        print("Compared", key, {k: v for k, v in result.items() if "_vs_" in k}, flush=True)
    if _packages(roots, config, direct)[1] != details:
        raise ValueError("Tier changed during replay")
    for path, pin in (
        *pins,
        (parent / "traces/reference.safetensors", adaptive.C4_STATES),
        (parent / "domains/bf16.safetensors", adaptive.DOMAIN_STATES),
        (baseline.with_name("frozen.json"), prior["frozen_sha256"]),
        (output / "frozen.json", frozen),
    ):
        adaptive._pin(path, pin)
    return trace.write(output / "comparison.json", {**context, "frozen_sha256": frozen, **results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("small", "large", "baseline", "cache", "parent", "records", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("small-pin", "large-pin", "baseline-pin"):
        cli.add_argument("--" + key, required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(compare(**vars(args)))
