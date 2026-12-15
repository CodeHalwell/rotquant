"""Reproduce the 14.998 GB text model's size and quality from archived results.

Run with python -m scripts.qwen4_14998_report. No model or network is needed.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

from rotquant.eval.statistics import bootstrap_mean_interval

RESULTS = Path(__file__).resolve().parents[1] / "research" / "results"
INPUTS = {
    "qwen4_35b_a3b_layer0_2026_12_13.json": "8b46551ce63ef65fc050fa524e6e858386c8197cc8540a7f4930f26a49b1386c",
    "qwen4_metal_recovery_2026_12_14.json": "9d6104d4c610e28dde6afc92fd8e6e0c0cce4b494acceac9960e0c8486466490",
    "qwen4_metal_40_2026_12_14.json": "a7f355b7a3ddce51d6a49fc90647ac1386e0c8f5e257b0d156df7edd9f550ddd",
}


def _load(name, digest):
    raw = (RESULTS / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed measurement file: {name}")
    return json.loads(raw)


def _size(source, packed, weights):
    return {
        "weights": weights,
        "source_payload_bytes": source,
        "deployed_bytes": packed,
        "bytes_saved": source - packed,
        "compression_ratio": round(source / packed, 6),
        "reduction_percent": round(100 * (1 - packed / source), 6),
        "effective_bits_per_weight": round(8 * packed / weights, 6),
    }


def _quality(confirmation, replay):
    q = confirmation["quality"]
    if not replay["token_nll_bit_exact"] or replay["quality"] != q:
        raise ValueError("The replay differs from the original measurement")
    before, after = q["teacher_document_nll"], q["document_nll"]
    delta = [y - x for x, y in zip(before, after, strict=True)]
    if len(delta) != q["documents"] or q["targets"] != 127 * len(delta):
        raise ValueError("Incomplete paired windows")
    original = math.exp(statistics.fmean(before))
    hybrid = math.exp(statistics.fmean(after))
    ci = bootstrap_mean_interval(delta, draws=2000, seed=17)
    bounds = [100 * math.expm1(x) for x in ci]
    expected = q["paired_bootstrap"]["ppl_change_percent_ci95"]
    if not all(math.isclose(a, b) for a, b in zip(bounds, expected, strict=True)):
        raise ValueError("Paired interval does not reproduce")
    return {
        "documents": len(delta),
        "targets": q["targets"],
        "original_ppl": round(original, 8),
        "hybrid_ppl": round(hybrid, 8),
        "difference": round(hybrid - original, 8),
        "change_percent": round(100 * (hybrid / original - 1), 8),
        "paired_95_percent_interval_pct": [round(x, 8) for x in bounds],
        "documents_lower_ppl": sum(x < 0 for x in delta),
        "documents_at_least_2_percent_higher": sum(x >= math.log1p(0.02) for x in delta),
        "documents_at_least_10_percent_higher": sum(x >= math.log1p(0.1) for x in delta),
    }


def summary():
    source, recovery, metal = (_load(k, v) for k, v in INPUTS.items())
    inventory = source["inventory"]
    package = recovery["package"]
    manifest = package["contents"]
    raw = (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    body, table = manifest["backbone"]["bytes"], manifest["table"]["artifact_bytes"]
    size = body + table + len(raw)
    if digest != package["manifest_sha256"] or size != package["artifact_bytes"]:
        raise ValueError("Package manifest or size mismatch")

    components = inventory["components"]
    text = [v for k, v in components.items() if k != "vision" and not k.startswith("mtp_")]
    ngram = components["ngram_embeddings"]
    n, b = ngram["parameters"], ngram["source_bytes"]
    weights = sum(item["parameters"] for item in text)
    payload = sum(item["source_bytes"] for item in text)
    stock = sum(package["source_gguf_bytes"])
    stock_text = stock - package["base"]["mtp_bytes_removed"]
    return {
        "input_sha256": INPUTS,
        "revision": inventory["revision"],
        "manifest_sha256": digest,
        "full_source_safetensors_bytes_including_vision_and_mtp": inventory["safetensors_bytes"],
        "backbone": _size(payload - b, body, weights - n),
        "ngram": _size(b, table, n),
        "package_manifest_bytes": len(raw),
        "complete_text": _size(payload, size, weights),
        "budget_remaining_bytes": manifest["budget"] - size,
        "stock_gguf_bytes": stock,
        "reduction_vs_stock_percent": round(100 * (1 - size / stock), 6),
        "reduction_vs_stock_excluding_mtp_payload_percent": round(100 * (1 - size / stock_text), 6),
        "confirmation": _quality(recovery["confirmation"], metal["regression"]),
    }


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2, allow_nan=False))
