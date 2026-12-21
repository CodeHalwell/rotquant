"""Plan a direct BF16 Qwen4 text export from pinned headers or a source cache.

Example: python -m scripts.qwen4_source_budget --audit AUDIT --output plan.json
The budget covers the untied head, all forty blocks, PLE and the tokenizer.
It excludes vision, multi-token prediction, run receipts and runtime buffers.
A plan cannot certify an artifact size or pass a quality check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from rotquant.qwen4_qat import packed_nbytes
from scripts import audit_qwen4_moe as audit_model
from scripts import prepare_qwen4_full as full
from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_small_body as body
from scripts.qwen4_router_inputs import TOKENIZER

# Canonical dictionaries from the audited shard headers and the independently
# range-hashed 40-layer BF16 cache, excluding the cache's development documents.
LAYOUT = "1f675952930ba8902316515b998edb67c0a34d911b5092d46833d5cf5de62aea"
RANGES = "3b9518008d5a7d8b7e85cb0a254789f6e8ed540c19b89a6de6b8d2f5e62c17ac"
CONFIG = "9f794c09c3f9068dc0fe917b9b0d0342a42158566a97b21974cd175b5963e3ce"
TOKENIZER_BYTES = 13_305_274
RESERVE = 12_000_000  # config, safetensor headers, file manifests, expert index
ROLES = {"gate_up": (1024, 2048), "down": (2048, 512)}
EXPERTS = 40 * 256
ROUTED = EXPERTS * sum(math.prod(shape) for shape in ROLES.values())
OVERRIDES = {"indexer.index_qk_proj.weight": 16}
# Refinement only changes the search. Both 10-bit modes use the same stored book.
TRELLIS_BITS = {"trellis4": 4, "trellis6": 6, "trellis10": 10, "trellis10_refined": 10}
MODES = ("sign", *TRELLIS_BITS)


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def inventory(*, audit=None, cache=None):
    """Check canonical metadata only. The packers hash payloads before use."""
    if audit is None and cache is None:
        raise ValueError("Supply an audit directory or a complete source cache")
    if audit is not None:
        files, sizes = audit_model._sources(Path(audit), fetch=False)
        specs = full.select(audit_model._inventory(files, sizes)[0])
        if _digest(specs) != LAYOUT:
            raise ValueError("Unexpected Qwen4 source layout")
    if cache is not None:
        record = json.loads(
            (Path(cache) / "sources.json").read_bytes(), object_pairs_hook=audit_model._unique
        )
        specs = record["inventory"]
        if (
            record["revision"] != prep.REVISION
            or record["audit_sha256"] != prep.DIGEST
            or record["layers"] != 40
            or record["tokenizer"] != TOKENIZER
            or _digest(record["config"]) != CONFIG
            or _digest(specs) != RANGES
        ):
            raise ValueError("Unexpected Qwen4 BF16 cache inventory")
    return specs


def compress_body(cache, output, *, bits=5, vocab_bits=5, device="cuda"):
    """Encode the 694 tensors outside the table and MoEs, protecting indexers."""
    if Path(output).resolve().is_relative_to(Path(cache).resolve()):
        raise ValueError("Body output must be outside the source cache")
    inventory(cache=cache)
    return body.compress(
        cache, output, bits=bits, vocab_bits=vocab_bits, device=device, overrides=OVERRIDES.copy()
    )


def load_body(output, manifest_sha256, device="cuda"):
    return body.load_body(output, manifest_sha256, device=device)


def _body_bytes(specs, bits, vocab_bits):
    entries = body._plan(specs, body._bits(bits), body._bits(vocab_bits), OVERRIDES)
    totals = {"protected": 0, "codes": 0, "scales": 0, "signs": 0, "books": 0}
    books = set()
    for item in entries.values():
        shape, width = item["shape"], item["bits"]
        n = math.prod(shape)
        if width == 16:
            totals["protected"] += n * audit_model.SIZES[item["dtype"]]
            continue
        totals["codes"] += n * width // 8
        totals["scales"] += 2 * (n // body.GROUP)
        totals["signs"] += shape[1]  # the encoder stores an int8 diagonal
        books.add(width)
    totals["books"] = sum(4 * (1 << b) for b in books)
    return totals


def _allocation(remaining, group_size, down_priority):
    """Maximise ternary coverage on an integer row grid, reserving down rows first."""
    if type(down_priority) not in (int, float) or not 0 <= down_priority <= 1:
        raise ValueError("Expected a down priority between zero and one")
    offset = round(1024 * down_priority)

    def candidate(step):
        counts = {"gate_up": max(0, step), "down": min(2048, 2 * (step + offset))}
        result = {}
        for role, (rows, width) in ROLES.items():
            fraction = counts[role] / rows
            size = packed_nbytes(rows, width, ternary_fraction=fraction, group_size=group_size)
            result[role] = {
                "shape": [rows, width],
                "ternary_rows": counts[role],
                "ternary_fraction": fraction,
                "frame_bytes": size,
            }
        return EXPERTS * sum(v["frame_bytes"] for v in result.values()), result

    low, high = -offset, 1024
    if candidate(low)[0] > remaining:
        raise ValueError("Insufficient bytes for the binary expert floor")
    while low < high:
        mid = (low + high + 1) // 2
        if candidate(mid)[0] <= remaining:
            low = mid
        else:
            high = mid - 1
    return candidate(low)


def plan(
    specs,
    *,
    budget=11_000_000_000,
    bits=5,
    vocab_bits=5,
    group_size=128,
    mode="trellis10",
    down_priority=0.25,
):
    if _digest(specs) not in (LAYOUT, RANGES):
        raise ValueError("Missing or changed Qwen4 source tensor")
    if type(budget) is not int or budget <= 0 or mode not in MODES:
        raise ValueError("Invalid budget or PLE mode")
    dense = {}
    counts = {}
    for name, spec in specs.items():
        kind = spec["component"]
        if kind in ("routers", "shared_experts", "routed_experts", "ngram_embeddings"):
            counts[kind] = counts.get(kind, 0) + math.prod(spec["shape"])
        else:
            dense[name.removeprefix(full.TEXT)] = spec
    if counts["routed_experts"] != ROUTED or counts["ngram_embeddings"] != 128 * 1250028 * 128:
        raise ValueError("Incomplete routed or n-gram weights")
    body_breakdown = _body_bytes(dense, bits, vocab_bits)
    table_aux = 1 if mode == "sign" else 2 << TRELLIS_BITS[mode]
    fixed = {
        "body": sum(body_breakdown.values()),
        "routers_bf16": counts["routers"] * 2,
        "shared_bf16": counts["shared_experts"] * 2,
        "ple": 128 * (1250028 * 17 + (128 + table_aux) * 4),
        "tokenizer": TOKENIZER_BYTES,
        "framing_reserve": RESERVE,
    }
    remaining = budget - sum(fixed.values())
    routed_bytes, roles = _allocation(remaining, group_size, down_priority)
    return {
        "model": audit_model.MODEL,
        "revision": prep.REVISION,
        "audit_sha256": prep.DIGEST,
        "scope": "text",
        "source": audit_model._counts(specs.values()),
        "status": "estimate",
        "artifact_bytes": None,
        "quality_passed": None,
        "budget_bytes": budget,
        "projected_bytes": sum(fixed.values()) + routed_bytes,
        "slack_bytes": remaining - routed_bytes,
        "fixed_bytes": fixed,
        "body_payload_bytes": body_breakdown,
        "body_bits": bits,
        "vocab_bits": vocab_bits,
        "body_overrides": OVERRIDES.copy(),
        "ple_mode": mode,
        "routed_parameters": ROUTED,
        "max_routed_bpw": 8 * remaining / ROUTED,
        "routed_bpw": 8 * routed_bytes / ROUTED,
        "routed_bytes": routed_bytes,
        "experts": EXPERTS,
        "group_size": group_size,
        "roles": roles,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--bits", type=int, default=5)
    p.add_argument("--vocab-bits", type=int, default=5)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--mode", choices=MODES, default="trellis10")
    p.add_argument("--down-priority", type=float, default=0.25)
    p.add_argument(
        "--budgets", type=int, nargs="+", default=[11_000_000_000, 10_500_000_000, 10_000_000_000]
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    source = inventory(audit=args.audit, cache=args.cache)
    plans = [
        plan(
            source,
            budget=n,
            bits=args.bits,
            vocab_bits=args.vocab_bits,
            group_size=args.group_size,
            mode=args.mode,
            down_priority=args.down_priority,
        )
        for n in args.budgets
    ]
    report = json.dumps(plans, indent=2, allow_nan=False)
    if args.output is None:
        print(report)
    else:
        with args.output.open("x") as f:
            f.write(report + "\n")
