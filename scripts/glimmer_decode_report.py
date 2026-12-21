"""Recompute Glimmer chat throughput, acceptance and KV parity from saved timings."""

import argparse
import json
import math
import re
from pathlib import Path

from scripts import glimmer_compare as study
from scripts.verify_shortlist_experts import require

MODEL = Path("research/results/glimmer_budget_2026_12_20/model.json")
UNIFORM = 14104605072
PACKED = 12566935696


def read(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


def kv_bytes(bits, capacity):
    return capacity * 52 * 4 * (512 if bits == 32 else 4 * (1 + 4 * bits))


def identity(data, model, cache):
    require(
        data["sha256"] == model["sha256"] and data["cache_bytes"] == cache,
        "wrong model or resident layout",
    )


def same_reply(a, b):
    return all(
        a[k] == b[k]
        for k in ("input_sha256", "output_sha256", "answer", "stop", "generated_tokens")
    )


def check_chat(row, ref, name, bits, width, minimum, cache, *, legacy=False, task=None):
    text, limit = study.PROMPTS[name] if task is None else task
    count = row["generated_tokens"]
    capacity = ref["prompt_tokens"] + limit - 1
    require(
        row["prompt"] == text
        and row["limit"] == limit
        and row["batched"] is True
        and row["prompt_tokens"] == ref["prompt_tokens"] > 0
        and 0 < capacity <= 2048
        and row["input_sha256"] == ref["input_sha256"]
        and all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("input_sha256", "output_sha256"))
        and 1 < count <= limit
        and (row["stop"] == "eos" or (count == limit and row["stop"] == "limit")),
        "chat identity or truncation",
    )
    if not legacy:
        require(
            (row["kv_bits"], row["kv_capacity"], row["kv_bytes"])
            == (bits, capacity, kv_bytes(bits, capacity)),
            "cache size",
        )
    first = row["first_token_seconds"]
    drafted = hits = 0
    require(0 < first < math.inf, "first token")
    if width == 1:
        require("rounds" not in row and len(row["decode_seconds"]) == count - 1, "serial length")
        chunks = [(1, t) for t in row["decode_seconds"]]
    else:
        rows = row["rounds"]
        require(
            row["speculate"] == width
            and row["min_match"] == minimum
            and rows[0]["seconds"] == first
            and rows[0]["batch"] == 1,
            "speculation setup",
        )
        used = 0
        for i, r in enumerate(rows):
            b, h, n = r["batch"], r["accepted"], r["emitted"]
            require(
                all(type(v) is int for v in (b, h, n))
                and b in (1, 2, 4, 8)
                and b <= min(width, limit - used)
                and 0 <= h < b
                and 1 <= n <= b
                and (n == h + 1 or (i == len(rows) - 1 and row["stop"] == "eos" and n == h)),
                "speculative round",
            )
            hits += h
            drafted += b - 1
            used += n
        require(used == count, "emitted count")
        chunks = [(r["emitted"], r["seconds"]) for r in rows[1:]]
    seconds = sum(t for _, t in chunks)
    require(
        all(0 < t < math.inf for _, t in chunks)
        and math.isclose((count - 1) / seconds, row["tokens_per_second"])
        and row.get("elapsed", first + seconds) >= first + seconds,
        "chat rate",
    )
    # Never turn one verifier pass into multiple invented token latencies.
    windows = []
    n = t = 0
    for emitted, dt in chunks:
        n += emitted
        t += dt
        if n >= 64:
            windows.append(n / t)
            n = t = 0
    driver = max(row["before"]["driver"], row["after"]["driver"], *row["driver_bytes"].values())
    require(
        driver >= cache and min(row[k]["free"] for k in ("before", "after")) >= 6 << 30,
        "memory or disk samples",
    )
    return {
        "tokens": count - 1,
        "seconds": seconds,
        "rate": (count - 1) / seconds,
        "first_token": first,
        "passes": len(chunks),
        "drafted": drafted,
        "accepted": hits,
        "driver": driver,
        "kv_bytes": kv_bytes(bits, capacity),
        "min_64": min(windows, default=0),
        "matches_baseline": same_reply(row, ref),
    }


def summary(chats, cache):
    require(list(chats) == list(study.PROMPTS), "missing chats")
    totals = {
        key: sum(c[key] for c in chats.values())
        for key in ("tokens", "seconds", "accepted", "drafted", "passes")
    }
    return {
        "chats": chats,
        **totals,
        "rate": totals["tokens"] / totals["seconds"],
        "cache_bytes": cache,
        "cache_gb_per_token": cache * totals["passes"] / totals["tokens"] / 1e9,
        "sustained_36": all(min(c["min_64"], c["rate"]) >= 36 for c in chats.values()),
    }


def check_probes(block, model):
    identity(block, model, UNIFORM)
    n = block["count"]
    keys = [(key, bits, b) for key in ("code", "story") for bits in (0, 8, 4) for b in (1, 2, 4, 8)]
    require(
        n == 64 and [(r["key"], r["bits"], r["batch"]) for r in block["probes"]] == keys,
        "probe coverage",
    )
    results = {}
    for r in block["probes"]:
        bits, b = r["bits"], r["batch"]
        if not bits and b == 1:
            tokens = r["tokens"]
        require(
            r["tokens"] == tokens
            and len(tokens) == n + 1
            and len(r["seconds"]) * b == n
            and all(0 < t < math.inf for t in r["seconds"])
            and r["kv_bytes"] == kv_bytes(bits or 32, r["capacity"]),
            "probe inputs",
        )
        require(
            r["versus_serial"] == {"top1": 1.0, "kl": 0.0, "relative_l2": 0.0},
            "batch changed scores",
        )
        if b == 1:
            serial = r["versus_fp32"]
            require(
                0 <= serial["top1"] <= 1 and 0 <= serial["kl"] < math.inf, "invalid KL or agreement"
            )
            results.setdefault(bits or 32, []).append(serial)
        require(r["versus_fp32"] == serial, "inconsistent KV metrics")
    return {
        bits: {k: sum(v[k] for v in rows) / len(rows) for k in ("top1", "kl")}
        for bits, rows in results.items()
    }


def verify(root, *, full=True):
    model = json.loads(MODEL.read_bytes())
    result = {"sha256": model["sha256"], "probes": check_probes(read(root, "checked"), model)}
    baseline = read(root, "baseline")
    refs = dict(zip(study.PROMPTS, baseline["chats"], strict=True))
    experiments = [("baseline", UNIFORM, 1), ("spec4", UNIFORM, 4)]
    if full:
        experiments.append(("pack4", PACKED, 1))
    for key, cache, width in experiments:
        data = read(root, key)
        identity(data, model, cache)
        chats = {}
        for name, row in zip(study.PROMPTS, data["chats"], strict=True):
            require(row["name"] == name and same_reply(row, refs[name]), "FP32 output changed")
            chats[name] = check_chat(
                row, refs[name], name, 32, width, 1, cache, legacy=key == "baseline"
            )
        result[key] = summary(chats, cache)
    data = read(root, "race")
    identity(data, model, UNIFORM)
    for mode, (bits, width) in study.MODES.items():
        chats = {}
        for i, (name, trial) in enumerate(zip(study.PROMPTS, data["trials"], strict=True)):
            require(
                trial["name"] == name
                and trial["order"] == study.paired.order(i, study.MODES)
                and trial == read(root, "race." + name),
                "rotated order or changed receipt",
            )
            row = trial[mode]
            reference = trial["rq8"] if bits else refs[name]
            require(same_reply(row, reference), "different output with same KV")
            chats[name] = check_chat(row, refs[name], name, bits or 32, width, 2, UNIFORM)
        result[mode] = summary(chats, UNIFORM)
    if full:
        replay = read(root, "replay")
        identity(replay, model, UNIFORM)
        require(
            replay["backend"] == "uniform-four"
            and replay["kv_bits"] == 8
            and replay["speculate"] == 4
            and replay["min_match"] == 2,
            "replay setup",
        )
        chats = {}
        for name, row, trial in zip(study.PROMPTS, replay["chats"], data["trials"], strict=True):
            require(row["name"] == name and same_reply(row, trial["rq8"]), "replay output changed")
            chats[name] = check_chat(row, refs[name], name, 8, 4, 2, UNIFORM)
        result["replay"] = summary(chats, UNIFORM)
        details = read(root, "kv")
        for bits, row in zip((32, 8, 4), details, strict=True):
            require(
                row["bytes"] == kv_bytes(bits, 2048)
                and row["layers"] == 52
                and row["capacity"] == 2048
                and row["bits"] == bits
                and row["allocated"]["tensors"] >= row["bytes"],
                "cache allocation",
            )
            if bits != 32:
                require(
                    0 <= row["reference_max_error"] <= 2e-6
                    and all(0 <= row[k]["max_attention_error"] < 5e-6 for k in ("local", "global")),
                    "cache reference error",
                )
        result["allocation"] = details
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
