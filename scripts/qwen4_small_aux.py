"""Build reusable body and n-gram candidates from the pinned Qwen4 cache."""

import argparse
import json
from pathlib import Path

from scripts import qwen4_small_body as body
from scripts import qwen4_small_table as table
from scripts.optimise_qwen4_prefix import write


def table_plan(probe, ternary, w3):
    rows = probe["by_part"]
    if [r["part"] for r in rows] != list(range(128)) or not 0 <= ternary <= 128 - w3 <= 128:
        raise ValueError("Invalid n-gram allocation")
    result = [2] * len(rows)
    ranked = sorted(rows, key=lambda r: r["1"]["mse"] - r["2"]["mse"])
    for row in ranked[:ternary]:
        result[row["part"]] = 1
    upgrades = sorted(ranked[ternary:], key=lambda r: r["3"]["mse"] - r["2"]["mse"])
    for row in upgrades[:w3]:
        result[row["part"]] = 3
    return result


def pack_tables(cache, work):
    work.mkdir(parents=True, exist_ok=True)
    source = cache / "table.json"
    profile = work / "probe.json"
    if not profile.exists():
        write(profile, table.probe(source))
    sample = json.loads(profile.read_bytes())
    reuse = []
    for label, ternary, w3 in (("medium", 24, 4), ("small", 112, 0)):
        plan = table_plan(sample, ternary, w3)
        output, record = work / label, work / f"{label}.json"
        receipt = table.compress(source, output, bits=plan, reuse=reuse)
        if not record.exists():
            write(record, receipt)
        if receipt != json.loads(record.read_bytes()):
            raise ValueError("N-gram receipt changed")
        reuse.append((output, receipt["manifest_sha256"]))
        print(label, receipt["artifact_bytes"], receipt["relative_squared_error"], flush=True)


def pack_body(cache, work, bits, vocab_bits):
    name = f"body{bits}{vocab_bits}"
    receipt = body.compress(cache, work / name, bits=bits, vocab_bits=vocab_bits)
    print(name, write(work / f"{name}.json", receipt), receipt["artifact_bytes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("tables", "body"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=5)
    parser.add_argument("--vocab-bits", type=int, default=5)
    args = parser.parse_args()
    if args.task == "tables":
        pack_tables(args.cache, args.work)
    else:
        pack_body(args.cache, args.work, args.bits, args.vocab_bits)
