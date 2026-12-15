"""Check five completed Low chats per pass, using local requests and streamed responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts import qwen4_chat_bench as bench


def checked_pass(folder: Path, *, inherit=False):
    """Reconstruct each response from SSE and require the original prompt and seed."""
    run = json.loads((folder / "summary.json").read_bytes())
    if (
        run["model"] != bench.MODEL
        or run["tools"]
        or run["rounds"] != 1
        or run["reasoning_effort"] != ("default" if inherit else "low")
        or len(run["results"]) != len(bench.QUESTIONS)
    ):
        raise ValueError("Expected one complete everyday pass")
    rows = []
    for i, (text, saved) in enumerate(zip(bench.QUESTIONS, run["results"], strict=True), 1):
        label = f"r0-question{i}"
        expected = bench.request_body([{"role": "user", "content": text}], 1, 1900, False)
        if not inherit:
            expected["thinking_budget_tokens"] = 512
        request = (folder / f"{label}.request.json").read_bytes()
        if json.loads(request) != expected or saved["label"] != label:
            raise ValueError(f"Unexpected prompt or reasoning setting for {label}")
        data = (folder / f"{label}.jsonl").read_text().splitlines()
        events = [json.loads(line) for line in data]
        _, row = bench.parse_stream(events, saved["wall_s"])
        row.update(label=label, request_sha256=hashlib.sha256(request).hexdigest())
        if not bench.completed(row) or row["cache_n"] != 0:
            raise ValueError(f"Expected a complete, uncached answer for {label}")
        if events[-1][0] > saved["wall_s"] or any(row[k] != saved[k] for k in row):
            raise ValueError(f"Stream and summary differ for {label}")
        rows.append(row)
    return rows


def require_same(reference, actual, *, inherit=False):
    keys = ["label", "response_sha256", "n", "cache_n", "prompt_n"]
    if not inherit:
        keys.append("request_sha256")
    for a, b in zip(reference, actual, strict=True):
        if any(a[k] != b[k] for k in keys):
            raise ValueError(f"Unmatched replay for {a['label']}")


def matched(a1: Path, b1: Path, b2: Path, a2: Path, live: Path | None = None):
    paths = (a1, b1, b2, a2)
    if len({path.resolve() for path in paths}) != 4:
        raise ValueError("Four independent pass directories required")
    passes = [checked_pass(path) for path in paths]
    for rows in passes[1:]:
        require_same(passes[0], rows)
    before = bench.aggregate(passes[0] + passes[3])
    after = bench.aggregate(passes[1] + passes[2])
    result = {
        "passes": [
            {"build": name, "summary": bench.aggregate(rows), "requests": rows}
            for name, rows in zip(
                ("previous", "candidate", "candidate", "previous"), passes, strict=True
            )
        ],
        "previous": before,
        "candidate": after,
        "decode_change_pct": 100 * (after["decode_tps"] / before["decode_tps"] - 1),
    }
    if live is not None:
        rows = checked_pass(live, inherit=True)
        require_same(passes[0], rows, inherit=True)
        result["live_default"] = {"summary": bench.aggregate(rows), "requests": rows}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a1", "b1", "b2", "a2"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--live", type=Path)
    print(json.dumps(matched(**vars(parser.parse_args())), indent=2, allow_nan=False))
