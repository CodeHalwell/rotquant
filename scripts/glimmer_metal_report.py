"""Recalculate the Glimmer Metal size choice, paired intervals and receipt links offline."""

import argparse
import json
import math
import re
from pathlib import Path

from scripts import glimmer_metal_eval as ev
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_study as gl
from scripts.glimmer_report import read
from scripts.verify_shortlist_experts import require


def check_panel(panel, n):
    require(set(panel) == set(ev.ARMS), "unexpected arms")
    count = n * gl.LENGTH // 2
    for arm in ev.ARMS:
        r = panel[arm]
        vals = r["per_chunk_nll"]
        require(
            len(vals) == n
            and all(math.isfinite(v) and v >= 0 for v in vals)
            and math.isclose(r["ppl"], math.exp(sum(vals) / n)),
            "document losses",
        )
        require(
            type(r["matches"]) is int
            and 0 <= r["matches"] <= count
            and r["top1"] == r["matches"] / count,
            "agreement",
        )
        require(math.isfinite(r["kl"]) and r["kl"] >= -1.0e-6, "teacher KL")
    require(panel["input"]["top1"] == 1 and panel["input"]["kl"] == 0, "teacher")
    delta = gl.ev.paired(panel["input"], panel["metal"])
    for k, v in delta.items():
        value = panel["metal"]["paired"][k]
        if isinstance(v, list):
            require(
                len(v) == len(value)
                and all(math.isclose(a, b, abs_tol=1.0e-10) for a, b in zip(value, v, strict=True)),
                k,
            )
        elif isinstance(v, float):
            require(math.isclose(value, v, abs_tol=1.0e-10), k)
        else:
            require(v == value, k)
    return delta["change_percent"] < 2 and delta["one_sided_upper_95_percent"] < 2


def report(folder, ledger=False):
    index = gl.hub.load(gl.KEY)
    lock = read(folder, "lock")
    scan = read(folder, "scan")
    model = read(folder, "model")
    scores = read(folder, "scores")
    cutoff, size = ev.select(index, scan)
    p = lock["policy"]
    r = scores["protocol"]
    require(
        gl.ev.digest(folder / "lock.json") == r["lock_sha256"]
        and gl.ev.digest(folder / "model.json") == scores["model"]
        and gl.ev.digest(folder / "scan.json") == p["scan"],
        "changed receipt",
    )
    require(
        lock["model"] == gl.KEY
        and p["version"] == "glimmer-metal-v1"
        and p["source"] == index["sha256"]
        and tuple(p["arms"]) == ev.ARMS
        and p["panels"] == [ev.PANEL] * 2
        and p["length"] == gl.LENGTH
        and lock["calibration"] == lock.get("development", 0) == 0,
        "policy",
    )
    require(
        p["cutoff"] == cutoff
        and p["end"] == pack.END
        and p["gate_metadata"] == 48
        and p["other_metadata"] == 18
        and model["bytes"] == p["bytes"] == size <= p["budget"] == pack.BUDGET,
        "rate",
    )
    docs = lock["documents"]
    keys = [d[k] for d in docs for k in ("source", "window")]
    require(
        len(docs) == r["documents"] == ev.PANEL * 2
        and len(set(keys)) == 2 * len(docs)
        and all(re.fullmatch("[0-9a-f]{64}", key) for key in keys),
        "documents",
    )
    require(
        r["status"] == "fresh"
        and r["fresh"] is True
        and r["overlap_count"] == 0
        and not r["previous_runs"]
        and r["digest"] == gl.sf.sha("\n".join(sorted(d["source"] for d in docs)).encode())
        and r["run_id"].endswith("/" + r["lock_sha256"]),
        "reservation",
    )
    if ledger:
        gl.require_reservation(gl.LEDGER, confirmation=keys, run_id=r["run_id"])

    lengths = {
        (name, row): b if ev.paired(name, row, cutoff) else a
        for name, row, a, b in scan["rates"]
        if name
    }
    frames = model["frames"]
    order = [
        (name, row)
        for name in ev.order(index)
        if index["tensors"][name]["type"] == "Q4_K"
        for row in (
            range(0, index["tensors"][name]["shape"][1], pack.TILE) if name in pack.VOCAB else [0]
        )
    ]
    require([(name, row) for name, row, _, _ in frames] == order, "frame order")
    for name, row, n, digest in frames:
        require(
            lengths.pop((name, row)) == 4 + n and n > 0 and re.fullmatch("[0-9a-f]{64}", digest),
            "frame",
        )
    require(not lengths and re.fullmatch("[0-9a-f]{64}", model["sha256"]), "model")
    if (folder / "replay.json").exists():
        replay = read(folder, "replay")
        require(
            replay["sha256"] == model["sha256"]
            and replay["bytes"] == size
            and replay["checked_calls"] == sum(name != "token_embd.weight" for name, *_ in frames)
            and 0 <= replay["max_relative_l2"] <= 1.0e-4
            and all(
                type(replay[k]) is int and 0 <= replay[k] < 202048 for k in ("input_id", "next_id")
            ),
            "fused decode",
        )
    proof = scores["proof"]
    require(
        proof["exact_gates"] == len(proof["relative_errors"]) == 52
        and all(math.isfinite(x) and x >= 0 for x in proof["relative_errors"]),
        "gate checks",
    )
    require(
        0 <= proof["paired_input_tokens"] <= proof["input_tokens"] == len(docs) * gl.LENGTH,
        "input counts",
    )
    panels = scores["panels"]
    require(len(panels) == 2, "panels")
    checks = [check_panel(a, ev.PANEL) for a in panels]
    pooled = scores["pooled"]
    check_panel(pooled, 2 * ev.PANEL)
    for arm in ev.ARMS:
        u, v = (row[arm] for row in panels)
        require(
            pooled[arm]["per_chunk_nll"] == u["per_chunk_nll"] + v["per_chunk_nll"]
            and pooled[arm]["matches"] == u["matches"] + v["matches"]
            and math.isclose(pooled[arm]["kl"], (u["kl"] + v["kl"]) / 2, abs_tol=1.0e-10),
            "pool",
        )
    require(scores["passes_ppl"] is all(checks), "wrong verdict")
    groups = {}
    for suffix in (".1", ".h"):
        subset = [i for i, d in enumerate(docs) if d["name"].endswith(suffix)]
        require(len(subset) == ev.PANEL, "holdout mix")
        losses = [
            {"per_chunk_nll": [pooled[a]["per_chunk_nll"][i] for i in subset]} for a in ev.ARMS
        ]
        groups[suffix] = gl.ev.paired(*losses)

    return {
        "passes": all(checks),
        "by_suffix": groups,
        "bytes": size,
        "cutoff": cutoff,
        "panels": [a["metal"]["paired"]["change_percent"] for a in panels],
        "pooled": pooled["metal"]["paired"],
        "matches": pooled["metal"]["matches"],
        "top1": pooled["metal"]["top1"],
        "kl": pooled["metal"]["kl"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--ledger", action="store_true")
    args = p.parse_args()
    print(json.dumps(report(args.folder, args.ledger), indent=2))
