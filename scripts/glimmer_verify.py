"""Verify mixed-precision checkpoint, reserved passage splits and paired score receipts."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from scripts import glimmer_confirm as cf
from scripts import glimmer_languages as lang
from scripts import glimmer_mixed as mix
from scripts import glimmer_report as gr
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl
from scripts.verify_shortlist_experts import require


def check_split(lock, r, ledger=False):
    held = lock["documents"]
    docs = lock["dev"] + held
    keys = gs.keys(docs)
    require(
        len(held) == 2 * cf.PANEL == r["documents"]
        and len(lock["dev"]) == gs.DEV
        and len(keys) == len(set(keys))
        and all(re.fullmatch("[0-9a-f]{64}", s) for s in keys),
        "duplicate or incomplete documents",
    )
    require(
        lock["panels"] == [cf.PANEL] * 2
        and lock["threshold"] == 2
        and lock["length"] == lang.LENGTH
        and tuple(lock["languages"]) == lang.LANGS
        and lock["revision"] == lang.REVISION,
        "policy",
    )
    require(
        all(doc["lang"] == lang.LANGS[i % len(lang.LANGS)] for i, doc in enumerate(docs)),
        "language balance",
    )
    digest = gl.sf.sha(
        "\n".join(sorted(d[k] for d in held for k in ("source", "passage"))).encode()
    )
    require(
        r["digest"] == digest
        and r["fresh"] is True
        and r["overlap_count"] == 0
        and r["status"] == "fresh"
        and not r["previous_runs"]
        and r["run_id"].endswith("/" + r["lock_sha256"]),
        "reservation",
    )
    if ledger:
        gl.require_reservation(gl.LEDGER, confirmation=gs.keys(held), run_id=r["run_id"])


def check_metrics(m):
    n = cf.PANEL * 2
    require(
        np.shape(m["nll"]) == (2, n) and np.shape(m["kl"]) == (n,) and len(m["matches"]) == n,
        "score coverage",
    )
    require(
        all(type(a) is int and 0 <= a <= lang.LENGTH // 2 for a in m["matches"])
        and all(math.isfinite(k) and k >= -1.0e-6 for k in m["kl"]),
        "invalid fidelity scores",
    )
    require(np.min(m["nll"]) >= 0 and np.isfinite(m["nll"]).all(), "invalid losses")
    return cf.analyse(m)


def check_model(m, plan):
    scan = gr.read(mix.BASE.parent, "scan")
    require(
        m["source"] == gl.hub.load(gl.KEY)["sha256"]
        and m["cutoff"] == plan["cutoff"]
        and m["end"] == mix.pack.END
        and m["format"] == mix.MAGIC[:-1].decode()
        and m["sha256"] == plan["sha256"]
        and re.fullmatch("[0-9a-f]{64}", m["sha256"]),
        "wrong model",
    )
    require(
        m["base_bytes"] == dict(scan["ladder"])[m["cutoff"]]
        and m["bytes"] == m["base_bytes"] - sum(layer["saved"] for layer in m["layers"])
        and 0 < m["bytes"] <= mix.TARGET,
        "size",
    )
    require(len(m["layers"]) == len(plan["masks"]) == 52, "layers")
    for layer, bits in zip(m["layers"], plan["masks"], strict=True):
        require(mix.unpack_mask(bits).sum(1).tolist() == layer["rows"], "row counts")


def check_time(row):
    times = row["decode_seconds"]
    require(
        len(times) > 0
        and len(times) + 1 == len(row["ids"])
        and 0 < len(row["prompt"]) == len(row["prompt_seconds"])
        and all(math.isfinite(t) and t > 0 for t in times + row["prompt_seconds"])
        and math.isclose(len(times) / sum(times), row["tokens_per_second"]),
        "token timing",
    )


def speed(m, r):
    cold, hot = r["direct"], r["cached"]
    require(
        r["sha256"] == m["sha256"]
        and cold["prompt"] == hot["prompt"]
        and hot["ids"][: len(cold["ids"])] == cold["ids"],
        "decode parity",
    )
    require(
        len(hot["relative_l2"]) == len(cold["prompt"]) + len(cold["decode_seconds"])
        and all(0 <= a < 0.001 for a in hot["relative_l2"]),
        "logit parity",
    )
    fused = r["incremental"]
    require(
        fused["ids"] == hot["ids"]
        and fused["prompt"] == hot["prompt"]
        and len(fused["relative_l2"]) == len(hot["prompt"]) + len(hot["decode_seconds"])
        and all(0 <= a < 0.001 for a in fused["relative_l2"]),
        "incremental parity",
    )
    for row in cold, hot, fused:
        check_time(row)
    return {
        "direct": cold["tokens_per_second"],
        "cached": hot["tokens_per_second"],
        "incremental": fused["tokens_per_second"],
        "cache_bytes": r["cache_bytes"],
    }


def matched(base, run):
    require(
        run["sha256"] == base["sha256"]
        and run["cache_bytes"] == base["cache_bytes"]
        and 1 <= len(run["trials"]) <= 8,
        "benchmark identity",
    )
    ref = base["incremental"]
    times = {"incremental": [], "grouped": []}
    for i, trial in enumerate(run["trials"]):
        order = list(times)[::-1] if i % 2 else list(times)
        require(trial["order"] == order, "comparison order")
        for j, name in enumerate(order):
            row = trial[name]
            check_time(row)
            require(
                row["prompt"] == ref["prompt"]
                and row["ids"] == ref["ids"]
                and len(row["relative_l2"]) == j * (len(row["prompt"]) + len(row["decode_seconds"]))
                and all(0 <= e < 0.001 for e in row["relative_l2"]),
                "repeat parity",
            )
            times[name].extend(row["decode_seconds"])
    return {key: len(v) / sum(v) for key, v in times.items()}


def check_chat(base, chat, paired):
    require(
        chat["sha256"] == base["sha256"]
        and chat["cache_bytes"] == base["cache_bytes"]
        and chat["chats"],
        "chat identity",
    )

    def timed(row):
        ts = row["decode_seconds"]
        require(
            row["generated_tokens"] == len(ts) + 1
            and row["prompt_tokens"] > 0
            and row["prompt_tokens"] + len(ts) <= 2048
            and all(0 < t < math.inf for t in ts + [row["first_token_seconds"]])
            and (
                math.isclose(len(ts) / sum(ts), row["tokens_per_second"])
                if ts
                else row["tokens_per_second"] is None
            ),
            "chat timing",
        )

    result = []
    for i, row in enumerate(chat["chats"]):
        timed(row)
        if paired:
            other = row["serial"]
            timed(other)
            require(
                row["batched"] is True
                and other["batched"] is False
                and row["batch_first"] is (i % 2 == 0)
                and all(
                    re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("input_sha256", "output_sha256")
                )
                and all(
                    row[k] == other[k]
                    for k in (
                        "input_sha256",
                        "output_sha256",
                        "prompt_tokens",
                        "generated_tokens",
                        "answer",
                        "stop",
                    )
                ),
                "prefill parity",
            )
        result.append(row["tokens_per_second"])
    return result


def report(folder, ledger=False, checkpoint=None):
    model, plan, lock, r, s = [
        gr.read(folder, k) for k in ("model", "masks", "lock", "reservation", "scores")
    ]
    require(
        gl.ev.digest(folder / "lock.json") == s["lock_sha256"] == r["lock_sha256"]
        and gl.ev.digest(folder / "model.json") == lock["model"]
        and lock["source"] == model["source"]
        and model["sha256"] == s["sha256"],
        "receipt linkage",
    )
    check_split(lock, r, ledger)
    check_model(model, plan)
    require(
        s["exact_gates"] == len(s["layer_errors"]) == 52
        and all(0 <= e < math.inf for e in s["layer_errors"]),
        "gate coverage",
    )
    stats = check_metrics(s["documents"])
    require(stats == s["metrics"], "changed measurements")
    proof = {
        "bytes": model["bytes"],
        "pooled": stats["pooled"],
        "panels": stats["panels"],
        "passes": stats["passes"],
    }
    if checkpoint:
        require(
            checkpoint.stat().st_size == model["bytes"]
            and gl.ev.digest(checkpoint) == model["sha256"],
            "checkpoint file",
        )
    if (folder / "speed.json").exists():
        base = gr.read(folder, "speed")
        proof["speed"] = speed(model, base)
        if (folder / "grouped.json").exists():
            proof["matched"] = matched(base, gr.read(folder, "grouped"))
        for key in ("chat", "batch"):
            if (folder / (key + ".json")).exists():
                proof[key] = check_chat(base, gr.read(folder, key), key == "batch")
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--ledger", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    print(json.dumps(report(args.folder, args.ledger, args.checkpoint), indent=2))
