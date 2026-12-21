"""Screen exact Metal verification kernels on a development trace before timing chats."""

import argparse
import contextlib
import json
import math
import statistics
import time
from pathlib import Path

import torch

from scripts import glimmer_draft_data as data
from scripts import glimmer_kv as kv
from scripts.glimmer_trials import chat, cmd, compact, gl, race, sample
from scripts.verify_shortlist_experts import require

CANDIDATES = [(v, 64) for v in cmd.VARIANTS] + [("base", 32), ("base", 128)]


def select(rows):
    require(
        [(x["width"], x["rep"], x["variant"], x["threads"]) for x in rows]
        == [
            (width, rep, key, threads)
            for width in (1, 2, 4)
            for rep in (0, 1)
            for key, threads in CANDIDATES[:: 1 if rep == 0 else -1]
        ]
        and all(
            type(r["exact"]) is bool
            and r["host"]["free"] >= 6 << 30
            and all(0 < t < math.inf for t in r["seconds"])
            for r in rows
        ),
        "invalid kernel screen",
    )
    choices = []
    for width in (1, 2, 4):
        costs = {}
        for key, threads in CANDIDATES:
            group = [
                x for x in rows if (x["width"], x["variant"], x["threads"]) == (width, key, threads)
            ]
            require(
                len(group) == 2 and all(len(r["seconds"]) == 16 // width for r in group),
                "incomplete kernel screen",
            )
            if all(r["exact"] for r in group):
                costs[key, threads] = statistics.median([t for r in group for t in r["seconds"]])
        require(("base", 64) in costs, "inconsistent verifier baseline")
        best = min(costs, key=costs.get)
        # Keep the existing code where timing differences are marginal.
        if costs[best] >= 0.97 * costs["base", 64]:
            best = "base", 64
        choices.append(
            {
                "width": width,
                "variant": best[0],
                "threads": best[1],
                "seconds": costs[best],
                "base": costs["base", 64],
            }
        )
    return choices


@torch.inference_mode()
def run(folder, source, out):
    gl.glimmer_archive.entropy._destination(out)
    trace = json.loads(source.read_bytes())
    row = next(r for r in trace["rows"] if r["prompt"] == data.DEV[0] and r["split"] == "dev")
    before = sample(folder)
    reader = race.mix.Reader(folder)
    require(
        reader.receipt["sha256"] == trace["sha256"] and trace["kv_bits"] == 8, "teacher mismatch"
    )
    session, stats = race.load(reader, compact.UniformFour)
    bridge = cmd.commands()
    ids = row["ids"]
    tokens = [ids[-1], *[a[0] for a in row["trace"]]]
    states = kv.Packed(len(ids) - 1 + 16, 8)
    chat.glimmer_prefill.prefill(session, states, ids[:-1])
    torch.mps.synchronize()
    torch.mps.empty_cache()
    stats.update(sha256=trace["sha256"], prompt=row["prompt"], kv_bits=8, host=before)
    for width in (1, 2, 4):
        with contextlib.ExitStack() as stack:
            steps = {}
            for k, threads in CANDIDATES:
                step = cmd.Native(
                    session, states, bridge, batch=width, variant=k, projection_threads=threads
                )
                stack.callback(step.close)
                steps[k, threads] = step
                step(tokens[0] if width == 1 else tokens[:width], len(ids) - 1).cpu()
            for rep in range(2):
                for key, threads in CANDIDATES[:: 1 if rep == 0 else -1]:
                    step = steps[key, threads]
                    seconds, outputs = [], []
                    for i in range(0, 16, width):
                        t = time.perf_counter()
                        scores = (
                            step(
                                tokens[i] if width == 1 else tokens[i : i + width], len(ids) - 1 + i
                            )
                            .cpu()
                            .reshape(width, -1)
                        )
                        require(bool(torch.isfinite(scores).all()), "nonfinite verifier")
                        scores.argmax(-1)
                        seconds.append(time.perf_counter() - t)
                        outputs.append(scores)
                    scores = torch.cat(outputs)
                    if not stats["trials"]:
                        reference = scores
                        require(
                            reference.argmax(-1).tolist() == tokens[1:17], "dev replay mismatch"
                        )
                    exact = torch.equal(reference, scores)
                    stats["trials"].append(
                        {
                            "width": width,
                            "variant": key,
                            "threads": threads,
                            "rep": rep,
                            "exact": exact,
                            "seconds": seconds,
                            "host": sample(folder),
                        }
                    )
                    print(
                        width,
                        key,
                        threads,
                        rep,
                        exact,
                        round(statistics.median(seconds) * 1000, 2),
                        flush=True,
                    )
    stats["selected"] = select(stats["trials"])
    gl.write(out, stats)
    print(stats["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.folder, args.source, args.out)
