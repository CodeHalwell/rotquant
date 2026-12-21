"""Replay isolated training and development generations to collect causal Glimmer states."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_draft_data as data
from scripts import glimmer_kv as kv
from scripts import glimmer_spec as spec
from scripts.glimmer_trials import chat, cmd, compact, gl, race, sample
from scripts.verify_shortlist_experts import require

PREV = Path("research/results/glimmer_draft_2026_12_20")
DIM = 6656


def traces(source):
    raw = source.read_bytes()
    fit = json.loads((PREV / "draft.fit.json").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == fit["trace_sha256"], "wrong training trace")
    trace = json.loads(raw)
    require(trace["sha256"] == fit["sha256"] and trace["kv_bits"] == 8, "wrong target")
    names = [(r["prompt"], r["split"]) for r in trace["rows"]]
    require(
        names == [(s, "train") for s in data.TRAIN] + [(s, "dev") for s in data.DEV], "wrong split"
    )
    return trace, fit["trace_sha256"]


@torch.inference_mode()
def collect(folder, source, run, out):
    gl.glimmer_archive.entropy._destination(out)
    run.mkdir(exist_ok=False)
    trace, digest = traces(source)
    sample(folder)
    reader = race.mix.Reader(folder)
    require(trace["sha256"] == reader.receipt["sha256"], "wrong checkpoint")
    session, stats = race.load(reader, compact.UniformFour)
    bridge = cmd.commands()
    stats.update(sha256=trace["sha256"], trace_sha256=digest, kv_bits=8, layers=[36, 52])
    for index, r in enumerate(trace["rows"]):
        sample(folder)
        ids = r["ids"]
        targets = [x[0] for x in r["trace"]]
        tokens = [ids[-1], *targets[:-1]]
        state = kv.Packed(len(ids) - 1 + len(tokens), 8)
        chat.glimmer_prefill.prefill(session, state, ids[:-1])
        torch.mps.synchronize()
        torch.mps.empty_cache()
        states = np.empty((len(tokens), 2, DIM), dtype=np.float16)
        with contextlib.ExitStack() as stack:
            steps = {}
            offset = 0
            while offset < len(tokens):
                width = 4 if len(tokens) - offset >= 4 else 1
                if width not in steps:
                    step = cmd.Native(
                        session,
                        state,
                        bridge,
                        batch=width,
                        capture_mid=True,
                        projection_threads=128 if width == 4 else 64,
                    )
                    stack.callback(step.close)
                    steps[width] = step
                step = steps[width]
                block = tokens[offset : offset + width]
                scores = step(block if width > 1 else block[0], len(ids) - 1 + offset).cpu()
                require(
                    spec.greedy(scores) == targets[offset : offset + width], "teacher replay drift"
                )
                for layer, x in enumerate((step.mid, step.y)):
                    states[offset : offset + width, layer] = x.reshape(width, DIM).cpu().numpy()
                offset += width
        require(np.isfinite(states).all(), "bad hidden state")
        path = run / f"{index:02d}.npy"
        with path.open("xb") as f:
            np.save(f, states, allow_pickle=False)
        host = sample(folder)
        stats["trials"].append(
            {
                "index": index,
                "split": r["split"],
                "tokens": len(tokens),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
                "host": host,
            }
        )
        print(index, r["split"], len(tokens), host["free"], flush=True)
        del steps, step, x, scores, state
    gl.write(out, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "source", "run", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    collect(a.folder, a.source, a.run, a.out)
