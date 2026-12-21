"""One-checkpoint, one-cache-at-a-time Glimmer Metal speed and memory comparison."""

import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path

import torch

from scripts import glimmer_command as command
from scripts import glimmer_compact as compact
from scripts import glimmer_fast as fast
from scripts import glimmer_metal_decode as dec
from scripts import glimmer_mixed as mix
from scripts import glimmer_resident as resident
from scripts import glimmer_speed as speed
from scripts import glimmer_study as gl
from scripts import glimmer_verify as verify
from scripts.verify_shortlist_experts import require


def memory():
    torch.mps.synchronize()
    return {
        "tensors": torch.mps.current_allocated_memory(),
        "driver": torch.mps.driver_allocated_memory(),
    }


def release():
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()


def load(reader, backend, *, monitor=None):
    release()
    before = memory()
    start = time.perf_counter()
    gpu = backend()
    session = speed.Session(reader, gpu, True, monitor=monitor)
    setup = time.perf_counter() - start
    result = {
        "load_seconds": setup,
        "before": before,
        "after_load": memory(),
        "cache_bytes": session.bytes(),
        "trials": [],
    }
    return session, result


def native(session, bridge, ids, n, reference):
    step = command.Native(session, fast.Incremental(len(ids) + n), bridge)
    try:
        return session.run(ids, n, reference, stepper=step)[0]
    finally:
        step.close()


def bench(reader, path, ids, n, repeats, reference, kind):
    session, block = load(
        reader,
        {"control": fast.Fast, "entropy": resident.Entropy, "compact": compact.Compact}[kind],
    )
    if kind == "entropy":
        n = min(n, 3)
        repeats = 1
    if kind == "compact":
        bridge = command.commands()
        native(session, bridge, ids, 1, reference)
    if kind != "entropy":
        session.run(ids, 1, reference, grouped=True)
    for i in range(repeats):
        order = (
            ["grouped", "native"]
            if kind == "compact"
            else ["entropy" if kind == "entropy" else "grouped"]
        )
        if i % 2:
            order.reverse()
        trial = {"order": order}
        for method in order:
            if method == "native":
                sample = native(session, bridge, ids, n, reference)
            else:
                sample, logits = session.run(
                    ids,
                    n,
                    reference,
                    incremental=True,
                    grouped=method == "grouped",
                    record=reference is None,
                )
                if reference is None:
                    reference = logits
            trial[method] = sample
            print(
                "measured",
                kind,
                method,
                i,
                sample["tokens_per_second"],
                block["cache_bytes"],
                flush=True,
            )
        block["trials"].append(trial)
        if shutil.disk_usage(reader.path).free < 6 << 30:
            raise OSError("Disk pressure")
    block["after_run"] = memory()
    block["sha256"] = reader.receipt["sha256"]
    gl.write(path, block)
    return block, reference


def compare(folder, out, n=64, repeats=4):
    if not 1 <= n <= 256 or not 1 <= repeats <= 8:
        raise ValueError("Invalid trial count")
    out.mkdir()
    with torch.inference_mode():
        reader = mix.Reader(folder)
        ids = dec.Packed.tokenize(reader, "Hello")
        reference = None
        for k in ("control", "entropy", "compact"):
            _, reference = bench(reader, out / (k + ".json"), ids, n, repeats, reference, k)
            release()
        gl.write(out / "race.json", audit(out, reader.receipt))
        print((out / "race.json").read_text())


def audit(out, model):
    proof = {}
    baseline = None
    for kind in ("control", "entropy", "compact"):
        record = json.loads((out / (kind + ".json")).read_bytes())
        require(record["sha256"] == model["sha256"] and record["trials"], "speed identity")
        require(
            0
            < record["cache_bytes"]
            <= record["after_load"]["tensors"]
            <= record["after_load"]["driver"],
            "memory accounting",
        )
        totals = {}
        for i, trial in enumerate(record["trials"]):
            order = (
                ["grouped", "native"]
                if kind == "compact"
                else ["entropy" if kind == "entropy" else "grouped"]
            )
            if i % 2:
                order.reverse()
            require(trial["order"] == order, "benchmark order")
            for method in order:
                row = trial[method]
                verify.check_time(row)
                if baseline is None:
                    baseline = row
                    repeats = len(record["trials"])
                else:
                    length = len(row["decode_seconds"])
                    require(
                        row["prompt"] == baseline["prompt"]
                        and row["ids"] == baseline["ids"][: length + 1]
                        and len(row["relative_l2"]) == len(row["prompt"]) + length
                        and all(math.isfinite(e) and 0 <= e < 0.001 for e in row["relative_l2"]),
                        "speed parity",
                    )
                    if kind != "entropy":
                        require(
                            row["ids"] == baseline["ids"] and len(record["trials"]) == repeats,
                            "repeat coverage",
                        )
                totals.setdefault(method, []).extend(row["decode_seconds"])
        proof[kind] = {
            "cache_bytes": record["cache_bytes"],
            "driver_after_run": record["after_run"]["driver"],
            "tensors_after_load": record["after_load"]["tensors"],
            "load_seconds": record["load_seconds"],
            "tokens_per_second": {k: len(v) / sum(v) for k, v in totals.items()},
        }
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--repeats", type=int, default=4)
    a = p.parse_args()
    compare(a.folder, a.out, a.steps, a.repeats)
