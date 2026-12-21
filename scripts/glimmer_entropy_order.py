"""Compare rANS thread schedules on the packaged gate and down projections."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts import glimmer_entropy_trial as trial
from scripts import glimmer_jump as jump
from scripts import glimmer_pairs as pairs
from scripts.verify_shortlist_experts import require

MODES = {
    "prefetch6": (jump.Prefetch, 6),
    "part6": (jump.ByPart, 6),
    "prefetch7": (jump.Prefetch, 7),
    "part7": (jump.ByPart, 7),
}
DUAL = {
    "prefetch": (jump.Prefetch, 6),
    "dual": (jump.Dual, 6),
    "dual32": (jump.Dual32, 6),
    "stripe": (jump.DualStripe, 6),
}
QUAD = {
    "prefetch": (jump.Prefetch, 6),
    "quad": (jump.Quad, 6),
    "extract": (jump.Extract, 6),
    "both": (jump.QuadExtract, 6),
}
LEADING = {
    "prefetch": (jump.Prefetch, 6),
    "leading": (jump.Leading, 6),
    "part": (jump.LeadingPart, 6),
    "wide": (jump.Leading128, 6),
}
PAIRS = {
    "prefetch": (jump.Prefetch, 6),
    "pairs": (pairs.Pairs, 6),
    "short": (pairs.Pairs, 4),
    "long": (pairs.Pairs, 7),
}
NAMES = ("blk.0.ffn_gate.weight", "blk.0.ffn_down.weight")


def order(i, modes=MODES):
    codes = dict(zip(trial.groups.ORDERS[0], modes, strict=True))
    return [codes[j] for j in trial.groups.ORDERS[i % 4]]


def projection(reader, name, modes=MODES):
    width = reader.index["tensors"][name]["shape"][0]
    frames = list(reader.read(name))
    src = SimpleNamespace(packets={name: reader.packets[name, 0]})
    x = torch.linspace(-1, 1, width, device="mps")
    ref = reader.apply(trial.gm.Metal(), name, x=x)
    items = {}
    record = {"projection": {}, "trials": []}
    for key, (cls, span) in modes.items():
        gpu = cls(span)
        gpu.reserve(src)
        p = gpu.projection(frames, width, None)
        out = gpu.dot(p, x)
        gpu.check()
        err = float((out - ref).norm() / ref.norm())
        require(err < 1e-4, "projection parity")
        record["projection"][key] = {"bytes": p.nbytes, "relative_l2": err}
        items[key] = gpu, p
    for i in range(12):
        row = {"order": order(i, modes)}
        for key in row["order"]:
            gpu, p = items[key]
            torch.mps.synchronize()
            start = time.perf_counter()
            for _ in range(4):
                gpu.dot(p, x)
            gpu.check()
            torch.mps.synchronize()
            row[key] = (time.perf_counter() - start) / 4
        record["trials"].append(row)
    return record


def audit(record, model, modes=MODES):
    require(record["sha256"] == model["sha256"], "schedule checkpoint")
    medians = {}
    for name in NAMES:
        row = record[name]
        require(
            set(row["projection"]) == set(modes)
            and all(0 <= p["relative_l2"] < 1e-4 for p in row["projection"].values())
            and len(row["trials"]) == 12,
            "projection parity",
        )
        for i, t in enumerate(row["trials"]):
            require(
                t["order"] == order(i, modes) and all(0 < t[key] < math.inf for key in modes),
                "schedule order or timing",
            )
        medians[name] = {k: statistics.median(t[k] for t in row["trials"]) for k in modes}
    return medians


@torch.inference_mode()
def compare(folder, out, modes=MODES):
    trial.race.gl.glimmer_archive.entropy._destination(out)
    reader = trial.race.mix.Reader(folder)
    record = {"sha256": reader.receipt["sha256"]}
    for name in NAMES:
        trial.bench.memory_ok(folder)
        record[name] = projection(reader, name, modes)
        trial.race.release()
    result = audit(record, reader.receipt, modes)
    trial.race.gl.write(out, record)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    group = p.add_mutually_exclusive_group()
    for name, modes in (("dual", DUAL), ("quad", QUAD), ("leading", LEADING), ("pairs", PAIRS)):
        group.add_argument("--" + name, action="store_const", dest="modes", const=modes)
    a = p.parse_args()
    compare(a.folder, a.out, a.modes or MODES)
