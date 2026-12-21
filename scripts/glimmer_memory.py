"""Measure the resident Glimmer rANS decoder with consolidated Metal allocations."""

import argparse
import json
from pathlib import Path

import torch

from scripts import glimmer_race as race
from scripts import glimmer_resident as resident
from scripts import glimmer_study as gl
from scripts.verify_shortlist_experts import require


def measure(folder, dest):
    with torch.inference_mode():
        reader = race.mix.Reader(folder)
        session, record = race.load(reader, resident.Slabs)
        if session.gpu.sizes or session.gpu.cursor != session.gpu.slab.numel():
            raise ValueError("Incomplete Metal buffer")
        ids = race.dec.Packed.tokenize(reader, "Hello")
        row, _ = session.run(ids, 3, incremental=True)
        record.update(sha256=reader.receipt["sha256"], sample=row, after_run=race.memory())
        gl.write(dest, record)
        print(record)


def audit(out):
    record = json.loads((out / "slabs.json").read_bytes())
    ref = json.loads((out / "entropy.json").read_bytes())
    row = record["sample"]
    race.verify.check_time(row)
    direct = ref["trials"][0]["entropy"]
    require(
        record["sha256"] == ref["sha256"]
        and row["prompt"] == direct["prompt"]
        and row["ids"] == direct["ids"]
        and 0 < record["cache_bytes"] == ref["cache_bytes"]
        and record["cache_bytes"]
        <= record["after_run"]["tensors"]
        <= record["after_run"]["driver"],
        "entropy slabs",
    )
    return record["after_run"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    measure(a.folder, a.report)
