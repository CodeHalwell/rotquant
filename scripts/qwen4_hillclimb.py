"""Run the fixed 15/18/20.75 GB Qwen4 comparison from an audited 40-layer cache."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.optimise_qwen4_prefix import sha, write
from scripts.optimise_qwen4_small import LOCK
from scripts.qwen4_confirm import EXTRA
from scripts.qwen4_small_compare import SOURCE

# Freeze candidate bytes and sensitivity shrinkage before scoring.
PLANS = [
    {"name": "under18", "target": 18000000000, "table": "medium", "body": "body55", "prior": 0.36},
    {"name": "under15", "target": 15000000000, "table": "small", "body": "body55", "prior": 0.42},
    {
        "name": "under2075",
        "target": 20750000000,
        "table": "medium",
        "body": "body66",
        "prior": 0.32,
    },
]
NAMES = ("e18", "e15", "e20")


def steps(cache, work, baseline, extra):
    aux = work / "aux"
    args = ["--cache", cache, "--work", aux]
    yield ["scripts.qwen4_small_aux", "tables", *args]
    for b in ("5", "6"):
        yield ["scripts.qwen4_small_aux", "body", *args, "--bits", b, "--vocab-bits", b]
    yield ["scripts.qwen4_small_fit", "--cache", cache, "--work", work / "banks"]
    yield [
        "scripts.qwen4_small_allocate",
        "--cache",
        cache,
        "--work",
        work,
        "--specs",
        json.dumps(PLANS),
    ]
    yield [
        "scripts.qwen4_confirm",
        "teacher",
        "--cache",
        cache,
        "--records",
        extra,
        "--output",
        work / "extra.safetensors",
    ]
    for name, plan in zip(NAMES, PLANS, strict=True):
        yield [
            "scripts.optimise_qwen4_small",
            "--cache",
            cache,
            "--trial",
            work / plan["name"],
            "--baseline",
            baseline,
            "--output",
            work / name,
            "--confirm",
            work / "extra.safetensors",
        ]


def validate(cache, baseline, extra):
    if sha(cache / "sources.json") != SOURCE or sha(baseline / "lock.json") != LOCK:
        raise ValueError("Expected frozen source and reference manifests")
    ref = json.loads((baseline / "lock.json").read_bytes())
    if sha(baseline / "teacher.safetensors") != ref["teacher"]["sha256"] or sha(extra) != EXTRA:
        raise ValueError("Frozen teacher or confirmation windows changed")


def run(cache, work, baseline, extra):
    validate(cache, baseline, extra)
    work.mkdir(parents=True)
    write(work / "plans.json", PLANS)
    env = dict(os.environ, HF_HUB_OFFLINE="1", ROTQUANT_DISABLE_FAST_HADAMARD="1")
    for argv in steps(cache, work, baseline, extra):
        subprocess.run([sys.executable, "-u", "-m", *argv], env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "work", "baseline", "extra"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
