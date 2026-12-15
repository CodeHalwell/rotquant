"""Fresh prompts for the frozen first-block study. No fitting or recipe selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import __version__ as transformers_version

from rotquant.auto_bank import VariantBank
from rotquant.auto_calibration import _seed
from rotquant.auto_search import fingerprint
from scripts.probe_qwen38_block import (
    CALIBRATION,
    HELD_OUT,
    MODEL,
    PREFIX,
    REVISION,
    SITES,
    _forward,
    _load,
    _Rows,
    _score,
)

LOCK = "5dbb2f4d81c56acac6bab5f1d74589eae39fc4b8bc3388fa153814c99ad7165e"
FRESH = [
    "The road was wet after a night of rain. We had to go back on foot.",
    "If a shop has ten red books and we buy four, how many are left?",
    "I asked her to send the full report to my team before the end of the day.",
    "Write a short note to a friend who has just moved to a new city.",
    "The blue car was behind the red bus. Can you tell me what was in front?",
    "List two reasons why the price of a stock may go down in one day.",
    "At the start of a game I have five cards. What if I get three more?",
    "We need a plan for the next two weeks that will keep the cost low.",
    "To start a new project, first make a list of the things you will need.",
    "Can you tell me why we see the sun in the day and the stars at night?",
    "As soon as they got home they put the food on the table.",
    "In the last year our small team has taken on more work than ever before.",
    "I am looking for a book about how the world has changed over time.",
    "If the meeting starts at three and takes one hour, when does it end?",
    "She was about to open the door when she saw a light in the room.",
    "Can you write a short story about a dog who wants to see the sea?",
]


@torch.no_grad()
def replay(cache, lock):
    torch.set_num_threads(4)
    data = lock.read_bytes()
    if hashlib.sha256(data).hexdigest() != LOCK:
        raise ValueError("expected the frozen hybrid study")
    source = json.loads(data)
    if set(FRESH).intersection(CALIBRATION + HELD_OUT) or len(set(FRESH)) != len(FRESH):
        raise ValueError("overlap with prior examples")
    layer, calibration, held = _load(cache, False, held_prompts=FRESH)
    expected = _forward(layer, held)
    bank = VariantBank(
        cache / "block0-packs",
        fingerprint(
            [REVISION, calibration[2], "block0-v1", torch.__version__, transformers_version]
        ),
    )
    lengths = [len(ids) for ids in held[2]]
    modules = {site: layer.get_submodule(site) for site in SITES}
    installed = {}
    results = {}
    for arm in (
        "t1024",
        "w2",
        "w2_hybrid",
        "w3",
        "w3_scalar",
        "w3_hybrid",
        "prior_w34",
        "w34_hybrid",
    ):
        row = source["results"][arm]
        for site, label in row["recipe"].items():
            if installed.get(site) == label:
                continue
            width = modules[site].in_features
            chunk = 512 if width > 6144 else 1024
            keys = []
            seed = _seed(PREFIX + site, 0, 0)
            for i, _ in enumerate(range(0, modules[site].out_features, chunk)):
                name = f"{site}.{i}"
                if label.startswith("t"):
                    v = bank.lookup_ternary(name, seed=seed, block=int(label[1:]))
                else:
                    records = bank.lookup(
                        name, (int(label[1:]),), seed=seed, group_size=128, gptq=False
                    )
                    v = records[0] if records else None
                if v is None:
                    raise FileNotFoundError(f"missing fitted variant {name} {label}")
                keys.append(v)
            if (
                fingerprint([v.key for v in keys])
                != source["projection_scores"][site][label]["tiles_sha256"]
            ):
                raise ValueError("tile identity mismatch")
            layer.set_submodule(site, _Rows(bank.load(v) for v in keys).eval())
            installed[site] = label
        actual = _forward(layer, held)
        results[arm] = {
            "tensor_bytes": row["tensor_bytes"],
            **_score(actual, expected),
            "prompt_relative_mse": [
                _score(a, b)["relative_mse"]
                for a, b in zip(actual.split(lengths), expected.split(lengths))
            ],
        }
        print(arm, results[arm]["relative_mse"], flush=True)
    return {
        "model": MODEL,
        "revision": REVISION,
        "layer": 0,
        "scope": "First block only. Natural-language prompts limited to cached embedding IDs 11–14367.",
        "source_study_sha256": LOCK,
        "prompts": FRESH,
        "tokens": sum(lengths),
        "token_ids": held[2],
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--lock", type=Path, default=Path("research/results/qwen38_27b_hybrid_2026_12_12.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    result = replay(args.cache, args.lock)
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
