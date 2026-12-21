"""Compare Metal projection and attention kernels on identical growing KV states."""

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import torch

from scripts import glimmer_command as cmd
from scripts import glimmer_compact as compact
from scripts import glimmer_groups as groups
from scripts import glimmer_race as race
from scripts import glimmer_sustained as sustained
from scripts import glimmer_tune as tune
from scripts.verify_shortlist_experts import require

# Reuse the earlier balanced order. Every candidate runs first equally often.
CONFIG = {
    "arena64": (False, 64),
    "arena128": (False, 128),
    "split64": (True, 64),
    "split128": (True, 128),
}
ADAPTIVE = {
    "arena64": (False, 64),
    "adaptive": (False, 64),
    "adaptive-dot": (False, 64),
    "adaptive-split": (True, 64),
}
UNIFORM = {
    key: (False, 64) for key in ("uniform", "uniform-two", "uniform-four", "uniform-four-bytes")
}
PARALLEL = {
    "uniform-four": (False, 64),
    "uniform-split": (True, 64),
    "uniform-two-split": (True, 64),
    "uniform-four-split": (True, 64),
}
MASKS = {
    "uniform-four-split": (True, 64),
    "masked": (True, 64),
    "masked-two": (True, 64),
    "masked-wide": (True, 128),
}
CHUNK = 32
STEPS = 512
# Reference receipt, arms, number of steps. Reuse the same resident layout
# for every arm within a comparison and allocate independent KV caches.
STUDIES = {
    "paired": ("arena", CONFIG, STEPS),
    "adaptive": ("arena", ADAPTIVE, 128),
    "uniform": ("uniform", UNIFORM, 128),
    "parallel": ("uniform-four", PARALLEL, 256),
    "masks": ("uniform-four", MASKS, 256),
}


def filename(study):
    return "paired.json" if study == "paired" else f"{study}-race.json"


def order(i, config=CONFIG):
    codes = dict(zip(groups.ORDERS[0], config, strict=True))
    return [codes[x] for x in groups.ORDERS[i % len(groups.ORDERS)]]


def rate(times):
    return len(times) / sum(times)


def verify(block, ref, model, *, study="paired"):
    reference, config, steps = STUDIES[study]
    baseline = next(iter(config))
    sustained.check(ref, model)
    prompt = ref["step"]["prompt"]
    tokens = ref["step"]["ids"]
    require(
        ref["mode"] == reference
        and len(tokens) == STEPS + 1
        and block["sha256"] == ref["sha256"]
        and block["cache_bytes"] == ref["cache_bytes"]
        and block["prompt"] == prompt
        and len(block["trials"]) == steps // CHUNK,
        "paired identity",
    )
    for i, trial in enumerate(block["trials"]):
        require(trial["order"] == order(i, config), "paired order")
        first = i * CHUNK + 1
        for key in config:
            row = trial[key]
            ts = row["seconds"]
            require(
                len(ts) == CHUNK
                and all(0 < t < math.inf for t in ts)
                and row["ids"] == tokens[first : first + CHUNK]
                and 0 <= row["max_relative_l2"] < 0.001
                and (key != baseline or row["max_relative_l2"] == 0),
                "paired timing or logits",
            )
    rates = {}
    for key in config:
        parts = [r[key]["seconds"] for r in block["trials"]]
        rates[key] = {
            "tokens_per_second": rate([t for chunk in parts for t in chunk]),
            "windows": [rate(parts[i] + parts[i + 1]) for i in range(0, len(parts), 2)],
            "faster_than_base": sum(
                sum(t[key]["seconds"]) < sum(t[baseline]["seconds"]) for t in block["trials"]
            ),
            "max_relative_l2": max(r[key]["max_relative_l2"] for r in block["trials"]),
        }
    return rates


@torch.inference_mode()
def measure(folder, path, ref, model, *, study="paired"):
    reference, config, steps = STUDIES[study]
    baseline = next(iter(config))
    race.gl.glimmer_archive.entropy._destination(path)
    sustained.memory_ok(folder)
    reader = race.mix.Reader(folder)
    require(reader.receipt == model, "wrong model")
    sustained.check(ref, model)
    prompt = race.dec.Packed.tokenize(reader, "Hello")
    require(
        ref["step"]["prompt"] == prompt and len(ref["step"]["ids"]) == STEPS + 1, "wrong prefix"
    )
    uniform = reference.startswith("uniform")
    session, block = race.load(reader, compact.Uniform if uniform else compact.Arena)
    bridge = cmd.commands()
    block.update(sha256=model["sha256"], prompt=prompt)
    with contextlib.ExitStack() as stack:
        decoders = {}
        for key, (split, width) in config.items():
            if uniform:
                session.gpu = compact.NATIVE[key.removesuffix("-wide")]()
            elif study == "adaptive" and key != baseline:
                variant = compact.AdaptiveDot if key == "adaptive-dot" else compact.Adaptive
                session.gpu = variant()
            state = race.fast.Incremental(len(prompt) + STEPS)
            step = cmd.Native(session, state, bridge, split=split, projection_threads=width)
            stack.callback(step.close)
            decoders[key] = step
            for pos, token in enumerate(prompt):
                out = step(token, pos).cpu()
            require(int(out.argmax()) == ref["step"]["ids"][0], "wrong first token")
        for i in range(steps // CHUNK):
            sustained.memory_ok(folder)
            trial = {"order": order(i, config)}
            logits = {}
            for key in trial["order"]:
                step = decoders[key]
                row = trial[key] = {"seconds": [], "ids": []}
                scores = []
                # Equalise the file-backed embedding cache before each arm.
                session.lookup.hot.clear()
                token = ref["step"]["ids"][i * CHUNK]
                for j in range(CHUNK):
                    pos = len(prompt) + i * CHUNK + j
                    start = time.perf_counter()
                    out = step(token, pos).cpu()
                    require(bool(torch.isfinite(out).all()), "nonfinite logits")
                    token = int(out.argmax())
                    elapsed = time.perf_counter() - start
                    row["seconds"].append(elapsed)
                    row["ids"].append(token)
                    scores.append(out)
                logits[key] = torch.stack(scores)
            base = logits[baseline]
            scale = base.norm(dim=1).clamp_min(1.0e-20)
            for key, scores in logits.items():
                trial[key]["max_relative_l2"] = float(((scores - base).norm(dim=1) / scale).max())
            block["trials"].append(trial)
            print(i, {k: round(rate(trial[k]["seconds"]), 2) for k in config}, flush=True)
        block["after_run"] = race.memory()
    race.gl.write(path, block)
    return verify(block, ref, model, study=study)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("speed", type=Path)
    p.add_argument("--verify", action="store_true")
    variants = p.add_mutually_exclusive_group()
    p.set_defaults(study="paired")
    for name in STUDIES.keys() - {"paired"}:
        variants.add_argument("--" + name, dest="study", action="store_const", const=name)
    args = p.parse_args()
    model = tune.read(args.folder / "model.json")
    ref = tune.read(args.speed / (STUDIES[args.study][0] + ".json"))
    path = args.speed / filename(args.study)
    proof = (
        verify(tune.read(path), ref, model, study=args.study)
        if args.verify
        else measure(args.folder, path, ref, model, study=args.study)
    )
    print(json.dumps(proof, indent=2))
