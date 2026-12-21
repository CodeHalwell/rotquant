"""Balanced threadgroup sweep over the tuned Glimmer native Metal projections."""

import argparse
import json
import shutil
from functools import partial
from pathlib import Path

import torch

from scripts import glimmer_chat as chat
from scripts import glimmer_command as command
from scripts import glimmer_compact as compact
from scripts import glimmer_race as race
from scripts import glimmer_tune as tune
from scripts import glimmer_verify as verify
from scripts.verify_shortlist_experts import require

# Each width appears once per position and every ordered transition occurs once.
ORDERS = ((64, 32, 256, 128), (32, 128, 64, 256), (128, 256, 32, 64), (256, 64, 128, 32))


def audit(record, control):
    ref = control["trials"][0]["grouped"]
    require(record["sha256"] == control["sha256"] and len(record["trials"]) == 4, "trial identity")
    totals = {str(k): [] for k in ORDERS[0]}
    for order, trial in zip(ORDERS, record["trials"], strict=True):
        require(tuple(trial["order"]) == order, "trial order")
        for key, times in totals.items():
            row = trial[key]
            verify.check_time(row)
            require(
                row["prompt"] == ref["prompt"]
                and row["ids"] == ref["ids"]
                and len(row["decode_seconds"]) == 64
                and len(row["relative_l2"]) == 64 + len(ref["prompt"])
                and all(0 <= e < 0.001 for e in row["relative_l2"]),
                "trial parity",
            )
            times.extend(row["decode_seconds"])
    return {key: len(v) / sum(v) for key, v in totals.items()}


@torch.inference_mode()
def sweep(folder, control, out):
    reader = race.mix.Reader(folder)
    require(reader.receipt["sha256"] == control["sha256"], "wrong checkpoint")
    session, block = race.load(reader, partial(compact.Compact, dot=True))
    bridge = command.commands()
    ids = race.dec.Packed.tokenize(reader, "Hello")
    _, refs = session.run(ids, 64, grouped=True, record=True)
    block["sha256"] = reader.receipt["sha256"]
    for i, order in enumerate(ORDERS):
        trial = {"order": list(order)}
        for width in order:
            if shutil.disk_usage(folder).free < (6 << 30):
                raise OSError("Disk pressure")
            step = command.Native(session, race.fast.Incremental(len(ids) + 64), bridge)
            try:
                for op in step.ops:
                    if op.op in (0, 3, 5):
                        require(op.threads % width == 0, "thread count")
                        op.group = width
                row = session.run(ids, 64, refs, stepper=step)[0]
            finally:
                step.close()
            trial[str(width)] = row
            print("width", i, width, row["tokens_per_second"], flush=True)
        block["trials"].append(trial)
    block["after_run"] = race.memory()
    race.gl.write(out / "groups.json", block)
    print(audit(block, control), flush=True)
    vocab, template = chat.vocabulary(reader.header)
    answers = []
    for text in tune.PROMPTS:
        prompt = chat.prompt(reader, text, vocab, template)
        answer = chat.generate(session, prompt, 144, vocab, batch=True, bridge=bridge)
        answers.append(dict(answer, prompt=text))
    race.gl.write(
        out / "repeat.json",
        {
            "sha256": reader.receipt["sha256"],
            "cache_bytes": session.bytes(),
            "chats": answers,
            "backend": "tuned",
            "driver_bytes_after": race.memory()["driver"],
        },
    )


def verify_sweep(folder, control, out):
    block = tune.read(out / "groups.json")
    require(tune.read(folder / "model.json")["sha256"] == block["sha256"], "sweep identity")
    rates = audit(block, control)
    run = tune.read(out / "repeat.json")
    require(
        run["backend"] == "tuned" and [r["prompt"] for r in run["chats"]] == list(tune.PROMPTS),
        "sweep prompts",
    )
    return {"tokens_per_second": rates, "chats": verify.check_chat(block, run, False)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    control = tune.read(args.control)
    if not args.verify:
        args.out.mkdir()
        sweep(args.folder, control, args.out)
    print(json.dumps(verify_sweep(args.folder, control, args.out), indent=2))
