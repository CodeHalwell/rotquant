"""Rotate four serial and speculative chat runs on the same resident weights."""

import argparse
import time
from pathlib import Path

import torch

from scripts import glimmer_paired as paired
from scripts.glimmer_trials import PROMPTS, chat, cmd, compact, gl, race, sample

MODES = {
    "single": (0, 1),
    "lookup": (0, 4),
    "rq8": (8, 1),
    "rq8-lookup": (8, 4),
}


@torch.inference_mode()
def measure(folder, out):
    gl.glimmer_archive.entropy._destination(out)
    host = sample(folder)
    reader = race.mix.Reader(folder)
    vocab, template = chat.vocabulary(reader.header)
    inputs = [chat.prompt(reader, text, vocab, template) for text, _ in PROMPTS.values()]
    session, stats = race.load(reader, compact.UniformFour)
    bridge = cmd.commands()
    stats.update(sha256=reader.receipt["sha256"], host=host, min_match=2)
    for i, ((key, (text, limit)), ids) in enumerate(zip(PROMPTS.items(), inputs, strict=True)):
        trial = {"name": key, "order": paired.order(i, MODES)}
        for mode in trial["order"]:
            bits, width = MODES[mode]
            session.lookup.hot.clear()
            race.release()
            before = sample(folder)
            started = time.perf_counter()
            answer = chat.generate(
                session,
                ids,
                limit,
                vocab,
                batch=True,
                bridge=bridge,
                kv_bits=bits,
                speculate=width,
                min_match=2,
            )
            elapsed = time.perf_counter() - started
            trial[mode] = dict(
                answer,
                prompt=text,
                limit=limit,
                elapsed=elapsed,
                before=before,
                after=sample(folder),
            )
            print(
                key,
                mode,
                answer["generated_tokens"],
                round(answer["tokens_per_second"] or 0, 2),
                answer["output_sha256"][:16],
                flush=True,
            )
        stats["trials"].append(trial)
        gl.write(out.with_suffix("." + key + ".json"), trial)
    gl.write(out, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    measure(args.folder, args.out)
