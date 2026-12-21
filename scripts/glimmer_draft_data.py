"""Collect independent on-policy training traces for the Glimmer draft model."""

import argparse
import contextlib
from pathlib import Path

import torch

from scripts import glimmer_kv as kv
from scripts.glimmer_trials import PROMPTS, chat, cmd, compact, gl, race, sample

TRAIN = (
    "Explain how ocean tides work to a ten-year-old using two simple analogies.",
    "Write a Python generator that yields chunks from a large CSV. Include a unit test.",
    "Tell a funny story about two dogs in a rowing boat. Aim for 300 words.",
    "Plan a weekend cycling trip in Cornwall with a friend. List what we need to pack.",
    "Convert these two records into an example SQL schema with inserts and a join. Customers: Ada, Mo. Orders: Ada 13, Mo 57.",
    "How do I diagnose leaves turning brown on a tomato plant? Give step by step instructions.",
    "Give a TypeScript example of a paginated client with retries and backoff.",
    "Describe a walk through a bustling spice market in the first person.",
    "Create a weekly shopping list and a meal plan for two vegetarian students.",
    "In Python use a dataclass to represent a rectangle with methods for area and perimeter. Include a demonstration.",
    "Draft an email asking a colleague for feedback on a presentation about trees.",
    "Explain why dividing by zero is undefined. Include examples and a short proof.",
    "Make a command-line tool in Rust that counts words in a file and handles errors.",
    "Tell a long bedtime story about a dragon learning how to knit.",
    "Give me a guide to making sourdough bread in a small kitchen with no scales.",
    "Document this interface with usage examples: track add NAME, track list, track remove NAME.",
    "Implement an asynchronous Python function to fetch several web pages concurrently and report errors.",
    "Write an introduction to the geology of the Alps and how it affects the landscapes.",
    "Turn the following notes into meeting minutes. Alice to call suppliers, Lee to review budget, both to present on Tuesday.",
    "Write a bash loop for backing up pictures by date, using a dry run and checking exit status.",
)
DEV = (
    "Explain what a compiler does and give a detailed example in C.",
    "Write a 400 word detective story set in a greenhouse in winter.",
    "Give me a Python script to group photos by file extension and print counts as JSON.",
    "Plan a workshop on using a pottery wheel for the first time.",
)


@torch.inference_mode()
def collect(folder, out, limit):
    gl.glimmer_archive.entropy._destination(out)
    texts = TRAIN + DEV
    if len(set(texts)) != len(texts) or set(texts).intersection(p for p, _ in PROMPTS.values()):
        raise ValueError("Overlapping prompts")
    before = sample(folder)
    reader = race.mix.Reader(folder)
    vocab, template = chat.vocabulary(reader.header)
    session, _ = race.load(reader, compact.UniformFour)
    bridge = cmd.commands()
    rows = []
    for i, text in enumerate(texts):
        sample(folder)
        ids = chat.prompt(reader, text, vocab, template)
        size = len(ids) + limit - 1
        state = kv.Packed(size, 8)
        chat.glimmer_prefill.prefill(session, state, ids[:-1])
        torch.mps.synchronize()
        torch.mps.empty_cache()
        token = ids[-1]
        trace = []
        with contextlib.closing(cmd.Native(session, state, bridge)) as step:
            for pos in range(len(ids) - 1, size):
                scores = step(token, pos).cpu().flatten()
                if not torch.isfinite(scores).all():
                    raise ValueError("Non-finite teacher logits")
                token = int(scores.argmax())
                values, indices = scores.topk(32)
                trace.append(
                    [token, indices.tolist(), (values - values[0]).mul(100).round().int().tolist()]
                )
                if token in chat.EOS:
                    break
        rows.append(
            {
                "split": "train" if i < len(TRAIN) else "dev",
                "prompt": text,
                "ids": ids,
                "trace": trace,
                "host": sample(folder),
            }
        )
        print(i, len(trace), rows[-1]["host"]["free"], flush=True)
        del step, state
    gl.write(
        out,
        {
            "sha256": reader.receipt["sha256"],
            "kv_bits": 8,
            "limit": limit,
            "before": before,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, choices=range(64, 513), default=224)
    a = p.parse_args()
    collect(a.folder, a.out, a.limit)
