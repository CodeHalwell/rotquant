"""Time complete Glimmer chats in fresh processes without modifying the model."""

import argparse
import subprocess
from pathlib import Path

import psutil
import torch

from scripts import glimmer_sustained as bench
from scripts.glimmer_sustained import chat, cmd, compact, gl, race

PROMPTS = {
    "story": (bench.STORY, 512),
    "code": (
        (
            "Write a Python FastAPI gateway for a local OpenAI-compatible server. Include streaming, "
            "cancellation and a short example request. Give working code with the imports."
        ),
        384,
    ),
    "advice": (
        (
            "I run a small cafe and the electricity bill has doubled. What should I check first? "
            "Give a practical seven-day plan and explain how to tell if it worked."
        ),
        256,
    ),
    "edit": (
        (
            "Rewrite this deployment note as Markdown. Keep all commands and paths exactly, add a "
            "short explanation after each command, and end with a rollback checklist.\n"
            "cd /srv/inventory/current\nuv run pytest tests/test_inventory.py -q\n"
            "uv run python -m inventory.rebuild --region west --output /srv/inventory/next\n"
            "uv run python -m inventory.check --region west --input /srv/inventory/next\n"
            "uv run python -m inventory.publish --region west --input /srv/inventory/next"
        ),
        256,
    ),
}


def sample(folder):
    return {
        "free": bench.memory_ok(folder),
        "ram_available": psutil.virtual_memory().available,
        "swap_used": psutil.swap_memory().used,
        "rustc": len(
            subprocess.run(
                ["pgrep", "-x", "rustc"], capture_output=True, check=False
            ).stdout.split()
        ),
        **race.memory(),
    }


@torch.inference_mode()
def measure(folder, out, *, kv_bits=0, speculate=1, min_match=1, backend="uniform-four"):
    gl.glimmer_archive.entropy._destination(out)
    before = sample(folder)
    reader = race.mix.Reader(folder)
    vocab, template = chat.vocabulary(reader.header)
    inputs = [chat.prompt(reader, text, vocab, template) for text, _ in PROMPTS.values()]
    session, stats = race.load(reader, compact.NATIVE[backend])
    bridge = cmd.commands()
    stats.update(
        sha256=reader.receipt["sha256"],
        host=before,
        chats=[],
        kv_bits=kv_bits or 32,
        speculate=speculate,
        min_match=min_match,
        backend=backend,
    )
    for (key, (text, limit)), ids in zip(PROMPTS.items(), inputs, strict=True):
        start = sample(folder)
        answer = chat.generate(
            session,
            ids,
            limit,
            vocab,
            batch=True,
            bridge=bridge,
            kv_bits=kv_bits,
            speculate=speculate,
            min_match=min_match,
        )
        row = dict(answer, name=key, prompt=text, limit=limit, before=start, after=sample(folder))
        stats["chats"].append(row)
        print(key, row["generated_tokens"], row["tokens_per_second"], flush=True)
    gl.write(out, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8), default=0)
    parser.add_argument("--speculate", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--min-match", type=int, default=1)
    parser.add_argument(
        "--backend",
        choices=("uniform-four", "uniform-four-split", "packed-four"),
        default="uniform-four",
    )
    args = parser.parse_args()
    measure(
        args.folder,
        args.out,
        kv_bits=args.kv_bits,
        speculate=args.speculate,
        min_match=args.min_match,
        backend=args.backend,
    )
