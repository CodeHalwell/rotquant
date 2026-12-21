"""Measure batch-one Glimmer token rate and driver allocations in the same run."""

import argparse
import contextlib
import json
import re
import shutil
import time
from functools import partial
from pathlib import Path

import torch

from scripts import glimmer_chat as chat
from scripts import glimmer_command as cmd
from scripts import glimmer_compact as compact
from scripts import glimmer_jump as jump
from scripts import glimmer_race as race
from scripts import glimmer_resident as resident
from scripts import glimmer_study as gl
from scripts import glimmer_tune as tune
from scripts import glimmer_verify as verify
from scripts.verify_shortlist_experts import require

MODES = {
    "tuned": partial(compact.Compact, dot=True),
    "arena": compact.Arena,
    "split": compact.Split,
    "jump": jump.Jump,
    "paged": jump.Paged,
    "shared": jump.Shared,
    "serial": jump.Shared,
}
BACKENDS = {**MODES, **compact.NATIVE}
STORY = "Write an original short story of at least 600 words about a Japanese clockmaker who has lost his sense of time. Start directly with the story."
QUESTION = tune.PROMPTS[0]


def memory_ok(folder):
    free = shutil.disk_usage(folder).free
    if free < 6 << 30:
        raise OSError("Below disk reserve")
    return free


def run_steps(session, bridge, prompt, count, *, trace=None):
    state = race.fast.Incremental(len(prompt) + count)
    gpu = session.gpu
    readings = []
    with contextlib.ExitStack() as stack:
        if bridge:
            step = cmd.Native(session, state, bridge)
            stack.callback(step.close)
        else:
            kv = [None] * 52

            def step(token, pos):
                result = session.next(token, kv, pos, state)
                gpu.check()
                return result

        token = prompt[0]
        ids = []
        timings = []
        for i in range(len(prompt) + count):
            start = time.perf_counter()
            scores = step(prompt[i] if i < len(prompt) else token, i).cpu()
            require(bool(torch.isfinite(scores).all()), "nonfinite logits")
            token = int(scores.argmax())
            timings.append(time.perf_counter() - start)
            if trace is not None and i < 66:
                trace.append(gl.sf.sha(scores.numpy().tobytes()))
            if i >= len(prompt) - 1:
                ids.append(token)
            if (
                i == len(prompt) - 1
                or i == len(prompt) + count - 1
                or (i + 1 - len(prompt)) % 32 == 0
            ):
                readings.append(
                    dict(
                        race.memory(),
                        step=len(ids) - 1,
                        free=session.monitor()
                        if session.monitor
                        else memory_ok(session.reader.path),
                    )
                )
                print("step", len(ids) - 1, readings[-1], flush=True)
    ts = timings[len(prompt) :]
    return {
        "prompt": prompt,
        "ids": ids,
        "prompt_seconds": timings[: len(prompt)],
        "decode_seconds": ts,
        "tokens_per_second": count / sum(ts),
        "samples": readings,
    }


@torch.inference_mode()
def measure(folder, path, mode, count, story):
    gl.glimmer_archive.entropy._destination(path)
    memory_ok(folder)
    if not 1 <= count <= 1024:
        raise ValueError("Decode length")
    reader = race.mix.Reader(folder)
    prompt = race.dec.Packed.tokenize(reader, "Hello")
    vocab, template = chat.vocabulary(reader.header)
    prompts = [(QUESTION, 48)]
    if story:
        prompts.append((STORY, 512))
    inputs = [chat.prompt(reader, p, vocab, template) for p, _ in prompts]
    session, block = race.load(reader, BACKENDS[mode])
    gpu = session.gpu
    block["host_embedding_index_bytes"] = session.lookup.nbytes if session.lookup else 0
    if isinstance(gpu, compact.Arena):
        require(
            not gpu.remaining and not gpu.sizes and gpu.cursor == gpu.pool.numel(), "arena layout"
        )
    if isinstance(gpu, resident.Slabs):
        require(not gpu.sizes and gpu.cursor == gpu.slab.numel(), "slab layout")
    bridge = cmd.commands() if isinstance(gpu, compact.Compact) else None
    run_steps(session, bridge, prompt, 1)
    block.update(
        sha256=reader.receipt["sha256"],
        mode=mode,
        chats=[],
        step=run_steps(session, bridge, prompt, count),
    )
    for (text, limit), ids in zip(prompts, inputs, strict=True):
        answer = chat.generate(session, ids, limit, vocab, batch=mode != "serial", bridge=bridge)
        block["chats"].append(dict(answer, prompt=text))
        print("complete", mode, answer["generated_tokens"], answer["tokens_per_second"], flush=True)
    block["after_run"] = race.memory()
    gl.write(path, block)
    print(json.dumps(check(block, reader.receipt)))


def check(block, model, *, disk_reserve=6 << 30):
    row = block["step"]
    verify.check_time(row)
    samples = row["samples"]
    parts = row["decode_seconds"]
    require(
        block["sha256"] == model["sha256"]
        and block["mode"] in BACKENDS
        and row["prompt"] == [200000, 19873]
        and [s["step"] for s in samples] == [*range(0, len(parts), 32), len(parts)]
        and all(
            0 < block["cache_bytes"] <= s["tensors"] <= s["driver"]
            and s["free"] >= disk_reserve >= 3 << 30
            for s in samples
        )
        and all(type(i) is int and 0 <= i < 202048 for i in row["ids"]),
        "memory or identity",
    )
    chats = verify.check_chat(block, block, False)
    require(
        block["chats"][0]["prompt"] == QUESTION
        and block["chats"][0]["batched"] == (block["mode"] != "serial")
        and block["chats"][0]["stop"] == "eos"
        and block["chats"][0]["answer"].strip().lower().rstrip(".") == "paris",
        "short chat",
    )
    peak = max(s["driver"] for s in samples)
    allocations = [peak, block["after_load"]["driver"], block["after_run"]["driver"]]
    for chat_row in block["chats"]:
        memory = chat_row["driver_bytes"]
        required = {"after_prefill", "before_decode", "first_token"}
        if block["mode"] == "serial":
            required.add("prompt_max_sample")
        require(
            required.issubset(memory)
            and all(
                re.fullmatch("[0-9a-f]{64}", chat_row[k]) for k in ("input_sha256", "output_sha256")
            ),
            "chat receipt",
        )
        allocations.extend(memory.values())
    require(all(type(s) is int and s >= block["cache_bytes"] for s in allocations), "driver sample")
    maximum = max(allocations)
    rates = []
    for i in range(0, len(parts), 64):
        seg = parts[i : i + 64]
        rates.append(len(seg) / sum(seg))
    return {
        "steps": len(parts),
        "rate": len(parts) / sum(parts),
        "driver_max_sample": peak,
        "all_phases_max_sample": maximum,
        "cache": block["cache_bytes"],
        "chat_rates": chats,
        "intervals": rates,
        "joint_target": len(parts) >= 512 and min(rates) >= 36 and maximum <= 11_000_000_000,
    }


def audit(root, model):
    runs = {k: tune.read(root / (k + ".json")) for k in MODES if (root / (k + ".json")).exists()}
    require(set(runs) == set(MODES), "incomplete Metal comparison")
    ref = runs["arena"]
    if len(ref["chats"]) == 2:
        for backend in ("arena", "split"):
            answers = runs[backend]["chats"]
            require(
                len(answers) == 2
                and answers[1]["prompt"] == STORY
                and answers[1]["generated_tokens"] == 512
                and all(
                    answers[1][k] == ref["chats"][1][k] for k in ("input_sha256", "output_sha256")
                ),
                "story parity",
            )
    result = {}
    for name, block in runs.items():
        result[name] = check(block, model)
        row = block["step"]
        require(
            name == block["mode"]
            and row["prompt"] == ref["step"]["prompt"]
            and row["ids"] == ref["step"]["ids"][: len(row["ids"])]
            and all(
                block["chats"][0][k] == ref["chats"][0][k]
                for k in ("input_sha256", "output_sha256", "answer", "generated_tokens")
            ),
            "token parity",
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=(*BACKENDS, "verify"))
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--story", action="store_true")
    args = p.parse_args()
    if args.mode == "verify":
        print(json.dumps(audit(args.out, tune.read(args.folder / "model.json")), indent=2))
    else:
        args.out.mkdir(exist_ok=True)
        measure(args.folder, args.out / (args.mode + ".json"), args.mode, args.steps, args.story)
