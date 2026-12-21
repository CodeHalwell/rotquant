"""Compare the selected hidden draft with the previous 32-candidate model on real chats."""

import argparse
import time
from pathlib import Path

import torch

from scripts import glimmer_decode_report as base
from scripts import glimmer_draft as draft
from scripts import glimmer_draft_report as prior
from scripts import glimmer_hidden as hidden
from scripts.glimmer_hidden_data import PREV
from scripts.glimmer_trials import PROMPTS, bench, chat, cmd, compact, gl, race, sample
from scripts.verify_shortlist_experts import require

TASKS = {**PROMPTS, **{f"turn{i + 1}": (p, 1024) for i, p in enumerate(prior.CONVERSATION)}}
ARMS = ("token", "state")


def references():
    serial = base.read(prior.PREVIOUS, "race")
    dialogue = base.read(PREV, "conversation-serial")
    return {
        **{r["name"]: r["rq8"] for r in serial["trials"]},
        **{f"turn{i + 1}": r for i, r in enumerate(dialogue["chats"])},
    }


def settings(root, target, vocab, *, head=None):
    selected = head or base.read(root, "selection")["selected"]
    require(selected in hidden.LAYERS, "bad selection")
    return {
        "token": (
            draft.Draft.load(PREV / "draft32.json", target, vocab),
            base.read(PREV, "profile32"),
        ),
        "state": (
            hidden.Hidden.load(root / (selected + ".json"), target, vocab),
            base.read(root, selected + ".profile"),
        ),
    }


def trial_order(i, replay, shared):
    return ["state"] if replay else list(ARMS[:: 1 if i % 2 == int(shared) else -1])


def completed(out, models, refs, replay, shared, resume):
    """Only reuse a contiguous, verified prefix from an interrupted comparison."""
    saved = []
    for i, (key, task) in enumerate(TASKS.items()):
        path = out.with_suffix("." + key + ".json")
        if not resume or not path.exists():
            gl.glimmer_archive.entropy._destination(path)
            continue
        trial = base.read(path.parent, path.stem)
        order = trial_order(i, replay, shared)
        require(
            i == len(saved) and trial["name"] == key and trial["order"] == order,
            "unexpected saved trial",
        )
        for mode in order:
            row = trial[mode]
            model, profile = models[mode]
            require(
                base.same_reply(row, refs[key]) and row["draft_sha256"] == model.digest,
                "saved output or model drift",
            )
            base.check_chat(row, refs[key], key, 8, 4, None, base.UNIFORM, task=task)
            prior.check_policy(row, "tuned", profile)
            if mode == "state":
                require(
                    row["hidden_layers"] == list(model.layers)
                    and bool(row.get("shared_hidden_widths")) == shared,
                    "saved hidden configuration drift",
                )
        saved.append(trial)
    return saved


@torch.inference_mode()
def run(folder, root, out, replay, shared, resume=False, head=None):
    if head is not None:
        require(out.name == f"{head}-check.json", "use a separate head-check result path")
        replay = shared = True
    gl.glimmer_archive.entropy._destination(out)
    before = sample(folder)
    reader = race.mix.Reader(folder)
    target = reader.receipt["sha256"]
    vocab, template = chat.vocabulary(reader.header)
    models = settings(root, target, vocab, head=head)
    models["state"][0].shared = shared
    refs = references()
    saved = completed(out, models, refs, replay, shared, resume)
    session, stats = race.load(reader, compact.UniformFour, monitor=lambda: bench.memory_ok(folder))
    bridge = cmd.commands()
    stats.update(sha256=target, host=before, replay=replay, shared=shared)
    if head is not None:
        stats["tested_head"] = head
    stats["resumed"] = [trial["name"] for trial in saved]
    history = []
    for i, (key, (text, limit)) in enumerate(TASKS.items()):
        ids = chat.prompt(reader, text, vocab, template, history=history)
        order = trial_order(i, replay, shared)
        reuse = i < len(saved)
        trial = saved[i] if reuse else {"name": key, "order": order}
        pending = [] if reuse else order
        for mode in pending:
            model, profile = models[mode]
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
                kv_bits=8,
                speculate=4,
                draft=model,
                profile=profile,
            )
            elapsed = time.perf_counter() - started
            row = dict(
                answer,
                prompt=text,
                limit=limit,
                elapsed=elapsed,
                before=before,
                after=sample(folder),
            )
            trial[mode] = row
            print(
                key,
                mode,
                row["generated_tokens"],
                round(row["tokens_per_second"], 2),
                sum(r["accepted"] for r in row["rounds"]),
                row["output_sha256"][:12],
                row["after"]["rustc"],
                row["after"]["free"],
                flush=True,
            )
        if not reuse:
            gl.write(out.with_suffix("." + key + ".json"), trial)
        require(all(base.same_reply(trial[m], refs[key]) for m in order), "eight-bit output drift")
        stats["trials"].append(trial)
        if key == "turn1":
            answer = trial[order[-1]]
            require(answer["stop"] == "eos" and answer["answer"], "incomplete turn")
            history = [
                {"role": "user", "content": text},
                {"role": "assistant", "content": answer["answer"]},
            ]
    gl.write(out, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument(
        "--head",
        choices=tuple(hidden.LAYERS),
        help="Run one trained head on all chats, saving to <head>-check.json",
    )
    p.add_argument("--resume", action="store_true", help="Reuse verified, complete prompt pairs")
    p.add_argument(
        "--shared",
        action="store_true",
        help="Read confirmed rows from shared Metal memory and reverse paired order",
    )
    a = p.parse_args()
    run(a.folder, a.root, a.out, a.replay, a.shared or a.replay, a.resume, a.head)
