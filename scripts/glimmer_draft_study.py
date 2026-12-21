"""Calibrate on development costs and compare four Glimmer chat decoders."""

import argparse
import time
from pathlib import Path

import torch

from scripts import glimmer_decode_report as report
from scripts import glimmer_draft as draft
from scripts import glimmer_draft_kernels as kernels
from scripts import glimmer_paired as paired
from scripts.glimmer_trials import PROMPTS, chat, cmd, compact, gl, race, sample
from scripts.verify_shortlist_experts import require

MODES = {"serial": 1, "lookup": 4, "learned": 2, "tuned": 4}


def calibrate(fit, screen):
    selected = kernels.select(screen["trials"])
    require(
        fit["sha256"] == screen["sha256"] and screen["selected"] == selected,
        "kernel calibration mismatch",
    )

    def cost(policy):
        return sum(r["seconds"] * policy.get("batch" + str(r["width"]), 0) for r in selected)

    winner = min(fit["sweep"], key=cost)
    return {
        "draft_sha256": fit["draft_sha256"],
        "threshold": winner["threshold"],
        "wide": winner["wide"],
        "kernels": selected,
    }


@torch.inference_mode()
def measure(folder, root, out, *, replay=None, support=8):
    gl.glimmer_archive.entropy._destination(out)
    for key in PROMPTS:
        gl.glimmer_archive.entropy._destination(out.with_suffix("." + key + ".json"))
    host = sample(folder)
    reader = race.mix.Reader(folder)
    vocab, template = chat.vocabulary(reader.header)
    target = reader.receipt["sha256"]
    suffix = "" if support == 8 else str(support)
    model = draft.Draft.load(root / f"draft{suffix}.json", target, vocab)
    fit = report.read(root, f"draft{suffix}.fit")
    profile = calibrate(fit, report.read(root, "kernels"))
    draft.profile_for(profile, model, cmd.VARIANTS)
    require(
        fit["sha256"] == target and fit.get("support", 8) == support, "wrong training checkpoint"
    )
    profile_path = root / f"profile{suffix}.json"
    if replay is None or (suffix and not profile_path.exists()):
        gl.write(profile_path, profile)
    else:
        require(profile == report.read(root, profile_path.stem), "profile drift")
    inputs = [chat.prompt(reader, text, vocab, template) for text, _ in PROMPTS.values()]
    session, stats = race.load(reader, compact.UniformFour)
    bridge = cmd.commands()
    stats.update(sha256=target, host=host, draft_sha256=model.digest, replay=replay)
    print("profile", profile, flush=True)
    for i, ((key, (text, limit)), ids) in enumerate(zip(PROMPTS.items(), inputs, strict=True)):
        trial = {"name": key, "order": [replay] if replay else paired.order(i, MODES)}
        for mode in trial["order"]:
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
                speculate=MODES[mode],
                min_match=2,
                threshold=0,
                wide=1,
                draft=model if mode in ("tuned", "learned") else None,
                profile=profile if mode == "tuned" else None,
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
            hits = sum(x["accepted"] for x in answer.get("rounds", []))
            print(
                key,
                mode,
                answer["generated_tokens"],
                round(answer["tokens_per_second"], 2),
                answer["output_sha256"][:16],
                hits,
                trial[mode]["after"]["free"],
                flush=True,
            )
        stats["trials"].append(trial)
        gl.write(out.with_suffix("." + key + ".json"), trial)
    gl.write(out, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--replay", choices=MODES)
    p.add_argument("--support", type=int, choices=(8, 16, 32), default=8)
    args = p.parse_args()
    measure(args.folder, args.root, args.out, replay=args.replay, support=args.support)
