"""Audit Glimmer's draft training split, KV configuration, exact replies and timed work."""

import argparse
import json
import math
from pathlib import Path

from scripts import glimmer_decode_report as base
from scripts import glimmer_draft as draft
from scripts import glimmer_draft_data as data
from scripts import glimmer_draft_study as study
from scripts.glimmer_trials import PROMPTS, cmd
from scripts.verify_shortlist_experts import require

PREVIOUS = Path("research/results/glimmer_decode_2026_12_20")
CONVERSATION = (
    "I am organising a neighbourhood chess evening. Write a friendly invitation in 70 words. Include the venue, Hawthorn Hall, the start time of 6 pm on Friday, and free entry.",
    "Change the start time to 7 pm and mention that children must bring an adult. Give me the revised invitation and a longer email to volunteers, including a setup checklist.",
)


def check_fit(root, target, stem):
    fit = base.read(root, stem + ".fit")
    path = root / (stem + ".json")
    model = draft.Draft.load(path, target, None)
    require(
        fit["sha256"] == target
        and fit["draft_sha256"] == model.digest
        and path.stat().st_size == fit["draft_bytes"]
        and max(map(len, model.table.values())) == fit.get("support", 8)
        and fit["parameters"] == sum(w.size for w in model.weights)
        and fit["contexts"] == len(model.table),
        "draft identity",
    )
    expected = [("train", p) for p in data.TRAIN] + [("dev", p) for p in data.DEV]
    rows = fit["prompts"]
    require(
        [(r["split"], r["prompt"]) for r in rows] == expected
        and len(set(data.TRAIN + data.DEV)) == len(expected)
        and not set(data.TRAIN + data.DEV).intersection(
            {p for p, _ in PROMPTS.values()} | set(CONVERSATION)
        )
        and min(r["free"] for r in rows) >= 6 << 30,
        "training split",
    )
    for split in ("train", "dev"):
        require(
            sum(r["generated"] - 1 for r in rows if r["split"] == split)
            == fit[split + "_positions"],
            "training positions",
        )
    n = fit["dev_positions"]
    require(
        [c["epoch"] for c in fit["curve"]] == list(range(1, 41))
        and min(fit["curve"], key=lambda c: c["loss"])["epoch"] == fit["selected_epoch"]
        and all(
            0 <= c["hits"] <= fit["dev_covered"] <= n and 0 < c["loss"] < math.inf
            for c in fit["curve"]
        ),
        "invalid learning curve",
    )
    require(
        [(r["threshold"], r["wide"]) for r in fit["sweep"]]
        == [(t, w) for t in (0, 0.08, 0.15, 0.25, 0.4) for w in (0.25, 0.55, 1.0)],
        "policy sweep",
    )
    for r in [*fit["sweep"], fit["lookup"]]:
        require(
            r["tokens"] == n
            and 0 <= r["accepted"] <= r["proposed"]
            and r["proposed"] == r.get("batch2", 0) + 3 * r.get("batch4", 0)
            and sum(r.get("batch" + str(i), 0) for i in (1, 2, 4)) + r["accepted"] == n,
            "dev accounting",
        )
    return fit, model


def verify_fit(root, target):
    fit, model = check_fit(root, target, "draft")
    screen = base.read(root, "kernels")
    base.identity(screen, fit, base.UNIFORM)
    require(screen["prompt"] == data.DEV[0] and screen["kv_bits"] == 8, "kernel split")
    profile = base.read(root, "profile")
    require(profile == study.calibrate(fit, screen), "wrong profile")
    draft.profile_for(profile, model, cmd.VARIANTS)
    return profile


def compare_support(root, target):
    screen = base.read(root, "kernels")
    result = {}
    source = base.read(root, "draft.fit")["trace_sha256"]
    for size in (8, 16, 32):
        fit, _ = check_fit(root, target, "draft" if size == 8 else f"draft{size}")
        require(
            fit["trace_sha256"] == source and fit.get("support", 8) == size,
            "different teacher data",
        )
        profile = study.calibrate(fit, screen)
        choice = next(
            r for r in fit["sweep"] if all(r[k] == profile[k] for k in ("threshold", "wide"))
        )
        result[size] = {
            "draft_bytes": fit["draft_bytes"],
            "dev_positions": fit["dev_positions"],
            "covered": fit["dev_covered"],
            "correct": fit["curve"][fit["selected_epoch"] - 1]["hits"],
            "policy": choice,
            "estimated_verification_seconds": sum(
                k["seconds"] * choice.get("batch" + str(k["width"]), 0) for k in profile["kernels"]
            ),
        }
    return result


def check_policy(row, mode, profile):
    if mode not in ("learned", "tuned"):
        require("draft_sha256" not in row and "draft_profile" not in row, "wrong control")
        return 0.0
    tuned = mode == "tuned"
    require(
        row["draft_sha256"] == profile["draft_sha256"]
        and row.get("draft_profile") == (profile if tuned else None)
        and row["threshold"] == (profile["threshold"] if tuned else 0)
        and row["wide"] == (profile["wide"] if tuned else 1),
        "draft settings",
    )
    rounds = row["rounds"]
    require(
        rounds[0]["draft_seconds"] == 0
        and all(0 <= r["draft_seconds"] <= r["seconds"] for r in rounds),
        "draft timing",
    )
    return sum(r["draft_seconds"] for r in rounds)


def verify_run(root, which, reference, profile):
    run = base.read(root, which)
    base.identity(run, reference, base.UNIFORM)
    replay = run["replay"]
    require(
        (which == "race" and replay is None or which != "race" and replay in study.MODES)
        and run["draft_sha256"] == profile["draft_sha256"],
        "run identity",
    )
    modes = [replay] if replay else study.MODES
    result = {}
    for mode in modes:
        chats = {}
        for i, (key, trial, prior) in enumerate(
            zip(PROMPTS, run["trials"], reference["trials"], strict=True)
        ):
            require(
                trial["name"] == prior["name"] == key
                and trial["order"] == ([replay] if replay else study.paired.order(i, study.MODES))
                and trial == base.read(root, which + "." + key),
                "incomplete or altered trial",
            )
            row = trial[mode]
            ref = prior["rq8"]
            require(base.same_reply(row, ref), "changed greedy eight-bit reply")
            learned = mode in ("tuned", "learned")
            stats = base.check_chat(
                row, ref, key, 8, study.MODES[mode], None if learned else 2, base.UNIFORM
            )
            stats["draft_seconds"] = check_policy(row, mode, profile)
            stats["elapsed"] = row["elapsed"]
            chats[key] = stats
        totals = base.summary(chats, base.UNIFORM)
        for field in ("draft_seconds", "elapsed"):
            totals[field] = sum(c[field] for c in chats.values())
        totals["emitted_per_pass"] = totals["tokens"] / totals["passes"]
        totals["wall_rate"] = (totals["tokens"] + len(chats)) / totals["elapsed"]
        if mode != "serial":
            rounds = [r for t in run["trials"] for r in t[mode]["rounds"][1:]]
            totals["widths"] = {}
            for width in (1, 2, 4):
                subset = [r for r in rounds if r["batch"] == width]
                if not subset:
                    continue
                seconds = sum(r["seconds"] for r in subset)
                totals["widths"][width] = {
                    "passes": len(subset),
                    "seconds": seconds,
                    "ms_per_pass": seconds * 1000 / len(subset),
                    "accepted": sum(r["accepted"] for r in subset),
                    "rate": sum(r["emitted"] for r in subset) / seconds,
                }
        result[mode] = totals
    return result


def verify_conversation(root, profile, reference):
    serial = base.read(root, "conversation-serial")
    tuned = base.read(root, "conversation-tuned")
    result = {}
    for mode, run in (("serial", serial), ("tuned", tuned)):
        base.identity(run, reference, base.UNIFORM)
        require(
            run["conversation"] is True
            and run["backend"] == "uniform-four"
            and run["prefill"] == "batch"
            and len(run["chats"]) == 2
            and run["chats"][1]["prompt_tokens"] > run["chats"][0]["prompt_tokens"]
            and run["chats"][0]["answer"]
            and run["chats"][0]["stop"] == "eos",
            "conversation setup",
        )
        chats = []
        for ref, row, text in zip(serial["chats"], run["chats"], CONVERSATION, strict=True):
            require(base.same_reply(ref, row) and row["answer"], "conversation drift")
            stats = base.check_chat(
                row,
                ref,
                mode,
                8,
                study.MODES[mode],
                None if mode == "tuned" else 2,
                base.UNIFORM,
                task=(text, 1024),
            )
            stats["draft_seconds"] = check_policy(row, mode, profile)
            chats.append(stats)
        result[mode] = {
            "chats": chats,
            "rate": sum(r["tokens"] for r in chats) / sum(r["seconds"] for r in chats),
        }
    return result


def verify(root, *, replay=True, conversation=False, support=False):
    reference = base.read(PREVIOUS, "race")
    base.identity(reference, json.loads(base.MODEL.read_bytes()), base.UNIFORM)
    profile = verify_fit(root, reference["sha256"])
    runs = verify_run(root, "race", reference, profile)
    output = {"sha256": reference["sha256"], "profile": profile, "race": runs}
    if replay:
        repeat = verify_run(root, "replay", reference, profile)
        for mode, summary in repeat.items():
            for k, row in summary["chats"].items():
                require(
                    all(
                        row[x] == runs[mode]["chats"][k][x]
                        for x in ("passes", "accepted", "drafted", "tokens")
                    ),
                    "different proposals",
                )
        output["replay"] = repeat
    if conversation:
        output["conversation"] = verify_conversation(root, profile, reference)
    if support:
        output["support"] = compare_support(root, reference["sha256"])
        wide = base.read(root, "profile32")
        require(
            wide == study.calibrate(base.read(root, "draft32.fit"), base.read(root, "kernels")),
            "wrong wide profile",
        )
        output["wide"] = verify_run(root, "wide", reference, wide)
        require(list(output["wide"]) == ["tuned"], "wrong wide mode")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--race-only", action="store_true")
    p.add_argument("--conversation", action="store_true")
    p.add_argument("--support", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            verify(
                args.root,
                replay=not args.race_only,
                conversation=args.conversation,
                support=args.support,
            ),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
