"""Recompute hidden draft selection, verified row accounting and end-to-end rates."""

import argparse
import json
import math
from pathlib import Path

from scripts import glimmer_decode_report as base
from scripts import glimmer_draft_report as prior
from scripts import glimmer_hidden as hidden
from scripts import glimmer_hidden_fit as fit
from scripts import glimmer_hidden_study as study
from scripts.glimmer_hidden_data import PREV
from scripts.verify_shortlist_experts import require

HEAD_CHECKS = {f"{name}-check": name for name in hidden.LAYERS}


def training(root):
    prev = base.read(PREV, "draft.fit")
    capture = base.read(root, "capture")
    base.identity(capture, prev, base.UNIFORM)
    require(
        capture["trace_sha256"] == prev["trace_sha256"]
        and capture["kv_bits"] == 8
        and capture["layers"] == [36, 52],
        "teacher identity",
    )
    for i, (row, ref) in enumerate(zip(capture["trials"], prev["prompts"], strict=True)):
        require(
            row["index"] == i
            and row["split"] == ref["split"]
            and row["tokens"] == ref["generated"]
            and row["host"]["free"] >= 6 << 30
            and ref["prompt"] not in {p for p, _ in study.TASKS.values()},
            "capture split",
        )
    kernels = base.read(PREV, "profile")["kernels"]
    scores = {}
    for mode, layers in hidden.LAYERS.items():
        model = hidden.Hidden.load(root / (mode + ".json"), prev["sha256"], None)
        row = base.read(root, mode + ".fit")
        profile = base.read(root, mode + ".profile")
        meta = row["model"]
        require(
            meta == base.read(root, mode)
            and meta["trace_sha256"] == prev["trace_sha256"]
            and meta["fallback_sha256"] == prev["draft_sha256"]
            and model.layers == layers
            and model.digest == profile["draft_sha256"] == row["draft_sha256"]
            and row["weight_bytes"] == (root / (mode + ".npz")).stat().st_size
            and row["train_positions"] == prev["train_positions"]
            and row["dev_positions"] == prev["dev_positions"],
            "draft provenance",
        )
        n = row["dev_positions"]
        curve = row["curve"]
        best = min(curve, key=lambda c: c["loss"])
        require(
            [c["epoch"] for c in curve] == list(range(1, 41))
            and all(
                0 < c["loss"] < math.inf and 0 <= c["hits"] <= row["dev_covered"] <= n
                for c in curve
            )
            and row["selected_epoch"] == best["epoch"],
            "training curve",
        )
        policies = row["sweep"]
        require(
            [(p["threshold"], p["wide"]) for p in policies]
            == [(a, b) for a in fit.THRESHOLDS for b in fit.WIDE],
            "policy coverage",
        )
        for p in policies:
            require(
                0 <= p["accepted"] <= p["drafted"] == p.get("batch2", 0) + 3 * p.get("batch4", 0)
                and p["tokens"]
                == n
                == sum(p.get("batch" + str(k), 0) for k in (1, 2, 4)) + p["accepted"],
                "dev verification",
            )
        winner = min(policies, key=lambda p: fit.policy_cost(p, kernels))
        cost = fit.policy_cost(winner, kernels)
        require(
            profile["kernels"] == kernels
            and row["selected"] == winner
            and cost == row["estimated_seconds"]
            and all(profile[k] == winner[k] for k in ("threshold", "wide")),
            "profile selection",
        )
        scores[mode] = {
            "correct": best["hits"],
            "coverage": row["dev_covered"],
            "positions": n,
            "estimated_seconds": cost,
            "policy": winner,
        }
    costs = {m: s["estimated_seconds"] for m, s in scores.items()}
    selection = base.read(root, "selection")
    require(
        selection["costs"] == costs and selection["selected"] == min(costs, key=costs.get),
        "model selection",
    )
    return scores


def observation_times(row, layers):
    require(row.get("hidden_layers") == layers, "hidden layer identity")
    remaining = row["limit"]
    previous = 0
    elapsed = 0
    for r in row["rounds"]:
        if layers is None:
            require("hidden_rows" not in r and "hidden_seconds" not in r, "unexpected hidden data")
        else:
            count = previous if remaining > 1 else 0
            require(
                r["hidden_rows"] == count
                and 0 <= r["hidden_seconds"] <= r["draft_seconds"]
                and (count > 0 or r["hidden_seconds"] == 0),
                "unverified hidden rows",
            )
            elapsed += r["hidden_seconds"]
        previous = r["emitted"]
        remaining -= previous
    return elapsed


def summary(chats):
    require(
        all(math.isfinite(x["elapsed"]) and x["elapsed"] >= x["seconds"] for x in chats.values()),
        "invalid chat elapsed time",
    )
    totals = {
        k: sum(x[k] for x in chats.values())
        for k in (
            "tokens",
            "seconds",
            "accepted",
            "drafted",
            "passes",
            "elapsed",
            "draft_seconds",
            "hidden_seconds",
        )
    }
    return {
        **totals,
        "rate": totals["tokens"] / totals["seconds"],
        "wall_rate": (totals["tokens"] + len(chats)) / totals["elapsed"],
        "tokens_per_pass": totals["tokens"] / totals["passes"],
        "min_64": min(r["min_64"] for r in chats.values()),
        "sustained_36": all(min(r["rate"], r["min_64"]) >= 36 for r in chats.values()),
    }


def check_shared(row):
    used = {
        a["batch"]
        for a, b in zip(row["rounds"], row["rounds"][1:], strict=False)
        if b["hidden_rows"]
    }
    require(sorted(used) == row["shared_hidden_widths"], "unverified Metal buffers")


def dialogue(root):
    run = base.read(root, "final-dialogue")
    base.identity(run, base.read(PREV, "race"), base.UNIFORM)
    require(
        run["conversation"] is True
        and run["backend"] == "uniform-four"
        and run["prefill"] == "batch",
        "CLI dialogue settings",
    )
    profile = base.read(root, "final.profile")
    refs = study.references()
    chats = {}
    for name, row in zip(("turn1", "turn2"), run["chats"], strict=True):
        ref = refs[name]
        require(base.same_reply(row, ref) and row["stop"] == "eos", "CLI dialogue drift")
        check_shared(row)
        s = base.check_chat(row, ref, name, 8, 4, None, base.UNIFORM, task=study.TASKS[name])
        s["elapsed"] = row["elapsed"]
        s["draft_seconds"] = prior.check_policy(row, "tuned", profile)
        s["hidden_seconds"] = observation_times(row, [52])
        chats[name] = s
    return {"chats": chats, "dialogue": summary(chats)}


def verify(root, which="shared", *, include_dialogue=False, partial=False):
    scores = training(root)
    target = base.read(PREV, "race")
    refs = study.references()
    head = HEAD_CHECKS.get(which)
    models = study.settings(root, target["sha256"], None, head=head)
    tasks = list(study.TASKS.items())
    replay = which == "replay" or head is not None
    shared = which == "shared" or replay
    if partial:
        require(not include_dialogue, "partial comparison cannot confirm dialogue")
        trials = study.completed(root / (which + ".json"), models, refs, replay, shared, True)
        require(0 < len(trials) < len(tasks), "expected an incomplete comparison")
        tasks = tasks[: len(trials)]
        resumed = None
    else:
        data = base.read(root, which)
        base.identity(data, target, base.UNIFORM)
        require(data["replay"] == replay and data.get("tested_head") == head, "run identity")
        require(data.get("shared", False) == shared, "hidden read identity")
        trials = data["trials"]
        resumed = data.get("resumed", [])
        require(resumed == list(study.TASKS)[: len(resumed)], "invalid resumed prefix")
    result = {
        "sha256": target["sha256"],
        "development": scores,
        "selected": base.read(root, "selection")["selected"],
        "resumed": resumed,
        "complete": not partial,
        "missing": list(study.TASKS)[len(tasks) :],
    }
    if head is not None:
        result["tested_head"] = head
    arms = ("state",) if replay else study.ARMS
    for arm in arms:
        model, profile = models[arm]
        chats = {}
        for i, ((key, task), trial) in enumerate(zip(tasks, trials, strict=True)):
            order = ["state"] if replay else list(study.ARMS[:: 1 if i % 2 == int(shared) else -1])
            require(
                trial["name"] == key
                and trial["order"] == order
                and trial == base.read(root, which + "." + key),
                "trial order or identity",
            )
            row = trial[arm]
            ref = refs[key]
            require(
                base.same_reply(row, ref) and row["draft_sha256"] == model.digest, "output drift"
            )
            s = base.check_chat(row, ref, key, 8, 4, None, base.UNIFORM, task=task)
            s["elapsed"] = row["elapsed"]
            s["draft_seconds"] = prior.check_policy(row, "tuned", profile)
            s["hidden_seconds"] = observation_times(
                row, list(model.layers) if arm == "state" else None
            )
            if arm == "state" and shared:
                check_shared(row)
            else:
                require(not row.get("shared_hidden_widths"), "unexpected direct read")
            if arm == "state" and shared and head is None:
                # Keep partial copy measurements separate. A reserve stop
                # can leave verified prompts without a full paired study.
                other = ("shared." if replay else "race.") + key
                if replay or (root / (other + ".json")).is_file():
                    original = base.read(root, other)[arm]
                    require(
                        base.same_reply(original, ref)
                        and [(r["batch"], r["accepted"], r["emitted"]) for r in row["rounds"]]
                        == [(r["batch"], r["accepted"], r["emitted"]) for r in original["rounds"]],
                        "shared replay changed proposals",
                    )
                    previous = base.check_chat(
                        original, ref, key, 8, 4, None, base.UNIFORM, task=task
                    )
                    previous["draft_seconds"] = prior.check_policy(original, "tuned", profile)
                    previous["hidden_seconds"] = observation_times(original, list(model.layers))
                    result.setdefault("comparison", {})[key] = previous
            chats[key] = s
        result[arm] = {"chats": chats, "completed" if partial else "all": summary(chats)}
        if study.PROMPTS.keys() <= chats.keys():
            result[arm]["four"] = summary({k: chats[k] for k in study.PROMPTS})
        if not partial:
            result[arm]["dialogue"] = summary({k: chats[k] for k in ("turn1", "turn2")})
    if include_dialogue:
        result["final"] = dialogue(root)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--dialogue", action="store_true")
    p.add_argument(
        "--partial", action="store_true", help="Audit complete pairs after an interruption"
    )
    p.add_argument("--which", choices=("race", "shared", "replay", *HEAD_CHECKS), default="shared")
    a = p.parse_args()
    print(
        json.dumps(
            verify(a.root, a.which, include_dialogue=a.dialogue, partial=a.partial),
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
    )
