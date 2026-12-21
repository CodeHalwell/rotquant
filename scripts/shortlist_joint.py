"""Refit down scales, then correct remaining routed error on each visit."""

import json
import math
from pathlib import Path

import numpy as np

from scripts import shortlist_distill as distill
from scripts import shortlist_eval as ev
from scripts import shortlist_experts as ex
from scripts import shortlist_recovery as base

ARMS = ("input", "target", "repair_target", "fit_target", "joint", "half")
PAIRS = {
    "repair_target": "target",
    "fit_target": "target",
    "joint": "fit_target",
    "half": "fit_target",
}
PANEL = ex.TEST
TOTAL = ex.CAL + ex.DEV + 2 * PANEL
MINIMUM = 1500


def fresh_start(ids, length, seen):
    for offset in dict.fromkeys((len(ids) // 3, 0, len(ids) - length, len(ids) // 2)):
        if offset < 0 or offset + length > len(ids):
            continue
        digest = ex.sf.sha(np.array(ids[offset : offset + length], "<i8").tobytes())
        if digest not in seen:
            seen.add(digest)
            return offset
    raise ValueError("No unused full window")


def policy(key):
    return {
        **distill.policy(key),
        "version": "joint-1",
        "arms": ARMS,
        "minimum_bytes": MINIMUM,
        "joint_sha256": ev.digest(Path(__file__)),
        "panels": [PANEL, PANEL],
    }


class Recovery(distill.Recovery):
    def __init__(self, index, folder):
        super().__init__(index, folder)
        self.arms = ARMS
        self.layouts = {a: {} for a in ARMS}
        self.stats = {a: [] for a in ARMS}
        self.adapters = {a: [] for a in ARMS}

    def plans(self, layer, records, nominal, facts):
        orig, _, _, target, _, _ = base.Recovery.plans(self, layer, records, nominal, facts)
        return [orig] + [target.copy() for _ in ARMS[1:]]

    def refine(self, net, records, plans, *args):
        # Both slots of the scale solver use the target. Only one solve per expert.
        super().refine(
            net, records, [plans[0], plans[1], plans[1], plans[3], plans[2], plans[4]], *args
        )
        plans[5][:] = plans[3]

    def repair(self, layer, flat, out):
        step = len(self.visits)
        self.visits.append(layer)
        for name in ("repair_target", "joint", "half"):
            a = ARMS.index(name)
            if not self.layouts[name]:
                continue
            y, info, data = base.residual(flat[a], out[a], out[0])
            if not info:
                continue
            if name == "half":
                old = out[a, 576:768] - out[0, 576:768]
                y = out[a] + (y - out[a]) * 0.5
                info["scale"] *= 0.5
                ratio = float((y[576:768] - out[0, 576:768]).square().sum() / old.square().sum())
                if not ratio <= 0.999:
                    continue
                info["guard_ratio"] = ratio
            out[a] = y
            path = self.folder / f"{name}-{step}.fp16"
            with path.open("xb") as f:
                f.write(data)
            self.adapters[name].append(
                {
                    **info,
                    "visit": step,
                    "layer": layer,
                    "bytes": len(data),
                    "sha256": ev.digest(path),
                }
            )
        return out


def choose(dev, key):
    # Choose between joint strengths before either confirmation panel is scored.
    def cost(a):
        row = dev[a]
        return (
            max(0, row["paired"]["change_percent"] - 2),
            1 - row["top1"] + row["kl"],
            row["ppl"],
        )

    return min((a for a in ("joint", "half") if dev[a]["bytes"] <= base.LIMITS[key]), key=cost)


def merge(panels):
    rows = {}
    for a in ARMS:
        parts = [p[a] for p in panels]
        losses = [x for v in parts for x in v["per_chunk_nll"]]
        if len(parts) != 2 or any(len(v["per_chunk_nll"]) != PANEL for v in parts):
            raise ValueError("Incomplete panel")
        nll = sum(losses) / len(losses)
        rows[a] = {
            "per_chunk_nll": losses,
            "nll": nll,
            "ppl": math.exp(nll),
            **{k: sum(v[k] for v in parts) / 2 for k in ("kl", "top1")},
            "diagnostic": {
                "next_token_accuracy": sum(v["diagnostic"]["next_token_accuracy"] for v in parts)
                / 2
            },
        }
    return rows


def evaluate(folder, ledger, h, ids, head, head_info, net, coder, score, protocol):
    sizes = ledger.summary()
    h = h.reshape(len(ARMS), TOTAL, 96, -1)

    def run(sl):
        rows = score(net, h[:, sl].contiguous(), ids[sl], head, head_info, coder, ARMS, True)
        for a, r in rows.items():
            r.update(sizes[a])
            r["paired"] = ev.paired(rows["input"], r)
        return rows

    start = ex.CAL + ex.DEV
    dev = run(slice(ex.CAL, start))
    winner = choose(dev, ledger.key)
    lock = {
        "dev": dev,
        "winner": winner,
        "layouts": ledger.layouts,
        "stats": ledger.stats,
        "banks": ledger.proof,
        "reservation": protocol["lock_sha256"],
        "adapters": ledger.adapters,
        "visits": ledger.visits,
    }
    data = json.dumps(lock, sort_keys=True, allow_nan=False).encode()
    with (folder / "selection.json").open("xb") as f:
        f.write(data)
    protocol.update(
        selection_sha256=ex.sf.sha(data),
        routing_scope="all splits",
        holdout_arms=ARMS,
        winner=winner,
    )
    print("locked", winner, [(a, r["bytes"], r["top1"]) for a, r in dev.items()], flush=True)
    panels = [run(slice(i, i + PANEL)) for i in range(start, TOTAL, PANEL)]
    data = json.dumps(panels, sort_keys=True, allow_nan=False).encode()
    with (folder / "panels.json").open("xb") as f:
        f.write(data)
    protocol["panels_sha256"] = ex.sf.sha(data)
    return merge(panels)
