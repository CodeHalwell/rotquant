"""Calibrate repeated banks across all teacher visits and score two larger panels."""

import hashlib
import json
import math
import sqlite3
import sysconfig
from pathlib import Path

import torch

from scripts import shortlist_distill as distill
from scripts import shortlist_eval as ev
from scripts import shortlist_experts as ex
from scripts import shortlist_protected as protected
from scripts import shortlist_recovery as base

PANEL = 64
TOTAL = ex.CAL + ex.DEV + 2 * PANEL
ARMS = ("input", "target", "fit_target", "joint")
PAIRS = {"fit_target": "target", "joint": "fit_target"}
LOOP = list(range(6, 18)) * 3


def policy(key):
    return {
        **protected.policy(key),
        "version": "multipass-2",
        "arms": ARMS,
        "panels": [PANEL, PANEL],
        "minimum_bytes": 3000,
        "multipass_sha256": ev.digest(Path(__file__)),
    }


def documents(key):
    with sqlite3.connect("file:runs/holdouts.sqlite3?mode=ro", uri=True) as db:
        used = {r[0] for r in db.execute("select digest from seen")}
    groups = []
    for root, ext, n in [
        (Path(sysconfig.get_path("stdlib")), "py", TOTAL // 2),
        (Path("/opt/homebrew/share/cmake/Help"), "rst", TOTAL // 4),
        (Path("/opt/homebrew/share/nvim/runtime/doc"), "txt", TOTAL // 4),
    ]:
        group = []
        for p in sorted(
            root.rglob("*." + ext),
            key=lambda p: ex.sf.sha((key + "/multi/" + str(p.relative_to(root))).encode()),
        ):
            if "site-packages" in p.parts or "encodings" in p.parts or p.stat().st_size <= 3000:
                continue
            h = ev.digest(p)
            if h not in used:
                group.append(p)
                used.add(h)
            if len(group) == n:
                break
        if len(group) != n:
            raise ValueError(f"Exhausted {root}")
        groups.append(group)
    py, cm, vim = groups
    return [p for row in zip(cm, py[::2], vim, py[1::2], strict=True) for p in row]


def collect(ledger, net, state, raw, step, index, coder, pool, teacher, expert_layer):
    if step == 6:
        state = type(state)(
            state.hidden[: ex.CAL].clone(), tuple(b[: ex.CAL].clone() for b in state.blocks)
        )
    layer = net.schedule[step]
    w = {
        n.split(".", 2)[2]: coder.read(
            b, index["tensors"][n]["type"], index["tensors"][n]["shape"][::-1]
        )
        for n, b in raw.items()
        if "_exps." not in n
    }
    ctx, x, ids, weights = net.prepare(state, w, step)
    ledger.samples.setdefault(layer, []).append((x, ids, weights))
    out, _ = expert_layer(net, x, ids, weights, layer, raw, index, coder, teacher, False, pool)
    return net.finish(ctx, out)


def stack_visits(visits, experts):
    from scripts.shortlist_stream import routes

    if len(visits) != 3 or any(len(x) != ex.CAL for x, _, _ in visits):
        raise ValueError("Incomplete calibration visits")
    x, ids, w = [
        torch.cat([t[sl] for sl in (slice(6), slice(6, 8)) for t in tensors])
        for tensors in zip(*visits, strict=True)
    ]
    return x.flatten(0, 1), routes(ids, w, 1, experts)[0]


class Recovery(protected.Recovery):
    def __init__(self, index, folder):
        super().__init__(index, folder)
        self.arms = ARMS
        self.layouts = {a: {} for a in ARMS}
        self.stats = {a: [] for a in ARMS}
        self.adapters = {a: [] for a in ARMS}
        self.samples = {}
        self.trace = {}

    def calibration(self, layer, x, routes):
        if self.key == "inkling" and 6 <= layer < 18:
            visits = self.samples.pop(layer)
            self.trace[layer] = [
                hashlib.sha256(ids.numpy().tobytes()).hexdigest() for _, ids, _ in visits
            ]
            return stack_visits(visits, len(routes))
        x = x[:768]
        # Allocate extra weight to less decisive routing decisions.
        strength = torch.zeros(len(x))
        for take, weight in routes:
            keep = take < len(x)
            strength.index_add_(0, take[keep], weight[keep].flatten().square())
        importance = (strength.mean() / strength.clamp_min(1e-8)).clamp(0.5, 2).sqrt()
        result = []
        for take, weight in routes:
            keep = take < len(x)
            take = take[keep]
            w = weight[keep]
            if self.key == "lfm":
                w = w * importance[take, None]
            result.append((take, w))
        return x, result

    def plans(self, layer, records, nominal, facts):
        return super().plans(layer, records, nominal, facts)[: len(ARMS)]

    def refine(self, net, records, plans, variants, flat, routes, original, ident, coder, pool):
        modes = dict(variants)
        variants.update({"fit_" + k: v for k, v in modes.items()})

        @torch.inference_mode()
        def one(j):
            take, w = routes[j]
            train = int((take < len(flat) * 3 // 4).sum())
            label = plans[1][j]
            mode = modes[label]
            if not mode[-1] or train < 6 or len(take) - train < 2:
                return
            x = flat.index_select(0, take)
            mats = original(j)
            _, payload, gains = records[j]
            teacher = ex.activation(net, x, mats, [0] * len(mode))
            down = len(mode) - 1
            for i, frame in payload[label].items():
                mats[i, mode[i]] = coder.transcode(
                    frame, mode[i], ident(i, j), shape=tuple(mats[i, 0].shape)
                )[0]
            if down == 1:
                g, u = (x @ mats[0, mode[0]].T).chunk(2, -1)
            else:
                g, u = (x @ mats[i, mode[i]].T for i in range(2))
            new = distill.fit_down(
                net.activation(g, u),
                teacher,
                w,
                mats[down, mode[-1]],
                payload[label][down],
                mode[-1],
                train,
                coder,
                ident(down, j),
            )
            if new is not None:
                updated = "fit_" + label
                payload[updated] = {**payload[label], down: new}
                gains.add(updated)
                for plan in plans[2:]:
                    plan[j] = updated

        list(pool.map(one, range(len(records))))

    def repair(self, layer, flat, out):
        step = len(self.visits)
        self.visits.append(layer)
        for name in ("joint",):
            a = ARMS.index(name)
            if not self.layouts[name]:
                continue
            y, info, data = base.residual(flat[a], out[a], out[0])
            if not info:
                continue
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
    # Choose between scale fitting and joint recovery before either confirmation panel is scored.
    def cost(a):
        row = dev[a]
        return (
            max(0, row["paired"]["change_percent"] - 2),
            1 - row["top1"],
            row["kl"],
            row["ppl"],
        )

    return min((a for a in ("joint", "fit_target") if dev[a]["bytes"] <= base.LIMITS[key]), key=cost)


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
        "calibration_routes": ledger.trace,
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
