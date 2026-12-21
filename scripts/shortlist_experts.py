"""Select rotated expert frames by measured routed output distortion per byte saved."""

import hashlib
import itertools
import json
import math
import sqlite3
import sysconfig
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts import shortlist_eval as ev
from scripts import shortlist_fidelity as sf

CAL, DEV, TEST = 8, 16, 32
TOTAL = CAL + DEV + TEST
# Percent of each layer's all-W3 saving. LFM only changes down projections.
BUDGETS = {"lfm": (54, 65, 80, 95), "inkling": (78, 85, 95, 105)}
START = {"lfm": 24, "inkling": 20}
PRIOR = {"lfm": 14398751396, "inkling": 15320599885}


def schedule(key, refine=False):
    # Map each arm to a per-layer percentage of the uniform W3 saving.
    if not refine:
        return {
            f"save{n}": {i: n for i in range(START[key], 40 if key == "lfm" else 24)}
            for n in BUDGETS[key]
        }
    if key == "lfm":
        return {
            ("incumbent" if prefix == 0 else f"save{prefix}_{tail}"): {
                i: prefix if i < 24 else tail for i in range(12, 40)
            }
            for prefix, tail in ((0, 95), (25, 95), (50, 95), (75, 95), (95, 105))
        }
    if key != "inkling":
        raise ValueError("Unsupported refinement")
    return {
        f"save{prefix}_{tail}": {18: prefix, 19: prefix, **{i: tail for i in range(20, 24)}}
        for prefix, tail in ((30, 95), (50, 95), (70, 97), (90, 99))
    }


def documents(key, minimum=4000, total=TOTAL):
    db = Path("runs/holdouts.sqlite3")
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        used = {row[0] for row in conn.execute("SELECT digest FROM seen")}
    groups = []
    for root, ext in [
        (Path("/opt/homebrew/share/doc/git-doc"), "adoc"),
        (Path(sysconfig.get_path("stdlib")), "py"),
    ]:
        files = [
            p
            for pattern in (f"*.{ext}", f"*/*.{ext}")
            for p in root.glob(pattern)
            if p.parent.name not in ("site-packages", "encodings") and p.stat().st_size > minimum
        ]
        group = []
        for p in sorted(
            files, key=lambda p: sf.sha((key + "/experts1/" + str(p.relative_to(root))).encode())
        ):
            digest = ev.digest(p)
            if digest in used:
                continue
            used.add(digest)
            group.append(p)
            if len(group) == total // 2:
                break
        if len(group) != total // 2:
            raise ValueError("Not enough unused documents")
        groups.append(group)
    return [p for pair in zip(*groups, strict=True) for p in pair]


def allocate(options, budget):
    """Merge each expert's lower convex hull by incremental cost per saved byte."""
    steps = []
    for j, choices in enumerate(options):
        hull = []
        for mode, (size, error) in sorted(choices.items(), key=lambda item: item[1]):
            if not math.isfinite(error) or error < 0 or size < 0:
                raise ValueError("invalid distortion or saving")
            if hull and size == hull[-1][0]:
                continue
            while len(hull) > 1:
                a, b = hull[-2:]
                if (b[1] - a[1]) * (size - b[0]) < (error - b[1]) * (b[0] - a[0]):
                    break
                hull.pop()
            hull.append((size, error, mode))
        if hull[0] != (0, 0, "original"):
            raise ValueError("Missing original")
        for a, b in itertools.pairwise(hull):
            steps.append(((b[1] - a[1]) / (b[0] - a[0]), j, b[2], b[0] - a[0]))
    result = ["original"] * len(options)
    saved = 0
    for _, j, mode, delta in sorted(steps):
        if saved >= budget:
            break
        result[j] = mode
        saved += delta
    return result


def activation(net, x, mats, modes):
    if len(modes) == 2:
        gate, up = (x @ mats[0, modes[0]].T).chunk(2, -1)
    else:
        gate, up = (x @ mats[i, modes[i]].T for i in range(2))
    return net.activation(gate, up) @ mats[len(modes) - 1, modes[-1]].T


def fit(net, x, route, mats, modes, frame, coder, name, limit):
    take, weight = route
    keep = take < limit
    if not keep.any():
        return frame, None, False
    x = x.index_select(0, take[keep])
    weight = weight[keep]
    target = activation(net, x, mats, [0] * len(modes)) * weight
    y = activation(net, x, mats, modes) * weight
    err = float((y - target).square().sum())
    if len(x) < 4 or not modes[-1]:
        return frame, err, False
    gain = 1 + float(((target - y) * y).sum() / y.square().sum().clamp_min(1e-16)) * len(x) / (
        len(x) + 16
    )
    trial = frame.copy()
    scales = trial.reshape(-1, 2 + 16 * modes[-1])[:, :2].view("<f2")
    scales[:] = (scales.astype("f4") * np.clip(gain, 0.9, 1.1)).astype("<f2")
    if np.array_equal(frame, trial) or not np.isfinite(scales).all():
        return frame, err, False
    pos = (len(modes) - 1, modes[-1])
    updated = dict(mats)
    updated[pos] = coder.transcode(trial, pos[1], name, shape=tuple(mats[pos].shape))[0]
    new = float((activation(net, x, updated, modes) * weight - target).square().sum())
    return (trial, new, True) if new < err else (frame, err, False)


class Mixed:
    def __init__(self, index, refine=False):
        self.key = index["key"]
        self.index = index
        self.targets = schedule(self.key, refine)
        self.start = min(min(plan) for plan in self.targets.values())
        self.arms = ("input", "prior", *self.targets)
        self.layouts = {a: {} for a in self.arms}
        self.proof = {}
        self.stats = {a: [] for a in self.arms}
        self.layers = []

    def layer(self, net, layer, names, banks, scales, facts, flat, maps, pool, coder):
        replay = layer in self.layers
        recovery = hasattr(self, "repair")
        if replay and not recovery:
            raise ValueError("Only single-pass expert banks are supported")
        if not replay:
            self.layers.append(layer)
        count = len(maps[0])
        down = len(names) - 1
        full = (3, 3) if down == 1 else (0, 0, 3)
        variants = {"original": (0,) * len(names), "w3": full, "w2": (*full[:-1], 2)}
        if down == 1:
            variants.update(down3=(0, 3), gate3=(3, 0))

        if recovery:
            variants.update(self.variants(layer))

        def original(j):
            mats = {
                (i, 0): coder.read(
                    bank(j), facts[i]["type"], tuple(reversed(facts[i]["shape"][:-1]))
                )
                for i, bank in enumerate(banks)
            }

            for i, scale in enumerate(scales):
                if scale is not None:
                    mats[i, 0].mul_(float(scale[j]))
            return mats

        def ident(i, j):
            return f"{names[i]}/{j}"

        cal_x, cal_routes, limit = flat[0], maps[0], CAL * 96
        if not replay and hasattr(self, "calibration"):
            cal_x, cal_routes = self.calibration(layer, cal_x, cal_routes)
            limit = len(cal_x)

        @torch.inference_mode()
        def measure(j):
            mats = original(j)
            frames = {}
            for i in range(len(names)):
                for bits in {v[i] for v in variants.values()} - {0}:
                    mats[i, bits], frames[i, bits] = coder.transcode(mats[i, 0], bits, ident(i, j))
            costs = {"original": (0, 0)}
            payload = {"original": {}}
            gains = set()
            for label, mode in variants.items():
                if label == "original":
                    continue
                part = {i: frames[i, b] for i, b in enumerate(mode) if b}
                frame, err, changed = fit(
                    net,
                    cal_x,
                    cal_routes[j],
                    mats,
                    mode,
                    part.get(down),
                    coder,
                    ident(down, j),
                    limit,
                )
                if changed:
                    part[down] = frame
                    gains.add(label)
                payload[label] = part
                if err is not None:
                    costs[label] = (sum(len(banks[i](j)) - v.nbytes for i, v in part.items()), err)
            return costs, payload, gains

        if replay:
            records, plans = self.replay(layer)
            if hasattr(self, "refine"):
                variants.update({"fit_" + k: v for k, v in variants.items()})
        else:
            records = list(pool.map(measure, range(count)))
            nominal = sum(
                t["bytes"] - math.prod(t["shape"]) // 128 * 50
                for t, b in zip(facts, full, strict=True)
                if b
            )
            if recovery:
                plans = self.plans(layer, records, nominal, facts)
                if hasattr(self, "refine"):
                    self.refine(
                        net,
                        records,
                        plans,
                        variants,
                        cal_x,
                        cal_routes,
                        original,
                        ident,
                        coder,
                        pool,
                    )
                self.remember(layer, records, plans)
            else:
                prior = layer >= (32 if self.key == "lfm" else 21)
                plans = [["original"] * count, ["w3" if prior else "original"] * count]
                for plan in self.targets.values():
                    pct = plan[layer]
                    plans.append(allocate([r[0] for r in records], nominal * pct // 100))
            for arm, plan in zip(self.arms, plans, strict=True):
                self.stats[arm].append(
                    {
                        "layer": layer,
                        "counts": dict(Counter(plan)),
                        "gains": sum(mode in records[j][2] for j, mode in enumerate(plan)),
                    }
                )
                for i, name in enumerate(names):
                    tags = [variants[mode][i] for mode in plan]
                    if not any(tags):
                        continue
                    self.layouts[arm][name] = tags
                    digest = hashlib.sha256()
                    size = 0
                    for j, bits in enumerate(tags):
                        frame = records[j][1][plan[j]][i] if bits else banks[i](j)
                        expected = (
                            math.prod(facts[i]["shape"][:-1]) // 128 * (2 + 16 * bits)
                            if bits
                            else facts[i]["bytes"] // count
                        )
                        if len(frame) != expected:
                            raise ValueError("Incomplete expert")
                        digest.update(frame)
                        size += expected
                    self.proof[arm + "/" + name] = [size, digest.hexdigest()]
        out = torch.zeros_like(flat)

        @torch.inference_mode()
        def apply(j):
            mats = original(j)
            result = []
            decoded = {}
            for a, plan in enumerate(plans):
                take, weight = maps[a][j]
                if not len(take):
                    continue
                label = plan[j]
                for i, frame in records[j][1][label].items():
                    b = variants[label][i]
                    if id(frame) not in decoded:
                        decoded[id(frame)] = coder.transcode(
                            frame, b, ident(i, j), shape=tuple(mats[i, 0].shape)
                        )[0]
                    mats[i, b] = decoded[id(frame)]
                y = activation(net, flat[a].index_select(0, take), mats, variants[label])
                result.append((a, take, y * weight))
            return result

        for batch in pool.map(apply, range(count)):
            for a, take, y in batch:
                out[a].index_add_(0, take, y)
        return self.repair(layer, flat, out) if recovery else out

    def summary(self):
        if self.layers != list(range(self.start, 40 if self.key == "lfm" else 24)):
            raise ValueError("Incorrect coverage")
        result = {}
        for a, layout in self.layouts.items():
            # One byte per expert in a bank, including original-format rows.
            header = (
                json.dumps(
                    {
                        "format": "rq-mixed-experts-v1",
                        "source": self.index["sha256"],
                        "banks": sorted(layout),
                        "group": 128,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
                + b"\n"
                + b"".join(bytes(layout[k]) for k in sorted(layout))
                if layout
                else b""
            )
            size = (
                self.index["bytes"]
                + len(header)
                + sum(
                    self.proof[a + "/" + k][0] - self.index["tensors"][k]["bytes"] for k in layout
                )
            )
            result[a] = {
                "bytes": size,
                "header_bytes": len(header),
                "header_sha256": sf.sha(header),
                "changed_banks": len(layout),
                "retained": False,
            }
        return result

    def proofs(self):
        return self.proof


def choose(dev):
    under = [a for a in dev if a.startswith("save") and dev[a]["bytes"] < dev["prior"]["bytes"]]
    if not under:
        raise ValueError("No smaller candidates")
    eligible = [
        a
        for a in under
        if max(dev[a]["paired"]["change_percent"], dev[a]["paired"]["one_sided_upper_95_percent"])
        < 2
    ]
    if eligible:
        return min(eligible, key=lambda a: dev[a]["bytes"])
    return min(under, key=lambda a: dev[a]["paired"]["one_sided_upper_95_percent"])


def evaluate(folder, ledger, h, ids, head, head_info, net, coder, score, protocol):
    arms = ledger.arms
    sizes = ledger.summary()
    h = h.reshape(len(arms), TOTAL, 96, -1)

    def run(names, sl):
        selected = torch.cat([h[arms.index(a), sl] for a in names])
        rows = score(net, selected, ids[sl], head, head_info, coder, names, True)
        for a, r in rows.items():
            r.update(sizes[a])
            r["paired"] = ev.paired(rows["input"], r)
        return rows

    dev = run(arms, slice(CAL, CAL + DEV))
    winner = choose(dev)
    lock = {
        "winner": winner,
        "dev": dev,
        "layouts": ledger.layouts,
        "stats": ledger.stats,
        "banks": ledger.proof,
        "reservation": protocol["lock_sha256"],
    }
    data = json.dumps(lock, sort_keys=True, allow_nan=False).encode()
    with (folder / "selection.json").open("xb") as f:
        f.write(data)
    protocol.update(
        selection_sha256=sf.sha(data),
        winner=winner,
        routing_scope="all tokens including calibration and development",
    )
    print(
        "locked",
        winner,
        [
            (a, round(v["paired"]["change_percent"], 3), round(v["bytes"] / 1e9, 3))
            for a, v in dev.items()
        ],
        flush=True,
    )
    controls = tuple(a for a in arms if not a.startswith("save"))
    return run((*controls, winner), slice(CAL + DEV, None))
