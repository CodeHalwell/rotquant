"""Second pass: distil FP16 down scales without changing any integer planes."""

import math
from pathlib import Path

import torch

from scripts import qwen4_scale_distill as sd
from scripts import shortlist_eval as ev
from scripts import shortlist_experts as ex
from scripts import shortlist_recovery as base

ARMS = ("input", "previous", "target", "fit_target", "balanced", "fit_balanced")
PAIRS = {"fit_target": "target", "fit_balanced": "balanced"}
evaluate = base.evaluate


def policy(key):
    return {
        **base.policy(key),
        "version": "expert-distill-2",
        "arms": ARMS,
        "distill_sha256": ev.digest(Path(__file__)),
        "minimum_bytes": 2000,
    }


def fit_down(z, teacher, weight, restored, frame, bits, train, coder, name):
    """Adapt the Qwen4 block ridge solve to the interleaved RotQuant format."""
    if train < 6 or len(z) - train < 2:
        return None
    old = torch.from_numpy(frame.reshape(-1, 2 + 16 * bits)[:, :2].copy().view("<f2")).reshape(
        1, len(restored), -1
    )
    err = teacher - z @ restored.T
    importance = weight.flatten().square()
    delta = sd._correction(
        z[:train][None], err[:train][None], importance[:train][None], restored[None], 1.0
    )
    proposed = sd._round(old, delta)
    raw = frame.copy()
    scales = raw.reshape(-1, 2 + 16 * bits)[:, :2].view("<f2")
    scales[:] = proposed.numpy().reshape(-1, 1)
    actual = coder.transcode(raw, bits, name, shape=tuple(restored.shape))[0]
    updated = teacher - z @ actual.T

    def loss(residual, sl):
        return (importance[sl, None] * residual[sl].square()).sum()

    if loss(updated, slice(train, None)) >= loss(err, slice(train, None)) or loss(
        updated, slice(train)
    ) >= loss(err, slice(train)):
        return None
    return raw


class Recovery(base.Recovery):
    def __init__(self, index, folder):
        super().__init__(index, folder)
        self.arms = ARMS
        self.layouts = {a: {} for a in self.arms}
        self.stats = {a: [] for a in self.arms}
        self.adapters = {a: [] for a in self.arms}

    def plans(self, layer, records, nominal, facts):
        orig, prior, _, target, _, _ = super().plans(layer, records, nominal, facts)
        # Prefer intermediate rates to a large step from original to W2.
        costs = [
            {k: (size, error * (1.8 if k == "all2" else 1)) for k, (size, error) in c.items()}
            for c, _, _ in records
        ]
        full = sum(t["bytes"] - math.prod(t["shape"]) // 128 * 50 for t in facts)
        if self.key == "lfm":
            pct = 64 if layer < 15 else 107
        else:
            pct = 89 if layer < 18 else (121 if layer < 20 else 120)
        balanced = ex.allocate(costs, full * pct // 100)
        return [orig, prior, target, target.copy(), balanced, balanced.copy()]

    def refine(self, net, records, plans, variants, flat, routes, original, ident, coder, pool):
        modes = dict(variants)
        for label, mode in modes.items():
            variants["fit_" + label] = mode

        @torch.inference_mode()
        def one(j):
            take, w = routes[j]
            fit_count = int((take < 576).sum())
            keep = take < 768
            if fit_count < 6 or int(keep.sum()) - fit_count < 2:
                return
            selected = {plans[a][j] for a in (2, 4)}
            active = [k for k in selected if modes[k][-1]]
            if not active:
                return
            x = flat.index_select(0, take[keep])
            mats = original(j)
            _, payload, gains = records[j]
            teacher = ex.activation(net, x, mats, [0] * len(mats))
            for label in active:
                mode = modes[label]
                down = len(mode) - 1
                for i, frame in payload[label].items():
                    mats[i, mode[i]] = coder.transcode(
                        frame, mode[i], ident(i, j), shape=tuple(mats[i, 0].shape)
                    )[0]
                if down == 1:
                    g, u = (x @ mats[0, mode[0]].T).chunk(2, -1)
                else:
                    g, u = (x @ mats[i, mode[i]].T for i in range(2))
                new = fit_down(
                    net.activation(g, u),
                    teacher,
                    w[keep],
                    mats[down, mode[-1]],
                    payload[label][down],
                    mode[-1],
                    fit_count,
                    coder,
                    ident(down, j),
                )
                if new is None:
                    continue
                updated = "fit_" + label
                payload[updated] = {**payload[label], down: new}
                gains.add(updated)
                for a in (3, 5):
                    if plans[a][j] == label:
                        plans[a][j] = updated

        list(pool.map(one, range(len(records))))

    def repair(self, layer, flat, out):
        self.visits.append(layer)
        return out
