"""Matched Q4 teacher recovery with a fixed byte budget, including loop visits."""

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from scripts import shortlist_eval as ev
from scripts import shortlist_experts as ex
from scripts.qwen4_route_residual import _balance

LIMITS = {"lfm": 11_000_000_000, "inkling": 12_000_000_000}
FIRST = {"lfm": 9, "inkling": 4}
ARMS = ("input", "previous", "repair_previous", "target", "repair_target", "middle")
PAIRS = {"repair_previous": "previous", "repair_target": "target"}


def policy(key):
    return {
        "version": "expert-recovery-1",
        "sha256": ev.digest(Path(__file__)),
        "start": FIRST[key],
        "target": LIMITS[key],
        "arms": ARMS,
        "fit_docs": 6,
        "guard_docs": 2,
        "cal": ex.CAL,
        "dev": ex.DEV,
    }


def residual(x, y, reference, train=576, limit=768):
    """Fit reduced rank ridge factors in sample space. Pick only on calibration."""
    if not 0 < train < limit <= len(y):
        raise ValueError("invalid recovery split")
    error = reference[:limit] - y[:limit]
    baseline = float(error[train:].square().sum())
    best = baseline
    factors = None
    if baseline == 0:
        return y, {}, b""
    Q, R = torch.linalg.qr(error[:train].T, mode="reduced")
    for kind, features in (("input", x), ("output", y)):
        z = features[:train]
        gram = z @ z.T
        ridge = gram.diagonal().mean().clamp_min(1.0e-12)
        for strength in (0.25, 2.0):
            # Ridge prediction is X' X^T (X X^T + lambda I)^-1 E.
            reg = gram.clone()
            reg.diagonal().add_(ridge * strength)
            inv = torch.cholesky_solve(error[:train], torch.linalg.cholesky(reg))
            # E^T G (G+lambda I)^-1 E in the thin QR basis of E^T.
            cross = R @ gram @ torch.cholesky_solve(R.T, torch.linalg.cholesky(reg))
            _, u = torch.linalg.eigh((cross + cross.T) * 0.5)
            for rank in (4, 24):
                basis = Q @ u[:, -rank:]
                left, right = _balance(z.T @ (inv @ basis), basis.T)
                predicted = (features[train:limit] @ left.float()) @ right.float()
                for shrink in (0.5, 1.0):
                    loss = float((error[train:] - predicted * shrink).square().sum())
                    if loss < best:
                        best = loss
                        factors = kind, left, right, shrink, strength
    if factors is None or best > baseline * 0.999:
        return y, {}, b""
    kind, left, right, scale, strength = factors
    features = x if kind == "input" else y
    correction = (features @ left.float()) @ right.float() * scale
    raw = left.numpy().tobytes() + right.numpy().tobytes()
    return (
        y + correction,
        {
            "source": kind,
            "rank": left.size(1),
            "scale": scale,
            "ridge": strength,
            "guard_ratio": best / baseline,
        },
        raw,
    )


class Recovery(ex.Mixed):
    def __init__(self, index, folder):
        self.key = index["key"]
        self.index = index
        self.start = FIRST[self.key]
        self.arms = ARMS
        self.layouts = {a: {} for a in self.arms}
        self.proof = {}
        self.stats = {a: [] for a in self.arms}
        self.layers = []
        self.cache = {}
        self.visits = []
        self.adapters = {a: [] for a in self.arms}
        self.folder = folder

    def variants(self, layer):
        if self.key == "lfm":
            return {
                "up3": (0, 3, 3),
                "up2": (0, 2, 3),
                "both3": (3, 3, 3),
                "down2": (3, 3, 2),
                "all2": (2, 2, 2),
            }
        return {"gate2": (2, 3), "all2": (2, 2)}

    def plans(self, layer, records, nominal, facts):
        orig = ["original"] * len(records)
        old = ex.schedule(self.key, True)["save75_95" if self.key == "lfm" else "save90_99"]
        allowed = {"original", "w3", "w2", "gate3", "down3"}
        costs = [row[0] for row in records]
        prior = ex.allocate(
            [{k: v for k, v in c.items() if k in allowed} for c in costs],
            nominal * old.get(layer, 0) // 100,
        )
        # Earlier layers use a smaller share of the byte reduction.
        full = sum(t["bytes"] - math.prod(t["shape"]) // 128 * 50 for t in facts)
        if self.key == "lfm":
            pct = 83 if layer < 16 else 102
            mid = 32 if layer < 16 else 67
        else:
            pct = 102 if layer < 18 else 105
            mid = 47 if layer < 18 else 99
        # Unseen experts remain protected.
        target = ex.allocate(costs, full * pct // 100)
        middle = ex.allocate(costs, full * mid // 100)
        return [orig, prior, prior, target, target, middle]

    def remember(self, layer, records, plans):
        if self.key != "inkling" or not 6 <= layer < 18:
            return
        path = self.scratch / f"frames{layer}"
        if shutil.disk_usage(self.scratch).free < 10 << 30:
            raise OSError("Not enough space for fixed loop frames")
        spans = []
        digest = hashlib.sha256()
        with path.open("xb") as f:
            for j, (_, payload, _) in enumerate(records):
                offsets = {}
                for label in sorted({p[j] for p in plans}):
                    offsets[label] = {}
                    for i, frame in payload[label].items():
                        offsets[label][i] = (f.tell(), frame.nbytes)
                        digest.update(frame)
                        f.write(frame)
                spans.append(offsets)
        self.cache[layer] = path, digest.hexdigest(), spans, plans

    def replay(self, layer):
        path, digest, spans, plans = self.cache[layer]
        raw = np.memmap(path, mode="r", dtype="u1")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Changed loop bytes")
        records = []
        for row in spans:
            payload = {
                label: {i: raw[start : start + n] for i, (start, n) in frames.items()}
                for label, frames in row.items()
            }
            records.append(({}, payload, set()))
        return records, plans

    def repair(self, layer, flat, out):
        step = len(self.visits)
        self.visits.append(layer)
        for a, name in enumerate(self.arms):
            if name not in (*PAIRS, "middle") or not self.layouts[name]:
                continue
            y, info, data = residual(flat[a], out[a], out[0])
            if info:
                out[a] = y
                dest = self.folder / f"{name}-{step}.fp16"
                with dest.open("xb") as f:
                    f.write(data)
                self.adapters[name].append(
                    {
                        **info,
                        "visit": step,
                        "layer": layer,
                        "bytes": len(data),
                        "sha256": ev.digest(dest),
                    }
                )
        return out

    def summary(self):
        result = super().summary()
        for a, items in self.adapters.items():
            if items:
                raw = json.dumps(items, sort_keys=True, separators=(",", ":")).encode()
                result[a]["adapter_bytes"] = len(raw) + sum(row["bytes"] for row in items)
                result[a]["bytes"] += result[a]["adapter_bytes"]
        return result


def evaluate(folder, ledger, h, ids, head, head_info, net, coder, score, protocol):
    arms = ledger.arms
    sizes = ledger.summary()
    h = h.reshape(len(arms), ex.TOTAL, 96, -1)

    def run(sl):
        rows = {}
        for group in (arms[:3], ("input", *arms[3:])):
            selected = torch.cat([h[arms.index(a), sl] for a in group])
            part = score(net, selected, ids[sl], head, head_info, coder, group, True)
            if rows:
                if not np.allclose(
                    part["input"]["per_chunk_nll"], rows["input"]["per_chunk_nll"], atol=1e-5
                ):
                    raise ValueError("Teacher mismatch")
                del part["input"]
            rows.update(part)
        for a, r in rows.items():
            r.update(sizes[a])
            r["paired"] = ev.paired(rows["input"], r)
        return rows

    dev = run(slice(ex.CAL, ex.CAL + ex.DEV))
    lock = {
        "dev": dev,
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
    protocol.update(selection_sha256=ex.sf.sha(data), routing_scope="all splits", holdout_arms=arms)
    print(
        "locked",
        [
            (a, round(v["paired"]["change_percent"], 3), round(v["bytes"] / 1e9, 3))
            for a, v in dev.items()
        ],
        flush=True,
    )
    return run(slice(ex.CAL + ex.DEV, None))
