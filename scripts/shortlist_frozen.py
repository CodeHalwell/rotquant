"""Replay teacher refits using captured scale bytes and the original residuals."""

import json

import numpy as np
import torch

from rotquant.eval.holdouts import require_reservation
from scripts import shortlist_confirm as confirm
from scripts import shortlist_teacher as recipe
from scripts.shortlist_fidelity import sha


def restore(old, folder, parent, key):
    from scripts.verify_shortlist_experts import verify

    verify(parent, set(), quiet=True)
    ref = confirm.read(parent, "lock")
    if (
        ref["model"] != key
        or "frozen" in ref
        or ref["policy"] != json.loads(json.dumps(recipe.policy(key)))
    ):
        raise ValueError("Wrong original recipe")
    lock = confirm.read(old, "lock")
    docs = lock["documents"]
    raw = (old / "lock.json").read_bytes()
    run = str(old) + "/" + sha(raw)
    held = docs[confirm.SPLIT :]
    require_reservation(
        "runs/holdouts.sqlite3",
        confirmation=[r[k] for r in held for k in ("source", "window")],
        run_id=run,
    )
    if old == parent:
        return docs, None
    if (
        len(docs) != recipe.TOTAL
        or docs[: confirm.SPLIT] != ref["documents"][: confirm.SPLIT]
        or lock != dict(ref, documents=docs, frozen=confirm.identity(parent))
        or (old / "resumed").exists()
        or any((old / f"{name}.json").exists() for name in ("scores", "selection", "panels"))
    ):
        raise ValueError("Expected an unscored frozen reservation")
    with (folder / "lock.json").open("xb") as f:
        f.write(raw)
    return docs, {
        "run_id": run,
        "documents": len(held),
        "fresh": True,
        "status": "fresh",
        "overlap_count": 0,
        "previous_runs": [],
        "digest": sha("\n".join(sorted(r["source"] for r in held)).encode()),
        "lock_sha256": sha(raw),
        "source": recipe.SOURCE,
        "resumed_from": run,
    }


def scales(frame, bits):
    return frame.reshape(-1, 2 + 16 * bits)[:, :2]


class Capture(recipe.Recovery):
    def refine(self, net, records, plans, variants, *args):
        super().refine(net, records, plans, variants, *args)
        layer = self.layers[-1]
        with (self.folder / f"{layer}.json").open("x") as f:
            json.dump([plans, [sorted(rec[2]) for rec in records]], f)
        with (self.folder / f"{layer}.bin").open("xb") as f:
            for j, (_, payload, _) in enumerate(records):
                for label in sorted({p[j] for p in plans}):
                    for i, frame in sorted(payload[label].items()):
                        f.write(scales(frame, variants[label][i]).tobytes())


class Replay(recipe.Recovery):
    def __init__(self, index, folder, parent, capture):
        super().__init__(index, folder)
        self.parent, self.capture = parent, capture
        if confirm.read(capture, "verified") != confirm.identity(parent):
            raise ValueError("Capture mismatch")
        self.ref = confirm.read(parent, "selection")
        self.trace = self.ref["calibration_routes"]

    def calibration(self, layer, x, routes):
        return x[:0], routes

    def plans(self, layer, records, nominal, facts):
        plans, gains = confirm.read(self.capture, str(layer))
        for (_, _, row), g in zip(records, gains, strict=True):
            row.update(g)
        return plans

    def refine(self, net, records, plans, variants, *args):
        variants.update({"fit_" + k: v for k, v in variants.items()})
        with (self.capture / f"{self.layers[-1]}.bin").open("rb") as f:
            for j, (_, payload, _) in enumerate(records):
                for label in sorted({p[j] for p in plans}):
                    frames = {}
                    for i, frame in sorted(payload[label.removeprefix("fit_")].items()):
                        frames[i] = frame.copy()
                        view = scales(frames[i], variants[label][i])
                        view[:] = np.frombuffer(f.read(view.size), dtype="u1").reshape(view.shape)
                    payload[label] = frames
            if f.read(1):
                raise ValueError("Extra scale bytes")

    def repair(self, layer, flat, out):
        step = len(self.visits)
        self.visits.append(layer)
        for name, rows in self.ref["adapters"].items():
            for row in rows:
                if row["visit"] != step:
                    continue
                filename = f"{name}-{step}.fp16"
                data = (self.parent / filename).read_bytes()
                if sha(data) != row["sha256"] or row["layer"] != layer:
                    raise ValueError("Adapter mismatch")
                with (self.folder / filename).open("xb") as f:
                    f.write(data)
                a = self.arms.index(name)
                x = flat[a] if row["source"] == "input" else out[a]
                r = row["rank"]
                left, right = torch.from_numpy(np.frombuffer(data, "<f2").astype("f4")).chunk(2)
                out[a] += ((x @ left.reshape(-1, r)) @ right.reshape(r, -1)) * row["scale"]
                self.adapters[name].append(row)
        return out
