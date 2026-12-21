"""Sensitivity of Glimmer's three feed-forward projections on development text."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import glimmer_allocate as alloc
from scripts import glimmer_blocks as blocks
from scripts import glimmer_mixed as mix
from scripts import glimmer_screen as screen
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl
from scripts.verify_shortlist_experts import require

PARENT = "6f38b52799cc7ba29cd90f210ecd66bf52c9ddb95ed9fc4a1bb60b864cf1d3be"
ROLES = (*gs.ROLES, "ffn_down")
LAYERS = 52
COUNT = blocks.COUNT
ARMS = ("parent", "global", "three", "conservative", "balanced")


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def inputs(parent, results):
    model = read(results, "model")
    require(
        model["sha256"] == PARENT
        and model["precision"] == gl.ev.digest(results / "precision.bin")
        and read(results, "lock")["model"] == gl.ev.digest(results / "model.json"),
        "parent identity",
    )
    return alloc.inputs(parent, results)


def matrices(root, index, coder, i):
    source = mix.get(root, str(i))
    w, low = {}, {}
    for name, info, data in gs.tensors(index, i, source):
        role = name.split(".")[2]
        w[role] = gl.tensor(coder, info, data).to("mps")
        if role in ROLES:
            low[role] = screen.pair(coder, data, tuple(w[role].shape))
    return w, low


def measure(states, w, low, i):
    # Compare projected residual energy in the same units for each matrix.
    # Separating diagonal input energy from the per-neuron derivative avoids
    # materialising a per-token Hessian for 399 million parameters.
    stats = []
    for part in states.split(8):
        x = part.to("mps")
        y = gl.norm(x, w["attn_norm"])
        attn = gl.attention(y, w, i % 4 != 3)
        gate = F.linear(y, w["attn_gate"]).sigmoid()
        x = x + gl.norm(F.linear(attn * gate, w["attn_output"]), w["post_attention_norm"], 1e-8)
        z = gl.norm(x, w["ffn_norm"])
        g, u = (F.linear(z, w[k]) for k in gs.ROLES)
        s = g.sigmoid()
        a = g * s
        h = a * u
        down = F.linear(h, w["ffn_down"])
        r = gl.norm(down, w["post_ffw_norm"], 1e-8)
        part.copy_((x + r).cpu())
        gain = down.square().mean(-1, keepdim=True).clamp_min(1e-8).reciprocal()
        derivative = s + a * (1 - s)

        def avg(v):
            return v[:, 1:].mean((0, 1))

        stats.append(
            (
                avg(z.square()),
                avg((derivative * u).square() * gain),
                avg(a.square() * gain),
                avg(h.square() * gain),
                avg(r.square()).mean(),
                avg((x + r).square()).mean(),
            )
        )
    z2, dg, du, h2, rms, residual = (torch.stack(v).mean(0) for v in zip(*stats, strict=True))
    post = w["post_ffw_norm"].square()
    sensitivity = (w["ffn_down"].square() * post[:, None]).sum(0)
    loss = []
    for role, energy, gain in zip(
        ROLES, (z2, z2, h2), (dg * sensitivity, du * sensitivity, post), strict=True
    ):
        err = (w[role] - low[role]).square()
        err *= energy
        cost = err.view(len(gain), -1, 256).sum(-1) * gain[:, None]
        loss.append(cost.flatten())
    score = torch.stack(loss).cpu().numpy()
    require(score.shape == (3, COUNT) and np.isfinite(score).all() and score.min() >= 0, "bad cost")
    return score, float(rms), float(residual)


@torch.inference_mode()
def calibrate(root, parent, results):
    torch.set_num_threads(3)
    t = time.monotonic()
    folder = root / "cost"
    folder.mkdir()
    ids, _ = inputs(parent, results)
    rows = []
    index = gl.hub.load(gl.KEY)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "reference.dylib"
        gl.codec.build(path)
        coder = gl.codec.Codec(path)
        hidden = gs.teacher(root, ids[: alloc.CAL], coder)
        for i in range(LAYERS):
            while not (root / "cache" / str(i)).exists():
                if time.monotonic() - t > 2400:
                    raise TimeoutError("Missing teacher shard")
                time.sleep(1)
            alloc.reserve(root, 128 << 20)
            w, low = matrices(root, index, coder, i)
            costs, scale, residual = measure(hidden, w, low, i)
            dest = folder / f"{i}.npy"
            with dest.open("xb") as f:
                np.save(f, costs, allow_pickle=False)
            rows.append(
                {
                    "digest": gl.ev.digest(dest),
                    "ffn": scale,
                    "residual": residual,
                    "risk": costs.sum(1, dtype="f8").tolist(),
                }
            )
            del w, low
            torch.mps.empty_cache()
            print(
                i,
                round(time.monotonic() - t, 1),
                round(scale, 4),
                round(residual, 4),
                alloc.reserve(root),
                flush=True,
            )
    gl.write(
        root / "risk.json",
        {
            "parent": PARENT,
            "development": gl.ev.digest(results / "lock.json"),
            "calibration": alloc.CAL,
            "roles": ROLES,
            "layers": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "results"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    calibrate(a.root, a.parent, a.results)
