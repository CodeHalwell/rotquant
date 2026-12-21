"""Glimmer activation-aware row allocation. Selection consumes development windows only."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rotquant.eval.holdouts import record_development
from scripts import glimmer_languages as lang
from scripts import glimmer_metal_eval as ev
from scripts import glimmer_study as gl

ROLES = ("ffn_gate", "ffn_up")
DEV = 64
CAL = 32
WIDTH = 6656
FFN = 19968


def keys(docs):
    return [d[k] for d in docs for k in ("source", "passage", "window")]


def windows(root):
    data = json.loads((root / "windows.json").read_bytes())
    ids = torch.tensor(data["ids"])
    docs = data["documents"]
    if (
        data["revision"] != lang.REVISION
        or ids.shape != (224, lang.LENGTH)
        or ids.dtype != torch.long
        or ids.min() < 0
        or ids.max() >= 202048
        or len(set(keys(docs))) != len(docs) * 3
    ):
        raise ValueError("Window provenance")
    for i, (d, row) in enumerate(zip(docs, ids, strict=True)):
        if (
            d["lang"] != lang.LANGS[i % len(lang.LANGS)]
            or gl.sf.sha(row.numpy().astype("<i8").tobytes()) != d["window"]
        ):
            raise ValueError("Window mismatch")
    return ids, docs, data["pins"]


def teacher(root, ids, coder):
    stride = WIDTH // 256 * 144
    unique, inv = torch.unique(ids, return_inverse=True)
    with (root / "cache/token_embd.weight").open("rb") as f:
        parts = []
        for n in unique:
            f.seek(int(n) * stride)
            parts.append(f.read(stride))
    return gl.norm(coder.read(b"".join(parts), "Q4_K", (len(parts), WIDTH))[inv])


def tensors(index, i, data):
    (lo, hi), names = list(ev.layers(index))[i]
    if len(data) != hi - lo:
        raise ValueError("Layer length")
    for name in names:
        t = index["tensors"][name]
        j = t["offset"] - lo
        yield name, t, memoryview(data)[j : j + t["bytes"]]


def features(x, w, i):
    y = gl.norm(x, w["attn_norm"])
    a = gl.attention(y, w, i % 4 != 3)
    g = F.linear(y, w["attn_gate"]).sigmoid()
    x = x + gl.norm(F.linear(a * g, w["attn_output"]), w["post_attention_norm"], 1.0e-8)
    z = gl.norm(x, w["ffn_norm"])
    gate = F.linear(z, w["ffn_gate"])
    up = F.linear(z, w["ffn_up"])
    activated = F.silu(gate)
    ff = F.linear(activated * up, w["ffn_down"])
    nxt = x + gl.norm(ff, w["post_ffw_norm"], 1.0e-8)
    sig = gate.sigmoid()
    ds = sig * (1 + gate * (1 - sig)) * up
    # Measure the first-order energy for perturbing each of the two projections.
    gain = z.square().mean(-1) / ff.square().mean(-1).clamp_min(1.0e-10)
    return (
        nxt,
        torch.stack([(v.square() * gain.unsqueeze(-1)).mean((0, 1)) for v in (ds, activated)]),
        z.square().mean((0, 1)),
        (activated * up).square().mean((0, 1)),
    )


def ranks(root, i, adaptive=True):
    e = np.load(root / "cal" / f"{i}.npz")["energy"].astype("f8")
    if not adaptive:
        e /= e.mean(1, keepdims=True)
    return e.ravel().argsort(kind="stable").argsort().reshape(e.shape)


def calibrate(root, dest):
    dest.mkdir()
    t = time.monotonic()
    ix = gl.hub.load(gl.KEY)
    ids, docs, pins = windows(root)
    record_development(gl.LEDGER, development=keys(docs[:DEV]), run_id=str(dest))
    gl.write(dest / "dev.json", {"documents": docs[:DEV], "pins": pins, "calibration": CAL})
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        lib = Path(tmp) / "ref.dylib"
        gl.codec.build(lib)
        coder = gl.codec.Codec(lib)
        x = teacher(root, ids[:CAL], coder).to("mps")
        for i in range(52):
            p = root / "cache" / str(i)
            for _ in range(240):
                if p.exists():
                    break
                time.sleep(2)
            data = p.read_bytes()
            w = {
                name.split(".")[2]: gl.tensor(coder, info, buf).to("mps")
                for name, info, buf in tensors(ix, i, data)
            }
            stats = []
            z = []
            h = []
            for chunk in x.split(4):
                out, s, u, v = features(chunk, w, i)
                chunk.copy_(out)
                stats.append(s)
                z.append(u)
                h.append(v)
            dn = w["ffn_down"].square().sum(0)
            ratio = torch.stack([w[name].square().sum(1) for name in ROLES])
            energy = (torch.stack(stats).mean(0) * dn[None] * ratio).cpu().numpy()
            z = torch.stack(z).mean(0).cpu().numpy()
            h = torch.stack(h).mean(0).cpu().numpy()
            if not np.isfinite(energy).all():
                raise ValueError("Nonfinite calibration")
            np.savez(dest / f"{i}.npz", energy=energy, z=z, h=h, sha256=gl.sf.sha(data))
            print(
                i,
                round(time.monotonic() - t, 1),
                "z_top32",
                round(float(np.sort(z)[-32:].sum() / z.sum()), 3),
                "low35%",
                np.round(np.sort(energy)[:, :7000].sum(1) / energy.sum(1), 4),
                np.round(energy.mean(1), 4),
                flush=True,
            )
            del w, data, stats
            torch.mps.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    calibrate(args.root, args.root / "cal")
