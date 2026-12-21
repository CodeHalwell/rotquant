"""Glimmer allocation search using a frozen multilingual development split only."""

import argparse
import json
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts import glimmer_confidence as study
from scripts import glimmer_confirm as cf
from scripts import glimmer_eleven as eleven
from scripts import glimmer_metal_eval as ev
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_mixed as mix
from scripts import glimmer_screen as screen
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl
from scripts import glimmer_wiki as wiki
from scripts.verify_shortlist_experts import require

CAL = 64
ROLES = gs.ROLES
ARMS = ("vocab", "backbone", "old", "swap", "joint", "blocks", "weighted")


def joint_order(cost):
    """Lower convex envelope for each neuron's 0, 1, 2 dropped bits."""
    if cost.ndim != 2 or cost.shape[0] != 3 or not np.isfinite(cost).all() or cost.min() < 0:
        raise ValueError("Invalid costs")
    gate, up, both = cost
    first = np.minimum(np.minimum(gate, up), both * 0.5)
    order = np.arange(gate.size)
    ids = np.where(gate <= up, order, order + len(order))
    items = np.stack([ids, (ids + len(order)) % (len(order) * 2)])
    return items.ravel()[np.stack([first, both - first]).ravel().argsort(kind="stable")]


def choose(order, n):
    mask = np.zeros(order.size, dtype=bool)
    mask[order[:n]] = True
    return mask.reshape(2, -1)


def costs(x, w, low, i):
    # Estimate the actual one- and two-projection SwiGLU errors including cancellation.
    total = []
    moments = []
    for part in x.split(8):
        inp = part.to("mps")
        y = gl.norm(inp, w["attn_norm"])
        a = gl.attention(y, w, i % 4 != 3)
        res = inp + gl.norm(
            F.linear(a * F.linear(y, w["attn_gate"]).sigmoid(), w["attn_output"]),
            w["post_attention_norm"],
            1e-8,
        )
        z = gl.norm(res, w["ffn_norm"])
        g, u = [F.linear(z, w[r]) for r in ROLES]
        p, q = [F.linear(z, low[r]) for r in ROLES]
        g, p = F.silu(g), F.silu(p)
        ref = g * u
        out = F.linear(ref, w["ffn_down"])
        # Ignore repeated BOS. Equalise calibration languages before aggregating.
        gain = out[:, 1:].square().mean(-1, keepdim=True).clamp_min(1e-9).reciprocal()

        def risk(pred, ref=ref, gain=gain):
            return ((pred[:, 1:] - ref[:, 1:]).square() * gain).mean((0, 1))

        total.append(torch.stack([risk(p * u), risk(g * q), risk(p * q)]))
        moments.append(z[:, 1:].square().mean((0, 1)))
        part.copy_((res + gl.norm(out, w["post_ffw_norm"], 1e-8)).cpu())
    dn = (w["ffn_down"] * w["post_ffw_norm"][:, None]).square().sum(0)
    each = torch.stack(total) * dn
    mean = each.mean(0)
    # Reserve extra precision for neurons whose contribution varies across batches.
    guarded = mean * 0.75 + each.amax(dim=0) * 0.25
    energy = torch.stack(moments).mean(0)
    block = []
    for j, r in enumerate(ROLES):
        e = (w[r] - low[r]).square().view(gs.FFN, -1, 256)
        weight = (e * energy.view(1, -1, 256)).sum(2)
        weight = weight / weight.mean(1, keepdim=True).clamp_min(1e-12)
        proxy = torch.maximum(mean[j], guarded[j] * 0.5)
        block.append(weight * proxy[:, None])
    return mean.cpu().numpy(), guarded.cpu().numpy(), torch.stack(block).cpu().numpy()


def mask_rows(old, i):
    return mix.unpack_mask(old["masks"][i]).astype(bool)


def scores(root, states, ids, coder, mask, *, arms=ARMS):
    norm = torch.from_numpy(np.fromfile(root / "cache/output_norm.weight", "<f4"))
    h = {
        key: gl.norm(s[-wiki.DEV :, 31:-1], norm).flatten(0, 1).to("mps")
        for key, s in states.items()
    }
    results = {}
    # Materialise teacher and development logits in bounded document batches.
    raw = np.frombuffer(mix.get(root, "output.weight"), "u1").reshape(202048, -1)

    def tiles(key):
        for row in range(0, len(raw), pack.TILE):
            b = raw[row : row + pack.TILE]
            w = coder.read(b.reshape(-1), "Q4_K", (len(b), gs.WIDTH)).to("mps")
            if key == "backbone":
                trial = w
            else:
                hit = (
                    mask[row : row + len(b)]
                    if key != "old"
                    else np.full(len(b), 73728 <= row < pack.END)
                )
                trial = w
                if hit.any():
                    trial = w.clone()
                    trial.index_copy_(
                        0,
                        torch.from_numpy(np.flatnonzero(hit)).to("mps"),
                        screen.pair(coder, b[hit].reshape(-1), (int(hit.sum()), gs.WIDTH)),
                    )
            for t, s in zip(w.split(2048), trial.split(2048), strict=True):
                yield gl.Glimmer.logits(
                    torch.stack([F.linear(h["teacher"], t), F.linear(h[key], s)])
                ).cpu()

    for key in arms:
        m = ev.score(ids, tiles(key))
        d = {
            "nll": m["nll"].view(2, wiki.DEV, -1).mean(-1).tolist(),
            "kl": m["kl"][1].view(wiki.DEV, -1).mean(-1).tolist(),
            "matches": m["matches"][1].view(wiki.DEV, -1).sum(1).tolist(),
        }
        results[key] = {"documents": d, "summary": cf.group(d)}
        print(key, results[key]["summary"], flush=True)
    return results


def reserve(root, extra=0):
    free = shutil.disk_usage(root).free
    if free < (6 << 30) + extra:
        raise OSError("Below disk reserve")
    return round(free / (1 << 30), 2)


def inputs(prior, results):
    data = json.loads((prior / "wiki.json").read_bytes())
    lock = json.loads((results / "lock.json").read_bytes())
    study.validate(lock)
    blocks = []
    for k, n in (("calibration", CAL), ("selection", wiki.DEV)):
        b = data["blocks"][k]
        require(b["documents"] == lock["blocks"][k]["documents"], "development split")
        for doc, row in zip(b["documents"][:n], b["ids"][:n], strict=True):
            require(gl.sf.sha(np.asarray(row, "<i8").tobytes()) == doc["window"], "changed window")
        blocks.extend(b["ids"][:n])
    packed = (results / "mapping.bin").read_bytes()
    require(
        gl.sf.sha(packed) == json.loads((results / "model.json").read_bytes())["mapping"], "mapping"
    )
    mask = np.unpackbits(np.frombuffer(packed, "u1"), bitorder="little").astype(bool)
    return torch.tensor(blocks), np.r_[~mask, np.zeros(202048 - pack.END, dtype=bool)]


def initial(root, coder, ids, mask):
    raw = np.frombuffer(mix.get(root, "token_embd.weight"), "u1").reshape(202048, -1)
    teacher = gs.teacher(root, ids, coder)
    dev = ids[-wiki.DEV :]
    uniq, inv = torch.unique(dev, return_inverse=True)
    low = gl.norm(
        screen.pair(coder, raw[uniq.numpy()].reshape(-1), (len(uniq), gs.WIDTH)).cpu()[inv]
    )
    base = teacher[-wiki.DEV :]
    swapped = torch.where(torch.from_numpy(mask[dev.numpy()])[..., None], low, base)
    old = torch.where(((dev >= 73728) & (dev < pack.END))[..., None], low, base)
    return {
        "teacher": teacher,
        **{k: (old if k == "old" else base if k == "backbone" else swapped).clone() for k in ARMS},
    }


def layer(root, s, i, old, raw, coder, ix):
    w = {}
    low = {}
    hashes = {}
    for n, info, b in gs.tensors(ix, i, raw):
        r = n.split(".")[2]
        w[r] = gl.tensor(coder, info, b).to("mps")
        if r in ROLES:
            low[r] = screen.pair(coder, b, (gs.FFN, gs.WIDTH))
            reserve(root, len(b))
            with (root / "ff" / f"{i}.{r}").open("xb") as f:
                f.write(b)
            hashes[r] = gl.sf.sha(b)
    mean, guard, block = costs(s["teacher"][:CAL], w, low, i)
    study.forward(s["teacher"][CAL:], w, i)
    study.forward(s["vocab"], w, i)
    high = {r: w[r] for r in ROLES}
    prev = mask_rows(old, i)
    n = int(prev.sum())
    order = joint_order(mean)
    safe = joint_order(guard)
    nblocks = block.shape[-1]
    orderb = block.ravel().argsort(kind="stable")
    masks = {
        "old": prev,
        "backbone": prev,
        "swap": prev,
        "joint": choose(order, n),
        "weighted": choose(safe, n),
        "blocks": choose(orderb, (n + 180) * nblocks).reshape(block.shape),
    }
    for key, mask in masks.items():
        for j, r in enumerate(ROLES):
            flag = torch.from_numpy(mask[j]).to("mps")
            shape = (*flag.shape, -1)
            w[r] = torch.where(flag[..., None], low[r].view(shape), high[r].view(shape)).view_as(
                high[r]
            )
        study.forward(s[key], w, i)
    np.savez(
        root / "plans" / f"{i}.npz",
        joint=order.astype("<u2"),
        weighted=safe.astype("<u2"),
        blocks=orderb.astype("<u4"),
        count=n,
        mean=mean,
    )
    return hashes


@torch.inference_mode()
def run(root, prior, results, baseline):
    torch.set_num_threads(3)
    start = time.monotonic()
    ids, mask = inputs(prior, results)
    old = json.loads((baseline / "masks.json").read_bytes())
    (root / "ff").mkdir()
    (root / "plans").mkdir()
    with ThreadPoolExecutor(2) as pool, tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "ref.dylib"
        gl.codec.build(lib)
        coder = gl.codec.Codec(lib)
        source = eleven.Teacher(root, pool)
        states = initial(root, coder, ids, mask)
        for i in range(52):
            hashes = layer(root, states, i, old, source(root, str(i)), coder, source.index)
            gl.write(root / "ff" / f"{i}.json", hashes)
            torch.mps.empty_cache()
            print(
                i,
                round(time.monotonic() - start, 2),
                reserve(root),
                [
                    round(
                        float(
                            (states[a] - states["teacher"][CAL:]).norm()
                            / states["teacher"][CAL:].norm()
                        ),
                        5,
                    )
                    for a in ARMS
                ],
                flush=True,
            )
        r = scores(root, states, ids[CAL:], coder, mask)
        gl.write(
            root / "development.json",
            {
                "lock": gl.ev.digest(results / "lock.json"),
                "teacher": source.meta["sha256"],
                "baseline": gl.ev.digest(baseline / "masks.json"),
                "calibration": CAL,
                "selection": wiki.DEV,
                "results": r,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "results", "baseline"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.root, a.prior, a.results, a.baseline)
