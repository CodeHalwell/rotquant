"""Fast QAT pair ablation on development text. Uses original block metadata."""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import glimmer_metal_eval as ev
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl

# Development-only approximations. No test metrics are consumed here.
TRIALS = {
    "vocab": (73728, 0),
    "mild": (73728, 12288),
    "strong": (147456, 15104),
    "full_vocab": (196608, 17152),
}


def pair(coder, buf, shape):
    a = np.frombuffer(buf, "u1").reshape(-1, 144).copy()
    a[:, 16:] &= 0xEE
    s = a[:, :2].copy().view("<f2").astype("<f4").ravel() * (a[:, 4] & 63)
    y = coder.read(a.reshape(-1), "Q4_K", shape).to("mps")
    y.view(-1, 256).add_(torch.from_numpy(s).to("mps")[:, None], alpha=0.5).mul_(0.98)
    return y


def screen(root, trials, filename, *, project=None):
    t = time.monotonic()
    ids = gs.windows(root)[0][gs.CAL : gs.DEV]
    ix = gl.hub.load(gl.KEY)
    width = gs.WIDTH
    stride = width // 256 * 144
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        path = Path(tmp) / "ref.dylib"
        gl.codec.build(path)
        coder = gl.codec.Codec(path)
        wt = gs.teacher(root, ids, coder)
        uniq, inv = torch.unique(ids, return_inverse=True)
        with (root / "cache/token_embd.weight").open("rb") as f:
            lines = []
            for n in uniq:
                f.seek(int(n) * stride)
                lines.append(f.read(stride))
        low = gl.norm(pair(coder, b"".join(lines), (len(uniq), width)).cpu()[inv])
        states = {"input": wt}
        for k, (cut, _) in trials.items():
            states[k] = torch.where(((ids >= cut) & (ids < 196608))[..., None], low, wt)
        del wt, low

        def run(i, data):
            raw = {}
            w = {}
            for name, info, buf in gs.tensors(ix, i, data):
                role = name.split(".")[2]
                w[role] = gl.tensor(coder, info, buf).to("mps")
                raw[role] = buf
            ev.forward(states["input"], w, i)
            rank = gs.ranks(root, i)
            if project is not None:
                project(i, coder, raw, w, rank, states)
                return
            for key, (_, count) in sorted(trials.items(), key=lambda it: it[1][1]):
                for j, role in enumerate(gs.ROLES):
                    if count:
                        idx = np.nonzero(rank[j] < count)[0]
                        if len(idx):
                            sub = (
                                np.frombuffer(raw[role], "u1").reshape(gs.FFN, -1)[idx].reshape(-1)
                            )
                            w[role].index_copy_(
                                0,
                                torch.from_numpy(idx).to("mps"),
                                pair(coder, sub, (len(idx), width)),
                            )
                ev.forward(states[key], w, i)

        for i in range(52):
            for _ in range(240):
                if (root / "cal" / f"{i}.npz").exists() and (root / "cache" / str(i)).exists():
                    break
                time.sleep(2)
            run(i, (root / "cache" / str(i)).read_bytes())
            torch.mps.empty_cache()
            print(
                i,
                round(time.monotonic() - t, 1),
                [
                    round(float((s - states["input"]).norm() / states["input"].norm()), 5)
                    for s in states.values()
                ],
                flush=True,
            )
        for _ in range(240):
            if (root / "cache/output_norm.weight").exists():
                break
            time.sleep(2)
        scale = torch.from_numpy(np.fromfile(root / "cache/output_norm.weight", "<f4"))
        hs = {
            k: gl.norm(s[:, gs.lang.LENGTH // 2 - 1 : -1], scale).flatten(0, 1).to("mps")
            for k, s in states.items()
        }
        # Evaluate the same full vocabulary on short dev batches only.
        results = {}
        for k, (cut, _) in trials.items():

            def tiles(cut=cut, k=k):
                with (root / "cache/output.weight").open("rb") as f:
                    for row in range(0, 202048, 4096):
                        raw = f.read(stride * 4096)
                        shape = (len(raw) // stride, width)
                        w = coder.read(raw, "Q4_K", shape).to("mps")
                        v = pair(coder, raw, shape) if cut <= row < 196608 else w
                        yield gl.Glimmer.logits(
                            torch.stack([F.linear(hs["input"], w), F.linear(hs[k], v)])
                        ).cpu()

            stat = ev.score(ids, tiles())
            losses = stat["nll"].view(2, len(ids), -1).mean(-1)
            r = {
                "change": 100 * torch.expm1(losses[1].mean() - losses[0].mean()).item(),
                "top1": stat["matches"][1].double().mean().item(),
                "kl": stat["kl"][1].mean().item(),
                "ppl": losses.mean(1).exp().tolist(),
            }
            print(k, r, flush=True)
            results[k] = r
        gl.write(
            root / filename, {"trials": trials, "results": results, "seconds": time.monotonic() - t}
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    screen(p.parse_args().root, TRIALS, "screen.json")
