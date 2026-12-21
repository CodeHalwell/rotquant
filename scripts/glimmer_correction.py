"""Development-only, layerwise Q4 teacher corrections for Glimmer residual streams."""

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
from scripts import glimmer_metal as gm
from scripts import glimmer_metal_eval as ev
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_mixed as mix
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl
from scripts import glimmer_wiki as wiki
from scripts.verify_shortlist_experts import require

TRAIN = 64
ARMS = ("base", "mean", "affine")


def fit(teacher, student, arm):
    # Estimate on calibration articles only. Treat the repeated BOS separately
    # by excluding it from both fitting and application.
    if arm not in ("mean", "affine") or teacher.shape != student.shape or teacher.shape[0] != TRAIN:
        raise ValueError("Invalid calibration")
    x = student[:, 1:].reshape(-1, student.shape[-1])
    d = teacher[:, 1:].reshape_as(x) - x
    avg = x.mean(0)
    offset = d.mean(0)
    if arm == "affine":
        c = x - avg
        slope = (c * d).mean(0) / c.square().mean(0).clamp_min(1e-6)
        slope = slope.clamp(-0.1, 0.1)
    else:
        slope = torch.zeros_like(avg)
    coeff = torch.stack((slope, offset - avg * slope)).mul_(0.8).half()
    require(bool(torch.isfinite(coeff).all()), "nonfinite fit")
    return coeff


def apply(x, coeff):
    scale, bias = coeff.float()
    x[:, 1:].mul_(scale + 1).add_(bias)


def data(root):
    split = json.loads((root / "wiki.json").read_bytes())
    dev, _ = study.validate(split)
    arms = split["blocks"]
    ids = arms["calibration"]["ids"][:TRAIN] + arms["selection"]["ids"]
    docs = dev[:TRAIN] + dev[wiki.CAL :]
    for d, row in zip(docs, ids, strict=True):
        require(
            gl.sf.sha(np.asarray(row, "<i8").tobytes()) == d["window"], "changed development input"
        )
    pinned = json.loads((root / "held/lock.json").read_bytes())
    for name in ("calibration", "selection"):
        require(pinned["blocks"][name]["documents"] == arms[name]["documents"], "wrong split")
    return torch.tensor(ids), docs


def embed(root, reader, coder, gpu, ids):
    teach = gs.teacher(root, ids, coder)
    physical = reader.token_map[ids]
    trial = torch.empty_like(teach)
    for row in range(0, 202048, pack.TILE):
        sel = (physical >= row) & (physical < row + pack.TILE)
        if sel.any():
            idx = physical[sel] - row
            w = reader.apply(gpu, "token_embd.weight", row)
            trial[sel] = w.index_select(0, idx.to("mps")).cpu()
    student = gl.norm(trial)
    return {
        "teacher": teach,
        "base": student[TRAIN:].clone(),
        "mean": student.clone(),
        "affine": student,
    }


def project(reader, x, i, data, coder, gpu, params):
    w = {
        n.split(".")[2]: gl.tensor(coder, info, raw).to("mps")
        for n, info, raw in gs.tensors(reader.index, i, data)
    }
    study.forward(x["teacher"], w, i)
    del w
    w = {
        n.split(".")[2]: reader.apply(gpu, n)
        if info["type"] == "Q4_K"
        else reader.norms[n].to("mps")
        for n, info, _ in gs.tensors(reader.index, i, data)
    }
    for arm in ARMS:
        study.forward(x[arm], w, i)
        if arm != "base":
            coeff = fit(x["teacher"][:TRAIN], x[arm][:TRAIN], arm)
            apply(x[arm], coeff)
            params[arm].append(coeff)


def score(stage, reader, x, ids, coder, gpu):
    h = {
        name: gl.norm(state[-wiki.DEV :, 31:-1], reader.norms["output_norm.weight"])
        .flatten(0, 1)
        .to("mps")
        for name, state in x.items()
    }
    target = reader.token_map[ids[-wiki.DEV :]]
    raw = mix.get(stage, "output.weight")
    order = reader.token_map.argsort().numpy()
    head = np.frombuffer(raw, "u1").reshape(202048, -1)[order]

    def tiles(arm):
        for row in range(0, len(head), pack.TILE):
            sub = head[row : row + pack.TILE]
            w = coder.read(sub.reshape(-1), "Q4_K", (len(sub), gs.WIDTH)).to("mps")
            q = reader.apply(gpu, "output.weight", row)
            for a, b in zip(w.split(2048), q.split(2048), strict=True):
                yield gl.Glimmer.logits(
                    torch.stack((F.linear(h["teacher"], a), F.linear(h[arm], b)))
                ).cpu()

    scores = {}
    for arm in ARMS:
        stats = ev.score(target, tiles(arm))
        metrics = {
            "nll": stats["nll"].view(2, wiki.DEV, -1).mean(-1).tolist(),
            "matches": stats["matches"][1].view(wiki.DEV, -1).sum(-1).tolist(),
            "kl": stats["kl"][1].view(wiki.DEV, -1).mean(-1).tolist(),
        }
        scores[arm] = {"summary": cf.group(metrics), "documents": metrics}
        print(arm, scores[arm]["summary"], flush=True)
    return scores


@torch.inference_mode()
def recover(root):
    start = time.monotonic()
    torch.set_num_threads(3)
    ids, docs = data(root)
    stage = root / "recover"
    reader = mix.Reader(root / "model")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
        lib = Path(tmp) / "codec.dylib"
        gl.codec.build(lib)
        coder = gl.codec.Codec(lib)
        gpu = gm.Metal()
        provider = eleven.Teacher(stage, pool)
        states = embed(stage, reader, coder, gpu, ids)
        params = {"mean": [], "affine": []}
        for i in range(52):
            project(reader, states, i, provider(stage, str(i)), coder, gpu, params)
            torch.mps.empty_cache()
            print(
                i,
                round(time.monotonic() - start, 1),
                round(shutil.disk_usage(stage).free / (1 << 30), 2),
                flush=True,
            )
        files = {}
        for arm, coeffs in params.items():
            data_bytes = torch.stack(coeffs).numpy().astype("<f2").tobytes()
            path = stage / (arm + ".f16")
            with path.open("xb") as f:
                f.write(data_bytes)
            files[arm] = {"sha256": gl.sf.sha(data_bytes), "bytes": len(data_bytes)}
        scores = score(stage, reader, states, ids, coder, gpu)
        gl.write(
            stage / "recovery.json",
            {
                "split": "development",
                "files": files,
                "train": TRAIN,
                "selection": wiki.DEV,
                "documents": docs,
                "sha256": reader.receipt["sha256"],
                "results": scores,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    recover(p.parse_args().root)
