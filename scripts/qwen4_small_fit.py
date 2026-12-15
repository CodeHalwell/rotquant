"""Fit independent gate/up/down precision candidates using calibration-only activations."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn.functional import silu

from rotquant.moe_fit_cuda import PAYLOAD, fit
from scripts.optimise_qwen4_prefix import Original, Source, advance, protected, sha, write
from scripts.qwen4_layer_pack import SHARED
from scripts.qwen4_small_table import _book

BATCH = 32
ROLES = ("gate", "up", "down")
GROUPS = 512 * 2048 // 128
COST = {b: GROUPS * (payload + 2) for b, payload in PAYLOAD.items()}
FORMAT = "qwen4-split-lloyd-v1"


def books():
    return {1: torch.tensor([-1.0, 0.0, 1.0]), **{b: _book(b).cpu() for b in (2, 3, 4)}}


def calibration_rows(x, ids, scores, count=256, limit=64):
    """Bound padding and renormalise squared router mass after selecting the strongest calls."""
    weights = x.new_zeros(len(x), count).scatter_(1, ids, scores).T
    values, indices = weights.topk(min(limit, len(x)))
    mass = weights.square().sum(-1)
    factor = mass / values.square().sum(-1).clamp_min(1e-24)
    return x[indices], values.square() * factor[:, None], mass


def linear(x, w):
    return torch.bmm(x, w.transpose(1, 2))


def sensitivity(matrices, hidden, role, candidate):
    down = matrices[2]
    x, g, u, z, ref = hidden
    if role == 0:
        pred = linear(silu(linear(x, candidate)) * u, down)
    elif role == 1:
        pred = linear(g * linear(x, candidate), down)
    else:
        pred = linear(z, candidate)
    return (pred - ref).square().sum(-1)


def _batch(matrices, signs, x, weights, codebooks):
    gate, up, down = matrices
    g, u = silu(linear(x, gate)), linear(x, up)
    z = g * u
    ref = linear(z, down)
    hidden = (x, g, u, z, ref)
    for role, w in enumerate(matrices):
        diag = signs[int(role == 2)]
        for bits, book in codebooks.items():
            packed, trial = fit(w, diag, bits, book)
            error = (sensitivity(matrices, hidden, role, trial) * weights).sum(-1)
            yield role, bits, packed, error


def _signs(i):
    rng = torch.Generator().manual_seed(991183 + i)
    return tuple(
        torch.randint(2, (256, width), generator=rng, dtype=torch.int8) * 2 - 1
        for width in (2048, 512)
    )


def _candidates(i, state, trace, codebooks):
    rows, weights, mass = calibration_rows(*trace[:3])
    signs = _signs(i)
    diagonals = [s.cuda() for s in signs]
    gu = state["experts.gate_up_proj"].to("cuda", torch.float32)
    matrices = [t.contiguous() for t in gu.chunk(2, dim=1)]
    del gu
    matrices.append(state["experts.down_proj"].to("cuda", torch.float32))
    values = {b: torch.empty((256, 3, COST[b]), device="cuda", dtype=torch.uint8) for b in COST}
    losses = torch.empty((256, 3, 4), device="cuda")
    for start in range(0, 256, BATCH):
        sl = slice(start, start + BATCH)
        mats, diags = [m[sl] for m in matrices], [d[sl] for d in diagonals]
        for role, b, packed, err in _batch(mats, diags, rows[sl], weights[sl], codebooks):
            values[b][sl, role] = packed
            losses[sl, role, b - 1] = err
    if not losses.isfinite().all():
        raise ValueError("Non-finite calibration errors")
    return {
        **{str(b): v.cpu() for b, v in values.items()},
        **{f"book{b}": book.cpu() for b, book in codebooks.items()},
        "router": state["gate.weight"].clone(),
        "shared": torch.cat([state[k].flatten() for k in SHARED]),
        "signs": signs[0],
        "down_signs": signs[1],
        "losses": losses.cpu(),
        "mass": mass.cpu(),
    }


def _save(target, i, state, source):
    path = target / f"bank{i:02}.safetensors"
    tmp = path.with_suffix(".tmp")
    save_file(state, tmp)
    tmp.rename(path)
    record = {
        "source_sha256": source,
        "layer": i,
        "format": FORMAT,
        "sha256": sha(path),
        "losses": state["losses"].tolist(),
        "mass": state["mass"].tolist(),
    }
    write(target / f"bank{i:02}.json", record)
    print("verified bank", i, flush=True)


def _ready(work, i, digest):
    meta = work / f"bank{i:02}.json"
    if not meta.exists():
        return False
    record = json.loads(meta.read_bytes())
    if (record["format"], record["source_sha256"], record["layer"]) != (FORMAT, digest, i):
        raise ValueError("Source or calibration format changed")
    if record["sha256"] != sha(work / f"bank{i:02}.safetensors"):
        raise ValueError("Interrupted or modified bank")
    return True


@torch.inference_mode()
def run(cache, work, layers=40):
    source = Source(cache)
    if not 0 < layers <= source.layers == 40:
        raise ValueError("Expected 40-layer source")
    work.mkdir(exist_ok=True, parents=True)
    docs, hidden = source.inputs("calibration")
    codebooks = {b: v.cuda() for b, v in books().items()}
    pending = None
    with ThreadPoolExecutor(1) as pool:
        for i in range(layers):
            start = time.monotonic()
            layer, mlp = source.load(i)
            hidden, trace = advance(layer, docs, hidden, *protected(mlp), Original(mlp))
            if not _ready(work, i, source.digest):
                state = _candidates(i, mlp, trace, codebooks)
                if pending:
                    pending.result()
                pending = pool.submit(_save, work, i, state, source.digest)
                del state
            print("layer", i, "seconds", round(time.monotonic() - start, 2), flush=True)
            del layer, mlp, trace
        if pending:
            pending.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=40)
    run(**vars(parser.parse_args()))
