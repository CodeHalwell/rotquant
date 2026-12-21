"""Search across Glimmer layers and projections. Reads development windows only."""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_budget as budget
from scripts import glimmer_confidence as study
from scripts import glimmer_study as gl
from scripts.glimmer_budget import ARMS, COUNT, LAYERS, PARENT, ROLES, alloc, read
from scripts.verify_shortlist_experts import require

# 19-bit metadata replaces 18-bit on down. Allow for the extra bit per
# block and the coarser context table, then adjust using actual packet sizes.
DOWN_OVERHEAD = 180000


def read_costs(root):
    risk = read(root, "risk")
    require(risk["parent"] == PARENT and risk["roles"] == list(ROLES), "wrong calibration")
    result = np.empty((LAYERS, len(ROLES), COUNT), "f4")
    for i, row in enumerate(risk["layers"]):
        path = root / "cost" / f"{i}.npy"
        require(gl.ev.digest(path) == row["digest"], "changed calibration")
        result[i] = np.load(path, allow_pickle=False)
    require(
        len(risk["layers"]) == LAYERS and np.isfinite(result).all() and result.min() >= 0, "risks"
    )
    return risk, result


def prices(arm, risk, costs):
    """Cost per block in output energy units, with shrinkage toward local budgets."""
    layers = risk["layers"]
    ffn = np.array([v["ffn"] for v in layers])
    res = np.array([v["residual"] for v in layers])
    if arm not in ARMS[1:] or len(layers) != len(costs) or np.any(ffn <= 0) or np.any(res <= 0):
        raise ValueError("Invalid layer costs")
    x = costs.copy()
    if arm == "global":
        x[:, 2] = np.inf
    elif arm == "conservative":
        x[:, 2] *= 2.0
    # Prevent a single quiet layer from absorbing the entire budget.
    # A local marginal cost normalises the scale in the shrinkage term.
    local = np.array(
        [np.partition(layer.ravel(), int(layer.size * 0.4))[int(layer.size * 0.4)] for layer in x]
    )
    local = local.clip(min=1e-20)
    if arm == "balanced":
        scale = np.sqrt(ffn * res)
        blend = 0.4
    else:
        scale = ffn
        blend = 0.7 if arm == "conservative" else 0.35
    factor = local**blend * scale ** (1 - blend)
    x /= factor[:, None, None]
    return x


def cheapest(x, n):
    if not 0 < n < x.size or not np.isfinite(x).sum() >= n or np.isnan(x).any() or x.min() < 0:
        raise ValueError("Invalid allocation")
    flat = x.ravel()
    pivot = np.partition(flat, n - 1)[n - 1]
    out = flat < pivot
    need = n - int(out.sum())
    if need:
        out[np.flatnonzero(flat == pivot)[:need]] = True
    require(int(out.sum()) == n, "allocation count")
    return out.reshape(x.shape)


def old_flags(results):
    old = np.unpackbits(np.fromfile(results / "precision.bin", "u1"), bitorder="little").reshape(
        LAYERS, 2, COUNT
    )
    return np.pad(old.astype(bool), ((0, 0), (0, 1), (0, 0)))


def plan(root, results):
    risk, cost = read_costs(root)
    require(
        risk["development"] == gl.ev.digest(results / "lock.json"), "different development split"
    )
    prev = old_flags(results)
    n = int(prev.sum())
    proposals = {"parent": prev}
    summary = {}
    for arm in ARMS[1:]:
        x = prices(arm, risk, cost)
        proposals[arm] = cheapest(x, n + (0 if arm == "global" else DOWN_OVERHEAD))
        del x
    for arm, mask in proposals.items():
        counts = mask.sum(2)
        summary[arm] = {
            "blocks": counts.tolist(),
            "changed": int((mask != prev).sum()),
            "sha256": gl.sf.sha(np.packbits(mask, bitorder="little").tobytes()),
        }
        print(arm, counts.sum(0), counts.sum(1).min(), counts.sum(1).max(), flush=True)
    gl.write(root / "proposals.json", summary)
    return proposals


def choose(results):
    # Use forward KL as the primary criterion with a paired loss guard.
    # Selection estimates are noisy, so expose every proposal in the report.
    metrics = {k: v["summary"] for k, v in results.items()}
    control = metrics["parent"]["paired"]["change_percent"]
    options = [k for k in ARMS[1:] if metrics[k]["paired"]["change_percent"] <= control + 0.25]
    if not options:
        options = list(ARMS[1:])
    return min(options, key=lambda k: (metrics[k]["kl"], metrics[k]["paired"]["change_percent"], k))


@torch.inference_mode()
def search(root, parent, results):
    torch.set_num_threads(3)
    t = time.monotonic()
    ids, mask = budget.inputs(parent, results)
    proposals = plan(root, results)
    ids = ids[alloc.CAL :]
    index = gl.hub.load(gl.KEY)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ref.dylib"
        gl.codec.build(path)
        coder = gl.codec.Codec(path)
        initial = alloc.initial(root, coder, ids, mask)
        states = {"teacher": initial["teacher"], **{k: initial["swap"].clone() for k in ARMS}}
        del initial
        for i in range(LAYERS):
            w, low = budget.matrices(root, index, coder, i)
            high = {k: w[k] for k in ROLES}
            study.forward(states["teacher"], w, i)
            for arm, flags in proposals.items():
                for role, sel in zip(ROLES, flags[i], strict=True):
                    if not sel.any():
                        w[role] = high[role]
                        continue
                    use = torch.from_numpy(sel).to("mps")[:, None]
                    w[role] = torch.where(
                        use, low[role].view(-1, 256), high[role].view(-1, 256)
                    ).view_as(high[role])
                study.forward(states[arm], w, i)
            del high, low, w
            torch.mps.empty_cache()
            print(i, round(time.monotonic() - t, 2), alloc.reserve(root), flush=True)
        trial = alloc.scores(root, states, ids, coder, mask, arms=ARMS)
    winner = choose(trial)
    gl.write(
        root / "screen.json",
        {
            "parent": PARENT,
            "source": index["sha256"],
            "winner": winner,
            "results": trial,
            "development": gl.ev.digest(results / "lock.json"),
            "proposals": gl.ev.digest(root / "proposals.json"),
            "costs": gl.ev.digest(root / "risk.json"),
        },
    )
    print("selected", winner, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "results"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    search(a.root, a.parent, a.results)
