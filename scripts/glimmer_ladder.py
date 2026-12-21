"""Select a Glimmer 11 GB refit and allocation on the 32 development windows only."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_refit as refit
from scripts import glimmer_screen as screen
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl

RECIPE = gl.hub.ROOT / "recipes/glimmer-11gb.json"
SPEC = json.loads(RECIPE.read_text())


def adjustment(arm, i):
    sign = {"paired": 0, "fit": 0, "taper": 1, "reverse": -1}[arm]
    return round(sign * SPEC["slope"] * (2 * i / 51 - 1))


def study(root):
    trials = {k: (SPEC["vocab_cutoff"], n) for k, n in SPEC["trials"].items()}
    with tempfile.TemporaryDirectory() as d:
        refitter = refit.Refit(Path(d))

        def project(i, coder, raw, w, rank, states):
            with np.load(root / "cal" / f"{i}.npz") as f:
                z = f["z"]
            counts = {k: n + adjustment(k, i) for k, (_, n) in trials.items()}
            original = {r: w[r] for r in gs.ROLES}
            limit = max(counts.values())

            def prepare(j, role):
                order = np.argsort(rank[j])
                idx = order[rank[j, order] < limit]
                sub = np.frombuffer(raw[role], "u1").reshape(gs.FFN, -1)[idx].reshape(-1)
                shape = (len(idx), gs.WIDTH)
                fitted = refitter(sub, z)
                return (
                    torch.from_numpy(idx).to("mps"),
                    rank[j, idx],
                    screen.pair(coder, sub, shape),
                    screen.pair(coder, fitted, shape),
                )

            choices = [prepare(j, r) for j, r in enumerate(gs.ROLES)]
            for name, count in counts.items():
                for role, (idx, ranks, plain, fitted) in zip(gs.ROLES, choices, strict=True):
                    n = int(np.searchsorted(ranks, count))
                    w[role] = original[role].index_copy(
                        0, idx[:n], (plain if name == "paired" else fitted)[:n]
                    )
                screen.ev.forward(states[name], w, i)

        screen.screen(root, trials, "screen.json", project=project)


def choose(root):
    receipt = json.loads((root / "screen.json").read_bytes())
    if receipt["trials"] != {k: [SPEC["vocab_cutoff"], n] for k, n in SPEC["trials"].items()}:
        raise ValueError("Wrong screen")
    rows = receipt["results"]
    if set(rows) != set(SPEC["trials"]):
        raise ValueError("Incomplete screen")
    passing = [k for k, v in rows.items() if v["change"] < SPEC["max_ppl_change_percent"]]
    if not passing:
        raise ValueError("No passing development candidate")
    return min(passing, key=lambda k: (rows[k]["kl"], -rows[k]["top1"], rows[k]["change"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    study(root)
    print("selected", choose(root))
