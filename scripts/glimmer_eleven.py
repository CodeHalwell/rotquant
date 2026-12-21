"""Freeze, build, confirm and reproduce the 11 GB Glimmer text checkpoint."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_confirm as cf
from scripts import glimmer_ladder as ladder
from scripts import glimmer_languages as lang
from scripts import glimmer_mixed as mix
from scripts import glimmer_refit as refit
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl
from scripts import glimmer_verify as verify

SPEC = ladder.SPEC
LIMIT = SPEC["target_bytes"]


def split(root, previous):
    # Keep the old development sample fixed across budgets. Discard all old test IDs.
    import shutil

    old = json.loads((previous / "windows.json").read_bytes())
    fresh = lang.windows(root / "raw", (root / "cache/head").read_bytes(), cf.PANEL * 2)
    if old["pins"] != fresh["pins"] or set(gs.keys(old["documents"])).intersection(
        gs.keys(fresh["documents"])
    ):
        raise ValueError("Reused or changed passages")
    for k in ("ids", "documents"):
        fresh[k] = old[k][: gs.DEV] + fresh[k]
    gl.write(root / "windows.json", fresh)
    gs.windows(root)
    shutil.copytree(previous / "cal", root / "cal")


class Policy:
    budget = LIMIT - SPEC["manifest_reserve"]

    def __init__(self, arm, energy, tmp, recycle=False):
        self.recycle = recycle
        self.offsets = [ladder.adjustment(arm, i) for i in range(52)]
        self.rate = 805.0 if arm == "paired" else 799.0
        self.refit = refit.Refit(tmp) if arm != "paired" else None
        self.energy = energy
        if energy.shape != (52, gs.WIDTH) or not np.isfinite(energy).all():
            raise ValueError("Invalid input energy")

    def allocate(self, i, count):
        # The remaining budget already contains the average of future offsets.
        delta = self.offsets[i] - np.mean(self.offsets[i:])
        return min(2 * gs.FFN, max(0, round(count + float(delta))))

    def transform(self, i):
        if self.refit is None:
            return None
        return lambda raw: self.refit(raw, self.energy[i])

    def reclaimable(self, root):
        if not self.recycle:
            return 0
        cache = root / "cache"
        if cache.is_symlink() or any((cache / str(i)).is_symlink() for i in range(52)):
            raise ValueError("Cannot recycle linked cache")
        return sum((cache / str(i)).stat().st_size for i in range(28, 52))

    def release(self, root, i, data):
        if self.recycle and 28 <= i < 52:
            cache = root / "cache"
            path = cache / str(i)
            if cache.is_symlink() or path.is_symlink() or gl.ev.digest(path) != gl.sf.sha(data):
                raise ValueError("Changed staging file")
            path.unlink()

    @staticmethod
    def check_size(folder):
        total = sum((folder / f).stat().st_size for f in ("model.rqmx", "model.json"))
        if total > LIMIT:
            raise ValueError("Package exceeds target")
        return total


def build(root, folder, recipe=None, recycle=False):
    if recipe is None:
        arm = ladder.choose(root)
        energies = []
        checks = json.loads((root / "cache.json").read_bytes())
        for i in range(52):
            with np.load(root / "cal" / f"{i}.npz") as f:
                if str(f["sha256"]) != checks["hashes"][str(i)]:
                    raise ValueError("Wrong teacher calibration")
                energies.append(f["z"])
        with (root / "energy.npy").open("xb") as f:
            np.save(f, np.stack(energies), allow_pickle=False)
        frozen = None
        recipe = root
        gl.write(
            root / "policy.json",
            {
                "arm": arm,
                "recipe": gl.ev.digest(ladder.RECIPE),
                "energy": gl.ev.digest(root / "energy.npy"),
                "screen": gl.ev.digest(root / "screen.json"),
                "source": checks["sha256"],
                "compiler": {
                    p.name: gl.ev.digest(p)
                    for p in [
                        refit.CPP,
                        Path(refit.__file__),
                        Path(mix.__file__),
                        Path(ladder.__file__),
                        Path(__file__),
                    ]
                },
            },
        )
    else:
        frozen = json.loads((recipe / "masks.json").read_bytes())
        arm = ladder.choose(recipe)
    record = check_policy(recipe)
    if record["arm"] != arm:
        raise ValueError("Changed arm")
    energy = np.load(recipe / "energy.npy", allow_pickle=False)
    with tempfile.TemporaryDirectory() as tmp:
        policy = Policy(arm, energy, Path(tmp), recycle)
        mix.build(root, folder, SPEC["vocab_cutoff"], frozen, policy=policy)
    if frozen is None:
        mix.freeze(root, folder, root / "masks.json")
    print("complete bytes", Policy.check_size(folder), flush=True)


def check_policy(folder):
    rec = json.loads((folder / "policy.json").read_bytes())
    if (
        rec["arm"] != ladder.choose(folder)
        or rec["recipe"] != gl.ev.digest(ladder.RECIPE)
        or rec["energy"] != gl.ev.digest(folder / "energy.npy")
        or rec["screen"] != gl.ev.digest(folder / "screen.json")
        or rec["source"] != gl.hub.load(gl.KEY)["sha256"]
    ):
        raise ValueError("Changed plan or source")
    return rec


class Teacher:
    """Prefetch missing shards straight into RAM and check against the original staging pass."""

    def __init__(self, root, pool):
        self.root = root
        self.pool = pool
        self.index = gl.hub.load(gl.KEY)
        self.meta = json.loads((root / "cache.json").read_bytes())
        if self.meta["sha256"] != self.index["sha256"]:
            raise ValueError("Teacher identity")
        self.layers = list(cf.ev.layers(self.index))
        self.missing = [i for i in range(52) if not (root / "cache" / str(i)).is_file()]
        self.queue = {}

    def fetch(self, i):
        (lo, hi), _ = self.layers[i]
        step = 32 << 20
        with ThreadPoolExecutor(5) as pool:
            data = b"".join(
                pool.map(
                    lambda p: gl.hub.read(self.index, p, min(step, hi - p)), range(lo, hi, step)
                )
            )
        if gl.sf.sha(data) != self.meta["hashes"][str(i)]:
            raise ValueError("Refetched layer mismatch")
        return data

    def __call__(self, root, key):
        if root != self.root:
            raise ValueError("Wrong teacher staging root")
        i = int(key)
        while len(self.queue) < 3 and self.missing and self.missing[0] <= i + 4:
            nxt = self.missing.pop(0)
            self.queue[nxt] = self.pool.submit(self.fetch, nxt)
        return self.queue.pop(i).result() if i in self.queue else mix.get(root, key)


def confirm(root, folder, dest):
    check_policy(root)
    Policy.check_size(folder)
    model = json.loads((folder / "model.json").read_bytes())
    verify.check_model(model, json.loads((root / "masks.json").read_bytes()))
    gl.write(
        root / "freeze.json",
        {
            f: gl.ev.digest(root / f)
            for f in ("policy.json", "masks.json", "energy.npy", "screen.json")
        }
        | {"model.json": gl.ev.digest(folder / "model.json")},
    )
    torch.set_num_threads(3)
    with ThreadPoolExecutor(2) as pool:
        cf.evaluate(root, folder, dest, read_layer=Teacher(root, pool))


def report(folder, checkpoint=None, ledger=False):
    rec = check_policy(folder)
    freeze = json.loads((folder / "freeze.json").read_bytes())
    for k in ("policy.json", "masks.json", "energy.npy", "screen.json", "model.json"):
        if freeze[k] != gl.ev.digest(folder / k):
            raise ValueError("Changed frozen input")
    proof = verify.report(folder, ledger, checkpoint)
    proof["package_bytes"] = proof["bytes"] + (folder / "model.json").stat().st_size
    if proof["package_bytes"] > LIMIT:
        raise ValueError("Package size")
    proof["arm"] = rec["arm"]
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("split", "build", "confirm", "verify"))
    p.add_argument("root", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--ledger", action="store_true")
    p.add_argument(
        "--recycle-staging",
        action="store_true",
        help="Release temporary teacher layers 28-51 during packing and refetch in RAM for confirmation",
    )
    a = p.parse_args()
    if a.operation == "split":
        if not a.previous:
            p.error("Specify --previous")
        (a.root / "raw").mkdir(exist_ok=True)
        split(a.root, a.previous)
    elif a.operation == "build":
        build(a.root, a.root / "model", a.replay, a.recycle_staging)
    elif a.operation == "confirm":
        confirm(a.root, a.root / "model", a.root / "held")
    else:
        print(json.dumps(report(a.root, a.checkpoint, a.ledger), indent=2))
