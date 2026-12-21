"""One-shot, document-disjoint technical holdouts for frozen shortlist recipes."""

import hashlib
import json
import subprocess
import sysconfig
from pathlib import Path

import numpy as np
import torch

from rotquant.eval.holdouts import claim_holdout
from scripts.shortlist_stream_input import TOK

KEYS = ("lfm", "inkling", "flint", "bolt")
CAL = 8
RECIPES = {"lfm": "tail8", "inkling": "end4", "flint": "rot2"}


def sha(x):
    return hashlib.sha256(x).hexdigest()


def recipe(key, panel):
    if key == "inkling" and panel == 2:
        return "end2"
    if key == "inkling" and panel == 3:
        return "end3"
    return RECIPES[key]


def documents(key, panel=0):
    roots = [
        (Path("/opt/homebrew/share/doc/git-doc"), "*.adoc"),
        (Path(sysconfig.get_path("stdlib")), "*.py"),
    ]
    groups = []
    for root, pat in roots:
        if panel >= 2:
            pat = "*/" + pat
        files = sorted(
            [
                p
                for p in root.glob(pat)
                if p.stat().st_size > 6500 and p.parent.name not in ("site-packages", "encodings")
            ],
            key=lambda p: sha(("rq-fidelity-1/" + p.name).encode()),
        )
        slot = KEYS.index(key) + (panel % 2) * len(KEYS)
        group = files[slot * 16 :][:16]
        if len(group) != 16:
            raise ValueError("Insufficient documents")
        groups.append(group)
    return [p for pair in zip(*groups, strict=True) for p in pair]


def prepare(
    key,
    header,
    index,
    scratch,
    length,
    folder,
    panel=0,
    *,
    mixed=False,
    refine=False,
    recovery=False,
    scale_recovery=False,
    joint_recovery=False,
    protect_experts=False,
    multipass=False,
    teacher_refit=False,
    confirm_refit=None,
    restored=None,
):
    if sha(header) != index["header_sha256"]:
        raise ValueError("header")
    model = scratch / "tokens.gguf"
    with model.open("xb") as f:
        f.write(header)
        f.truncate(index["bytes"])
    inputs = []
    meta = []
    prefix = []
    frozen = None
    if mixed:
        from scripts import shortlist_experts as experts

        if joint_recovery:
            from scripts import shortlist_joint as joint

            minimum = joint.MINIMUM
            if protect_experts:
                from scripts import shortlist_protected

                minimum = shortlist_protected.MINIMUM
            if teacher_refit:
                from scripts import shortlist_teacher

                if restored is not None:
                    from scripts import shortlist_confirm

                    prefix, receipt = restored
                    found = shortlist_confirm.locate(prefix)
                    paths = [found[r["source"]] for r in prefix]
                elif confirm_refit is None:
                    paths = shortlist_teacher.documents(key)
                else:
                    from scripts import shortlist_confirm

                    paths, prefix = shortlist_confirm.paths(key, confirm_refit)
                    frozen = shortlist_confirm.identity(confirm_refit)
            elif multipass:
                from scripts import shortlist_multipass

                paths = shortlist_multipass.documents(key)
            else:
                paths = experts.documents(key, minimum=minimum, total=joint.TOTAL)
        else:
            paths = experts.documents(
                key, minimum=2000 if scale_recovery else 2600 if recovery else 4000
            )
    else:
        paths = documents(key, panel)
    if joint_recovery:
        import sqlite3

        with sqlite3.connect("file:runs/holdouts.sqlite3?mode=ro", uri=True) as db:
            seen = {row[0] for row in db.execute("SELECT digest FROM seen")}
    for path in paths:
        data = path.read_bytes()
        prompt = scratch / "text"
        prompt.write_bytes(shortlist_teacher.render(path, data) if teacher_refit else data)
        ids = json.loads(
            subprocess.check_output(
                [str(TOK), "-m", str(model), "-f", str(prompt), "--no-escape", "--ids"],
                stderr=subprocess.PIPE,
            )
        )
        start = len(ids) // 3
        if len(meta) < len(prefix):
            start = prefix[len(meta)]["start"]
        elif joint_recovery:
            start = joint.fresh_start(ids, length, seen)
        row = ids[start : start + length]
        if len(row) != length:
            raise ValueError("short")
        inputs.append(row)
        meta.append(
            {
                "name": path.name,
                "source": sha(data),
                "window": sha(np.array(row, "<i8").tobytes()),
                "start": start,
            }
        )
    model.unlink()
    if mixed:
        policy = {
            "version": "mixed-experts-1",
            "budgets": experts.schedule(key, refine),
            "refine": refine,
            "cal": experts.CAL,
            "dev": experts.DEV,
            "script": sha(Path(experts.__file__).read_bytes()),
        }
        if recovery:
            if teacher_refit:
                from scripts import shortlist_teacher as rec
            elif multipass:
                from scripts import shortlist_multipass as rec
            elif protect_experts:
                from scripts import shortlist_protected as rec
            elif joint_recovery:
                from scripts import shortlist_joint as rec
            elif scale_recovery:
                from scripts import shortlist_distill as rec
            else:
                from scripts import shortlist_recovery as rec

            policy = rec.policy(key)
        if meta[: len(prefix)] != prefix:
            raise ValueError("Changed calibration or development input")
        if restored is not None:
            return torch.tensor(inputs), receipt
        receipt = reserve(key, folder, meta, policy, split=experts.CAL + experts.DEV, frozen=frozen)
        if teacher_refit:
            receipt["source"] = shortlist_teacher.SOURCE
        elif multipass:
            receipt["source"] = "CPython, CMake and Neovim documentation"
        return torch.tensor(inputs), receipt
    return torch.tensor(inputs), reserve(key, folder, meta, recipe(key, panel))


def reserve(key, folder, meta, policy, *, split=CAL, frozen=None, calibration=CAL):
    if not 0 <= calibration <= split < len(meta):
        raise ValueError("Invalid calibration or development split")
    dev = [x[k] for x in meta[:split] for k in ("source", "window")]
    held = meta[split:]
    plan = {"model": key, "policy": policy, "calibration": calibration, "documents": meta}
    if frozen is not None:
        plan["frozen"] = frozen
    if split != calibration:
        plan["development"] = split - calibration
    payload = json.dumps(plan, sort_keys=True).encode()
    with (folder / "lock.json").open("xb") as f:
        f.write(payload)
    result = claim_holdout(
        "runs/holdouts.sqlite3",
        development=dev,
        confirmation=[r["source"] for r in held],
        windows=[r["window"] for r in held],
        run_id=str(folder) + "/" + sha(payload),
        skip_reused=True,
    )
    if not result["fresh"]:
        raise ValueError("Used holdout")
    return {
        **result,
        "lock_sha256": sha(payload),
        "source": "Git documentation and CPython sources",
    }


def correct(net, flat, route, matrices, modes, frame, name, coder, limit):
    """Shrink a least-squares expert output gain towards identity, folding it into the down scales."""
    take, weights = route
    keep = take < limit
    if keep.sum() < 4:
        return None
    x = flat.index_select(0, take[keep])

    def output(ms):
        if len(ms) == 2:
            gate, up = (x @ matrices[0, ms[0]].T).chunk(2, -1)
        else:
            gate, up = (x @ matrices[i, ms[i]].T for i in range(2))
        return (net.activation(gate, up) @ matrices[len(ms) - 1, ms[-1]].T) * weights[keep]

    y = output(modes)
    target = output([0] * len(modes))
    norm = y.square().sum()
    if norm <= 1e-16:
        return None
    gain = 1 + float(((target - y) * y).sum() / norm) * len(y) / (len(y) + 16)
    raw = frame.copy()
    scales = raw.reshape(-1, 50)[:, :2].view("<f2")
    scales[:] = (scales.astype("f4") * np.clip(gain, 0.9, 1.1)).astype("<f2")
    if np.array_equal(raw, frame) or not np.isfinite(scales).all():
        return None
    pos = len(modes) - 1
    decoded = coder.transcode(raw, 3, name, shape=tuple(matrices[pos, 3].shape))[0]
    original = matrices[pos, 3]
    matrices[pos, 3] = decoded
    if (output(modes) - target).square().sum() < (y - target).square().sum():
        return raw
    matrices[pos, 3] = original
    return None
