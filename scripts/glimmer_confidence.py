"""Freeze and score disjoint Glimmer Wikipedia panels on the M5 Max."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rotquant.eval.holdouts import claim_holdout, require_reservation
from scripts import glimmer_confirm as cf
from scripts import glimmer_eleven as eleven
from scripts import glimmer_mixed as mix
from scripts import glimmer_study as gl
from scripts import glimmer_vocab as vocab
from scripts import glimmer_wiki as wiki
from scripts.verify_shortlist_experts import require


def validate(split):
    require(split["revision"] == wiki.REV and len(split["pins"]) == 16, "source")
    dev = []
    held = []
    for name, count in (
        ("calibration", wiki.CAL),
        ("selection", wiki.DEV),
        ("A", wiki.PANEL),
        ("B", wiki.PANEL),
    ):
        docs = split["blocks"][name]["documents"]
        require(len(docs) == count, "panel size")
        for i, d in enumerate(docs):
            require(d["lang"] == wiki.lang.LANGS[i % 8] and d["file"] in split["pins"], "language")
            if name in ("A", "B"):
                require(
                    d["file"] == list(wiki.SHARDS)[i % 8] + "-" + str(int(name == "B")) + ".json",
                    "panel source",
                )
        (held if name in ("A", "B") else dev).extend(docs)
    keys = wiki.keys(dev + held)
    require(len(keys) == len(set(keys)) and all(len(k) == 64 for k in keys), "overlap")
    return dev, held


def reserve(root, folder, out, reader):
    split = json.loads((root / "wiki.json").read_bytes())
    dev, held = validate(split)
    ids = []
    for part in ("calibration", "selection", "A", "B"):
        b = split["blocks"][part]
        for doc, row in zip(b["documents"], b["ids"], strict=True):
            arr = np.asarray(row)
            require(
                arr.dtype.kind == "i"
                and arr.shape == (wiki.LENGTH,)
                and arr.min() >= 0
                and arr.max() < 202048
                and gl.sf.sha(arr.astype("<i8").tobytes()) == doc["window"],
                "window",
            )
        if part in ("A", "B"):
            ids += b["ids"]
        del b["ids"]
    for alias, pin in split["pins"].items():
        require(gl.ev.digest(root / "wiki" / alias) == pin["sha256"], "changed wiki")
    size = eleven.Policy.check_size(folder)
    require(reader.receipt["parent"] == vocab.BASE and reader.token_map is not None, "wrong model")
    split.update(
        model=gl.ev.digest(folder / "model.json"),
        sha256=reader.receipt["sha256"],
        source=reader.index["sha256"],
        package=size,
        threshold=2,
        draws=2000,
        seed=17,
        length=wiki.LENGTH,
        code={
            p.name: gl.ev.digest(p)
            for p in [
                Path(__file__),
                Path(cf.__file__),
                Path(mix.__file__),
                Path(gl.__file__),
                Path(cf.ev.__file__),
                Path(vocab.__file__),
                Path(wiki.__file__),
                cf.gm.GPU,
                cf.gm.CPU,
                wiki.lang.TOKEN,
            ]
        },
        allocation=gl.ev.digest(root / "vocab.json"),
    )
    key = gl.write(out / "lock.json", split)
    receipt = claim_holdout(
        gl.LEDGER,
        development=wiki.keys(dev),
        confirmation=wiki.keys(held),
        run_id=str(out) + "/" + key,
        skip_reused=True,
    )
    require(receipt["fresh"], "ledger overlap")
    require_reservation(gl.LEDGER, confirmation=wiki.keys(held), run_id=receipt["run_id"])
    receipt.update(lock_sha256=key, documents=len(held), aliases=receipt["documents"])
    gl.write(out / "reservation.json", receipt)
    return torch.tensor(ids), receipt


def forward(x, w, i):
    # Keep matmuls in FP32, limiting each batch to 1024 independent positions.
    for batch in x.split(16):
        y = gl.layer(batch.to("mps").unsqueeze(0), w, [w["attn_gate"]], i % 4 != 3)
        batch.copy_(y[0].cpu())
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite activations")


def run(root):
    if shutil.disk_usage(root).free < 8 << 30:
        raise OSError("Disk pressure")
    torch.set_num_threads(3)
    with ThreadPoolExecutor(2) as pool:
        cf.evaluate(
            root,
            root / "model",
            root / "held",
            read_layer=eleven.Teacher(root, pool),
            reserve=reserve,
            forward=forward,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
