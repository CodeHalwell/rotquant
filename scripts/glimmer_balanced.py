"""Freeze a blockwise Glimmer model with a balanced, independently trained vocabulary."""

import argparse
import json
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_allocate as alloc
from scripts import glimmer_blocks as blocks
from scripts import glimmer_confidence as study
from scripts import glimmer_confirm as cf
from scripts import glimmer_eleven as eleven
from scripts import glimmer_frequency as frequency
from scripts import glimmer_metal as gm
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_mixed as mix
from scripts import glimmer_study as gl
from scripts import glimmer_vocab as vocab
from scripts import glimmer_wiki as wiki
from scripts.verify_shortlist_experts import require


def read(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


def validate(root, split, proof):
    train, held = study.validate(split)
    freq = read(root, "frequency")
    require(gl.ev.digest(root / "frequency.npz") == freq["proof"], "changed vocabulary training")
    with np.load(root / "frequency.npz", allow_pickle=False) as f:
        records = f["records"]
        aliases = set(records.ravel().astype(str).tolist())
        require(
            records.shape == (freq["documents"], 4)
            and len(aliases) == 4 * len(records)
            and aliases.isdisjoint(wiki.keys(train + held)),
            "frequency calibration overlaps",
        )
        counts = f["freq"]
        mask = frequency.rank(counts)
        require(counts.sum(1).tolist() == freq["tokens"], "frequency sample")
    packed = np.packbits(mask, bitorder="little").tobytes()
    require(
        gl.sf.sha(packed) == freq["mapping"] == gl.ev.digest(root / "mapping.bin"),
        "recomputed vocabulary",
    )
    require(all(freq["new"][k] >= freq["old"][k] for k in wiki.lang.LANGS), "coverage loss")
    require(
        proof["precision"] == gl.ev.digest(root / "precision.bin")
        and proof["vocabulary_parent"] == blocks.PARENT,
        "precision identity",
    )
    flags = np.fromfile(root / "precision.bin", "u1").reshape(52, 2, -1)
    require(flags.shape == (52, 2, blocks.COUNT // 8), "block count")
    for i, row in enumerate(flags):
        require(
            np.unpackbits(row, axis=1).sum(1).tolist() == proof["layers"][i]["paired_blocks"],
            "block allocation",
        )
    return mask


def build(root, *, replay=None):
    alloc.reserve(root, 2 << 30)
    base = mix.Reader(root / "model")
    recipe = root if replay is None else replay
    packed = (recipe / "mapping.bin").read_bytes()
    if replay is None:
        mask = validate(root, read(root, "wiki"), base.receipt)
    else:
        expected = read(replay, "model")
        require(
            expected["mapping"] == gl.sf.sha(packed)
            and expected["block_parent"] == base.receipt["sha256"],
            "replay parent",
        )
        mask = np.unpackbits(np.frombuffer(packed, "u1"), bitorder="little").astype(bool)
    cut = int(mask.sum())
    require(cut == 65536 and len(mask) == pack.END, "mask size")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "vocab.dylib"
        gm.build(lib)
        enc = gm.Encoder(lib)
        emb = vocab.packets(root, enc, mask, "token_embd.weight")
        out = vocab.packets(root, enc, mask, "output.weight")
    offset, n, _ = base.packets["token_embd.weight", pack.END][0]
    end = offset + n + base.receipt["padding"]
    start = 40 + len(base.header)
    pad = end - start - len(packed) - 8 - len(emb)
    head = base.packets["output.weight", 0][0][0] - 4
    require(
        0 <= pad <= 32 << 20 and head + len(out) <= vocab.TARGET - 32768,
        "new vocabulary exceeds budget",
    )
    folder = root / "balanced"
    folder.mkdir()
    path = folder / "model.rqmx"
    blocks.clone(base.path, path)
    with path.open("r+b") as stream:
        stream.seek(start)
        stream.write(packed)
        stream.write(struct.pack("<II", cut, pad))
        stream.write(emb)
        stream.write(bytes(pad))
        require(stream.tell() == end, "shifted layers")
        stream.seek(head)
        stream.write(out)
        stream.truncate()
    receipt = dict(
        base.receipt,
        block_parent=base.receipt["sha256"],
        mapping=gl.sf.sha(packed),
        sha256=gl.ev.digest(path),
        bytes=path.stat().st_size,
        padding=pad,
    )
    if replay is not None:
        require(receipt == expected, "replay changed")
    gl.write(folder / "model.json", receipt)
    result = mix.Reader(folder)
    for k, v in base.packets.items():
        if k[0] not in pack.VOCAB:
            require(result.packets[k] == v, "changed backbone")
    if replay is None:
        gl.write(
            root / "vocab.json",
            {
                "mapping": receipt["mapping"],
                "trials": [{"cut": cut, "slack": pad, "bytes": receipt["bytes"]}],
                "frequency": gl.ev.digest(root / "frequency.json"),
                "precision": receipt["precision"],
                "development": gl.ev.digest(root / "development.json"),
                "blocks": gl.ev.digest(root / "model/model.json"),
            },
        )
    print("built", eleven.Policy.check_size(folder), receipt["sha256"], flush=True)


def confirm(root):
    folder = root / "balanced"
    validate(root, read(root, "wiki"), read(folder, "model"))
    alloc.reserve(root, 1 << 30)
    torch.set_num_threads(3)
    with ThreadPoolExecutor(2) as pool:
        cf.evaluate(
            root,
            folder,
            root / "held",
            read_layer=eleven.Teacher(root, pool),
            reserve=study.reserve,
            forward=study.forward,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "confirm"))
    p.add_argument("root", type=Path)
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    if a.op == "build":
        build(a.root, replay=a.replay)
    else:
        confirm(a.root)
