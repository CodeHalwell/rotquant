"""Swap precision between vocabulary rows while retaining the 11 GB Glimmer backbone."""

import argparse
import json
import shutil
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import glimmer_metal as gm
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_mixed as mix
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl
from scripts import glimmer_wiki as wiki

BASE = "740707f2c33c360c0b5265787dbc03786b72cc12502553eb6eb7056c5bfb46c8"
TARGET = 11_000_000_000
STRIDE = gs.WIDTH // 256 * 144


def allocation(cal, cut):
    # Keep the special/high-ID tail and the lowest numbered common tokens.
    # Use a frequency prior for tokens absent in this small sample.
    freq = np.bincount(np.asarray(cal).reshape(-1), minlength=202048)
    rank = np.arange(pack.END)
    score = (freq[: pack.END] + 1.0) / (1 + rank / 50000)
    score[:49152] = np.inf
    order = np.argsort(-score, kind="stable")
    selected = np.zeros(pack.END, dtype=bool)
    selected[order[:cut]] = True
    return selected


def coverage(mask, ids):
    ids = np.asarray(ids).reshape(-1, 8, 64)
    full = np.concatenate([mask, np.ones(202048 - pack.END, dtype=bool)])
    return dict(zip(wiki.lang.LANGS, full[ids].mean((0, 2)).tolist(), strict=True))


def packets(root, encoder, mask, name):
    raw = mix.get(root, name)
    order = mix.vocab_order(mask)
    rows = np.frombuffer(raw, "u1").reshape(202048, STRIDE)

    def tile(row):
        src = rows[order[row : row + pack.TILE]]
        paired = int(mask.sum()) <= row < pack.END
        frame, _ = encoder.encode(src, gs.WIDTH, 18, pair=paired)
        gm.inspect_packet(frame, gs.WIDTH)
        return struct.pack("<I", len(frame)) + frame.tobytes()

    with ThreadPoolExecutor(5) as pool:
        return b"".join(pool.map(tile, range(0, 202048, pack.TILE)))


def build(root, parent, out, *, replay=None):
    old = mix.Reader(parent)
    if old.receipt["sha256"] != BASE:
        raise ValueError("Unexpected base checkpoint")
    path = out / "model.rqmx"
    if shutil.disk_usage(root).free < (9 << 30):
        raise OSError("Disk pressure")
    out.mkdir()
    if replay is not None:
        reference = json.loads((replay / "model.json").read_bytes())
        packed = (replay / "mapping.bin").read_bytes()
        if len(packed) != pack.END // 8 or gl.sf.sha(packed) != reference["mapping"]:
            raise ValueError("Changed vocabulary mask")
        fixed = np.unpackbits(np.frombuffer(packed, "u1"), bitorder="little").astype(bool)
        if int(fixed.sum()) != reference["cutoff"] or reference["parent"] != BASE:
            raise ValueError("Wrong replay model")
        candidates = (int(fixed.sum()),)
    else:
        data = json.loads((root / "wiki.json").read_bytes())["blocks"]
        cal = data["calibration"]["ids"]
        dev = data["selection"]["ids"]
        candidates = (73728, 65536, 57344)
    start = 40 + len(old.header)
    offset, size, _ = old.packets["token_embd.weight", pack.END][0]
    middle = offset + size
    head = old.packets["output.weight", 0][0][0] - 4
    trials = []
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "vocab.dylib"
        gm.build(lib)
        encoder = gm.Encoder(lib)
        for cut in candidates:
            mask = fixed if replay is not None else allocation(cal, cut)
            mapping = np.packbits(mask, bitorder="little").tobytes()
            emb = packets(root, encoder, mask, "token_embd.weight")
            pad = middle - start - len(mapping) - 8 - len(emb)
            output = packets(root, encoder, mask, "output.weight")
            total = head + len(output)
            trial = {
                "cut": cut,
                "slack": pad,
                "bytes": total,
                "coverage": coverage(mask, dev) if replay is None else None,
            }
            trials.append(trial)
            print(trial, flush=True)
            if 0 <= pad <= 32 << 20 and total <= TARGET - 32768:
                break
        else:
            raise ValueError("No vocabulary layout fits")
    if replay is None:
        with (root / "mapping.bin").open("xb") as f:
            f.write(mapping)
        base_mask = np.arange(pack.END) < 73728
        gl.write(
            root / "vocab.json",
            {
                "trials": trials,
                "prior": coverage(base_mask, dev),
                "swaps": int((mask & ~base_mask).sum()),
                "mapping": gl.sf.sha(mapping),
            },
        )
    if shutil.disk_usage(root).free < (9 << 30):
        raise OSError("Disk pressure")
    # Copy-on-write clone keeps the previous file untouched and shares 52 unchanged layers.
    if sys.platform == "darwin":
        import ctypes
        import os

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(old.path), os.fsencode(path), 0):
            raise OSError(ctypes.get_errno(), "Cannot clone checkpoint")
    else:
        if shutil.disk_usage(root).free < total + (8 << 30):
            raise OSError("Need space for unshared checkpoint")
        with path.open("xb") as target, old.path.open("rb") as source:
            shutil.copyfileobj(source, target)
    with path.open("r+b") as f:
        f.write(mix.VOCAB_MAGIC)
        f.seek(start)
        f.write(mapping)
        f.write(struct.pack("<II", cut, pad))
        f.write(emb)
        f.write(bytes(pad))
        if f.tell() != middle:
            raise ValueError("Backbone offset changed")
        f.seek(head)
        f.write(output)
        f.truncate()
    result = dict(
        old.receipt,
        format=mix.VOCAB_MAGIC[:-1].decode(),
        sha256=gl.ev.digest(path),
        bytes=total,
        cutoff=cut,
        parent=BASE,
        mapping=gl.sf.sha(mapping),
        padding=pad,
    )
    for k in ("seconds", "base_bytes"):
        result.pop(k, None)
    if replay is not None and result != reference:
        raise ValueError("Replay digest or manifest mismatch")
    gl.write(out / "model.json", result)
    new = mix.Reader(out)
    if any(old.packets[k] != new.packets[k] for k in old.packets if k[0] not in pack.VOCAB):
        raise ValueError("Changed backbone")
    size = path.stat().st_size + (out / "model.json").stat().st_size
    if size > TARGET:
        raise ValueError("Over budget")
    print("saved", size, result["sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    build(a.root, a.parent, a.root / "model", replay=a.replay)
