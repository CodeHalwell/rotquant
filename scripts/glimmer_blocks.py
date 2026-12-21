"""Build Glimmer using a separate precision bit per 256-weight feed-forward block."""

import argparse
import ctypes
import json
import os
import shutil
import struct
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import glimmer_allocate as alloc
from scripts import glimmer_eleven as eleven
from scripts import glimmer_metal as gm
from scripts import glimmer_mixed as mix
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl
from scripts.verify_shortlist_experts import require

PARENT = "555749f8a4e7062041906d8da14bfd3ffc2caddbdb5e4d094aeb8b5b179aeabe"
GROUPS = gs.WIDTH // 256
COUNT = gs.FFN * GROUPS
MASK_BYTES = COUNT // 4


def region(reader, i):
    gate, up = [reader.packets[f"blk.{i}.{role}.weight", 0] for role in gs.ROLES]
    start = gate[0][0] - 4 - gs.FFN // 8
    require(gate[-1][0] + gate[-1][1] == up[0][0] - 4 - gs.FFN // 8, "nonadjacent projections")
    return start, up[-1][0] + up[-1][1] - start


def flags_for(plan, count):
    order = plan["blocks"]
    require(order.shape == (2 * COUNT,) and 0 < count < 2 * COUNT, "invalid precision order")
    mask = alloc.choose(order, count)
    require(int(mask.sum()) == count, "duplicate precision decision")
    return mask


def encode_pair(pool, encoder, raw, flags):
    def encode(j):
        packet = encoder.encode(raw[j], gs.WIDTH, 19, flags=flags[j])[0].tobytes()
        gm.inspect_packet(packet, gs.WIDTH)
        return struct.pack("<I", len(packet)) + packet

    return b"".join(pool.map(encode, range(2)))


def pack_layer(pool, encoder, raw, budget, plan=None, flags=None):
    if flags is None:
        count = (int(plan["count"]) + 212) * GROUPS
    for _ in range(5):
        if plan is not None:
            flags = flags_for(plan, count)
        payload = encode_pair(pool, encoder, raw, flags)
        slack = budget - len(payload) - 4
        if 0 <= slack <= 4 << 20:
            return payload + struct.pack("<I", slack) + bytes(slack), flags, slack
        if plan is None or slack > 0:
            break
        count += int((-slack + 12000) / 30)
    raise ValueError("Cannot meet layer budget")


def clone(source, target):
    if sys.platform == "darwin":
        lib = ctypes.CDLL(None, use_errno=True)
        if lib.clonefile(os.fsencode(source), os.fsencode(target), 0):
            raise OSError(ctypes.get_errno(), "APFS clone failed")
    else:
        alloc.reserve(source, source.stat().st_size)
        with target.open("xb") as f, source.open("rb") as g:
            shutil.copyfileobj(g, f)


def staged(root, i, wait):
    hashes = root / "ff" / f"{i}.json"
    cutoff = time.monotonic() + wait
    while not hashes.exists() and time.monotonic() < cutoff:
        time.sleep(2)
    meta = json.loads(hashes.read_bytes())
    paths = [root / "ff" / f"{i}.{r}" for r in gs.ROLES]
    raw = [p.read_bytes() for p in paths]
    for role, p, b in zip(gs.ROLES, paths, raw, strict=True):
        require(
            not p.is_symlink() and len(b) == COUNT * 144 and gl.sf.sha(b) == meta[role],
            "staged tensor changed",
        )
    return paths, raw


def build(root, base, *, replay=None, wait=0, recycle=False):
    alloc.reserve(root, 500 << 20)
    parent = mix.Reader(base)
    require(parent.receipt["sha256"] == PARENT, "wrong vocabulary parent")
    folder = root / "model"
    folder.mkdir()
    target = folder / "model.rqmx"
    if replay is not None:
        prior = json.loads((replay / "block_parent.json").read_bytes())
        packed = (replay / "precision.bin").read_bytes()
        require(
            len(packed) == 52 * MASK_BYTES and gl.sf.sha(packed) == prior["precision"],
            "wrong precision mask",
        )
    layers = []
    masks = []
    clone(parent.path, target)
    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadPoolExecutor(2) as enc,
        ThreadPoolExecutor(2) as fetch,
        target.open("r+b") as f,
    ):
        f.write(mix.BLOCK_MAGIC)
        lib = Path(tmp) / "blocks.dylib"
        gm.build(lib)
        encoder = gm.Encoder(lib)
        if replay is not None:
            provider = eleven.Teacher(root, fetch)
        for i in range(52):
            start, size = region(parent, i)
            alloc.reserve(root, size + 64 * 1024 * 1024)
            if replay is None:
                paths, raw = staged(root, i, wait)
                with np.load(root / "plans" / f"{i}.npz", allow_pickle=False) as source:
                    payload, flags, pad = pack_layer(enc, encoder, raw, size, plan=source)
            else:
                blob = provider(root, str(i))
                tensors = {k.split(".")[2]: b for k, _, b in gs.tensors(parent.index, i, blob)}
                mask = np.frombuffer(packed, "u1", MASK_BYTES, i * MASK_BYTES)
                flags = np.unpackbits(mask, bitorder="little").reshape(2, COUNT).astype(bool)
                payload, flags, pad = pack_layer(
                    enc, encoder, [tensors[r] for r in gs.ROLES], size, flags=flags
                )
            f.seek(start)
            require(len(payload) == size and f.write(payload) == size, "short write")
            masks.append(np.packbits(flags, bitorder="little").tobytes())
            layers.append({"paired_blocks": flags.sum(1).tolist(), "padding": pad})
            if recycle and replay is None:
                f.flush()
                for p, b in zip(paths, raw, strict=True):
                    require(
                        not p.is_symlink()
                        and p.parent == root / "ff"
                        and not p.parent.is_symlink()
                        and gl.ev.digest(p) == gl.sf.sha(b),
                        "staging changed",
                    )
                    p.unlink()
            print(i, layers[-1], alloc.reserve(root), flush=True)
    joined = b"".join(masks)
    with (root / "precision.bin").open("xb") as f:
        f.write(joined)
    result = dict(
        parent.receipt,
        format=mix.BLOCK_MAGIC[:-1].decode(),
        layers=layers,
        precision=gl.sf.sha(joined),
        vocabulary_parent=PARENT,
        sha256=gl.ev.digest(target),
        bytes=target.stat().st_size,
    )
    if replay is not None:
        require(result == prior, "changed replay")
    gl.write(folder / "model.json", result)
    actual = mix.Reader(folder)
    for k, v in parent.packets.items():
        if not mix.mixed(k[0]):
            require(actual.packets[k] == v, "changed protected packet")
    print("verified", eleven.Policy.check_size(folder), result["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--recycle", action="store_true")
    a = p.parse_args()
    build(a.root, a.base, replay=a.replay, wait=a.wait, recycle=a.recycle)
