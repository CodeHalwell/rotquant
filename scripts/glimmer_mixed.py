"""Pack and reopen the mixed-row Glimmer stream. Preserve every attention gate."""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_metal as gm
from scripts import glimmer_metal_eval as ev
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_metal_replay as replay
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl

MAGIC = b"RQGLMX2\0"
TARGET = 11_500_000_000
BASE = gl.hub.ROOT / "research/results/glimmer_metal_2026_12_20/scan.json"


def get(root, key):
    data = (root / "cache" / key).read_bytes()
    meta = json.loads((root / "cache.json").read_bytes())
    if meta["sha256"] != gl.hub.load(gl.KEY)["sha256"] or meta["hashes"][key] != gl.sf.sha(data):
        raise ValueError("Corrupt teacher shard")
    return data


def mixed(name):
    return name.split(".")[-2] in gs.ROLES


def split_rows(data, width, mask):
    rows = np.frombuffer(data, "u1").reshape(len(mask), width // 256 * 144)
    return [
        (pair, rows[mask == pair].reshape(-1)) for pair in (False, True) if (mask == pair).any()
    ]


def encode(encoder, name, info, raw, row, mask, cut, refit=None):
    if info["type"] == "F32":
        return [raw]
    width = info["shape"][0]
    if mask is None:
        frames = [(ev.paired(name, row, cut), raw)]
        parts = []
    else:
        if not mixed(name) or len(mask) != info["shape"][1]:
            raise ValueError("Invalid row split")
        frames = split_rows(raw, width, mask)
        parts = [np.packbits(mask, bitorder="little")]
    for pair, buf in frames:
        if pair and mask is not None and refit is not None:
            buf = refit(buf)
        a, _ = encoder.encode(buf, width, pack.metadata(name), pair=pair)
        gm.inspect_packet(a, width)
        parts.extend((struct.pack("<I", len(a)), a))
    return parts


def count_rows(need, left, rate):
    return max(0, min(2 * gs.FFN, round(need / (rate * left))))


def build(root, folder, cut, frozen=None, *, policy=None):
    start = time.monotonic()
    ix = gl.hub.load(gl.KEY)
    scan = json.loads(BASE.read_bytes())
    ev.select(ix, scan)
    sizes = {
        (name, row): b if ev.paired(name, row, cut) else a
        for name, row, a, b in scan["rates"]
        if name
    }
    initial = dict(scan["ladder"])[cut]
    if frozen is not None and (frozen["cutoff"] != cut or len(frozen["masks"]) != 52):
        raise ValueError("Mismatched recipe")
    budget = TARGET if policy is None else policy.budget
    need = initial - budget + 150000
    rate = 803.0 if policy is None else policy.rate
    reclaim = policy.reclaimable(root) if policy else 0
    if shutil.disk_usage(folder.parent).free + reclaim < budget + (6 << 30):
        raise OSError("Insufficient free space")
    folder.mkdir()
    layers = []
    digest = hashlib.sha256()
    target = folder / "model.rqmx"
    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadPoolExecutor(4) as cpu,
        ev.destination(target) as f,
    ):
        path = Path(tmp) / "encoder.dylib"
        gm.build(path)
        encoder = gm.Encoder(path)

        def write(b):
            if shutil.disk_usage(folder).free < len(b) + (6 << 30):
                raise OSError("Below packing reserve")
            gl.glimmer_archive._write(f, b)
            digest.update(b)

        header = get(root, "head")
        gl.validate(header, ix)
        write(MAGIC + bytes.fromhex(ix["sha256"]) + header)

        def vocab(name):
            data = get(root, name)
            stride = gs.WIDTH // 256 * 144
            for row in range(0, 202048, pack.TILE):
                raw = memoryview(data)[row * stride : (row + pack.TILE) * stride]
                payload = encode(encoder, name, ix["tensors"][name], raw, row, None, cut)
                if sum(map(len, payload)) != sizes[name, row]:
                    raise ValueError("Vocabulary rate mismatch")
                for b in payload:
                    write(b)

        vocab("token_embd.weight")
        for i in range(52):
            data = get(root, str(i))
            refit = policy.transform(i) if policy else None
            if frozen is None:
                ranks = gs.ranks(root, i)
                n = count_rows(need, 52 - i, rate)
                if policy is not None:
                    n = policy.allocate(i, n)
            else:
                mask = unpack_mask(frozen["masks"][i])
                n = int(mask.sum())
                ranks = np.where(mask, -1, 2 * gs.FFN)
            entries = list(gs.tensors(ix, i, data))
            base = sum(sizes[name, 0] for name, _, _ in entries if mixed(name))
            plain = {
                name: cpu.submit(encode, encoder, name, info, raw, 0, None, cut)
                for name, info, raw in entries
                if not mixed(name)
            }
            for _attempt in range(4):
                jobs = {
                    name: cpu.submit(
                        encode,
                        encoder,
                        name,
                        info,
                        raw,
                        0,
                        ranks[gs.ROLES.index(name.split(".")[2])] < n,
                        cut,
                        refit,
                    )
                    for name, info, raw in entries
                    if mixed(name)
                }
                low = {name: job.result() for name, job in jobs.items()}
                saved = base - sum(len(b) for parts in low.values() for b in parts)
                if frozen is not None or i != 51 or abs(need - saved) < 110000 or _attempt == 3:
                    break
                n = count_rows(n * rate + need - saved, 1, rate)
            if n:
                rate = 0.6 * rate + 0.4 * saved / n
            need -= saved
            for name, info, _ in entries:
                parts = low[name] if mixed(name) else plain[name].result()
                if (
                    not mixed(name)
                    and info["type"] == "Q4_K"
                    and sum(map(len, parts)) != sizes[name, 0]
                ):
                    raise ValueError("Matrix rate mismatch")
                for b in parts:
                    write(b)
            layers.append({"rows": (ranks < n).sum(1).tolist(), "saved": saved})
            if policy:
                policy.release(root, i, data)
            print(
                i,
                n,
                saved,
                f.tell(),
                round(time.monotonic() - start, 1),
                round(shutil.disk_usage(folder).free / (1 << 30), 2),
                flush=True,
            )
            del entries, data, plain, low, jobs
        write(get(root, "output_norm.weight"))
        vocab("output.weight")
        size = f.tell()
        if size != initial - sum(v["saved"] for v in layers) or size > budget:
            raise ValueError(("Size gate", size))
        if frozen is not None and digest.hexdigest() != frozen["sha256"]:
            raise ValueError("Frozen model mismatch")
        f.flush()
        if gl.ev.digest(Path(f.name)) != digest.hexdigest():
            raise ValueError("Write failure")
    result = {
        "format": MAGIC[:-1].decode(),
        "sha256": digest.hexdigest(),
        "source": ix["sha256"],
        "bytes": size,
        "cutoff": cut,
        "end": pack.END,
        "base_bytes": initial,
        "layers": layers,
        "seconds": time.monotonic() - start,
    }
    gl.write(folder / "model.json", result)
    if policy is not None:
        policy.check_size(folder)
    print("packed", size, result["sha256"])


def unpack_mask(text):
    data = bytes.fromhex(text)
    if len(data) != 2 * gs.FFN // 8:
        raise ValueError("Bad mask length")
    return np.unpackbits(np.frombuffer(data, "u1"), bitorder="little").reshape(2, gs.FFN)


def freeze(root, folder, out):
    receipt = json.loads((folder / "model.json").read_bytes())
    masks = []
    for i, layer in enumerate(receipt["layers"]):
        mask = gs.ranks(root, i) < sum(layer["rows"])
        if mask.sum(1).tolist() != layer["rows"]:
            raise ValueError("Row count mismatch")
        masks.append(np.packbits(mask, bitorder="little").tobytes().hex())
    gl.write(out, {"cutoff": receipt["cutoff"], "sha256": receipt["sha256"], "masks": masks})


VOCAB_MAGIC = b"RQGLMV1\0"
BLOCK_MAGIC = b"RQGLMB1\0"
TRADE_MAGIC = b"RQGLM3D\0"


def vocab_order(mask):
    if mask.shape != (pack.END,) or mask.dtype != bool:
        raise ValueError("Bad vocabulary allocation")
    return np.concatenate(
        [np.flatnonzero(mask), np.flatnonzero(~mask), np.arange(pack.END, 202048)]
    )


class Reader:
    def __init__(self, folder):
        self.index = gl.hub.load(gl.KEY)
        self.receipt = json.loads((folder / "model.json").read_bytes())
        self.path = folder / "model.rqmx"
        self.norms = {}
        self.packets = {}
        self.perm = {}
        with self.path.open("rb") as f:
            sha = hashlib.sha256()

            def take(n):
                b = gl.glimmer_archive.entropy._read(f, n)
                sha.update(b)
                return b

            traded = self.receipt["format"] == TRADE_MAGIC[:-1].decode()
            blocked = traded or self.receipt["format"] == BLOCK_MAGIC[:-1].decode()
            permuted = blocked or self.receipt["format"] == VOCAB_MAGIC[:-1].decode()
            magic = BLOCK_MAGIC if blocked else VOCAB_MAGIC if permuted else MAGIC
            if traded:
                magic = TRADE_MAGIC
            if take(40) != magic + bytes.fromhex(self.index["sha256"]):
                raise ValueError("Wrong model")
            self.header = take(self.index["data_offset"])
            gl.validate(self.header, self.index)
            self.token_map = None
            padding = 0
            if permuted:
                mapping = take(pack.END // 8)
                cutoff, padding = struct.unpack("<II", take(8))
                mask = np.unpackbits(np.frombuffer(mapping, "u1"), bitorder="little").astype(bool)
                if (
                    not cutoff == self.receipt["cutoff"] == int(mask.sum())
                    or cutoff % pack.TILE
                    or cutoff > pack.END
                    or padding > 32 << 20
                    or padding != self.receipt["padding"]
                    or gl.sf.sha(mapping) != self.receipt["mapping"]
                ):
                    raise ValueError("Invalid vocabulary mapping")
                self.token_map = torch.from_numpy(vocab_order(mask).argsort())
            for group in replay.segments(self.index):
                for name, row, _, size in group:
                    info = self.index["tensors"][name]
                    if info["type"] == "F32":
                        self.norms[name] = torch.from_numpy(np.frombuffer(take(size), "<f4").copy())
                        continue
                    width, rows = info["shape"]
                    block_mode = (blocked and mixed(name)) or (
                        traded and name.endswith(".ffn_down.weight")
                    )
                    if block_mode:
                        counts = [(rows, 2)]
                    elif mixed(name):
                        mask = np.unpackbits(
                            np.frombuffer(take(rows // 8), "u1"), bitorder="little"
                        )
                        self.perm[name] = torch.from_numpy(
                            np.argsort(mask, kind="stable").argsort()
                        )
                        counts = [(int((mask == b).sum()), b) for b in (0, 1)]
                    else:
                        counts = [
                            (
                                size // (width // 256 * 144),
                                ev.paired(name, row, self.receipt["cutoff"]),
                            )
                        ]
                    pieces = []
                    for count, flag in counts:
                        if not count:
                            continue
                        n = struct.unpack("<I", take(4))[0]
                        if not 0 < n <= 128 << 20:
                            raise ValueError("Packet size")
                        pos = f.tell()
                        packet = take(n)
                        blocks, _, bits = gm.inspect_packet(packet, width)
                        if (
                            count * width != blocks * 256
                            or bits != (19 if block_mode else pack.metadata(name))
                            or packet[32] != flag
                        ):
                            raise ValueError("Packet mode")
                        pieces.append((pos, n, gl.sf.sha(packet)))
                    self.packets[name, row] = pieces
                    if block_mode and not traded and name.endswith(".ffn_up.weight"):
                        pad = struct.unpack("<I", take(4))[0]
                        if pad > (4 << 20) or any(take(pad)):
                            raise ValueError("Invalid block allocation padding")
                    if (
                        padding
                        and name == "token_embd.weight"
                        and row == pack.END
                        and any(take(padding))
                    ):
                        raise ValueError("Nonzero vocabulary padding")
            if (
                f.tell() != self.receipt["bytes"]
                or f.read(1)
                or sha.hexdigest() != self.receipt["sha256"]
            ):
                raise ValueError("Model digest")

    def read(self, name, row=0):
        with self.path.open("rb") as f:
            for offset, n, digest in self.packets[name, row]:
                f.seek(offset)
                b = f.read(n)
                if gl.sf.sha(b) != digest:
                    raise ValueError("Changed packet")
                yield b

    def apply(self, gpu, name, row=0, x=None):
        width = self.index["tensors"][name]["shape"][0]
        ys = [gpu.run(b, width, x) for b in self.read(name, row)]
        y = ys[0] if len(ys) == 1 else torch.cat(ys)
        return y.index_select(0, self.perm[name].to("mps")) if name in self.perm else y


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--cut", type=int, required=True, choices=range(0, pack.END + 1, pack.TILE))
    p.add_argument("--frozen", type=Path)
    args = p.parse_args()
    build(
        args.root,
        args.folder,
        args.cut,
        json.loads(args.frozen.read_bytes()) if args.frozen else None,
    )
