"""Build and replay the three-projection Glimmer format at a measured byte budget."""

import argparse
import shutil
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts import glimmer_eleven as eleven
from scripts import glimmer_metal as gm
from scripts import glimmer_mixed as mix
from scripts import glimmer_study as gl
from scripts import glimmer_trade as trade
from scripts.glimmer_budget import COUNT, LAYERS, PARENT, ROLES, alloc, gs, read
from scripts.verify_shortlist_experts import require

TARGET = 11_000_000_000
META = 32768


def keys(i):
    return [(f"blk.{i}.{role}.weight", 0) for role in ROLES]


def layout(parent):
    intervals = []
    for i in range(LAYERS):
        spans = []
        for k in keys(i):
            ((start, n, _),) = parent.packets[k]
            spans.append((start - 4, start + n))
        spans.sort()
        require(spans[0][1] == spans[1][0] and spans[1][1] == spans[2][0], "discontiguous FFN")
        intervals.append((spans[0][0], spans[2][1] + 4 + parent.receipt["layers"][i]["padding"]))
    return intervals


def encode_layer(pool, encoder, index, i, raw, mask):
    chunks = {}
    for name, info, data in gs.tensors(index, i, raw):
        role = name.split(".")[2]
        if role in ROLES:
            chunks[role] = (data, info["shape"][0])
    require(tuple(chunks) == ("ffn_down", "ffn_gate", "ffn_up"), "unexpected FFN order")

    def pack(role):
        buf, width = chunks[role]
        frame = encoder.encode(buf, width, 19, flags=mask[ROLES.index(role)])[0]
        n, _, bits = gm.inspect_packet(frame, width)
        require(bits == 19 and n == COUNT, "FFN shape")
        return struct.pack("<I", len(frame)) + frame.tobytes()

    return b"".join(pool.map(pack, chunks))


def write_mask(path, mask):
    require(mask.shape == (LAYERS, 3, COUNT) and mask.dtype == bool, "mask dimensions")
    with path.open("xb") as f:
        f.write(np.packbits(mask, bitorder="little").tobytes())
    return gl.ev.digest(path)


def packet_flags(stream, start, count):
    """Read just the precision bit from each 19-bit scale label."""
    stream.seek(start)
    _, blocks, _, bits, _, metadata = struct.unpack("<6I", stream.read(24))
    require((blocks, bits, metadata) == (count, 19, gm.BOOK + 2048), "block metadata")
    stream.seek(start + metadata)
    data = np.frombuffer(stream.read((count * 19 + 7) // 8), dtype="u1")
    offsets = np.arange(count, dtype="u4") * 19 + 18
    return ((data[offsets >> 3] >> (offsets & 7)) & 1).astype(bool)


def check_packets(reader, mask, sizes):
    with reader.path.open("rb") as stream:
        for i, layer in enumerate(mask):
            total = 0
            for key, expected in zip(keys(i), layer, strict=True):
                ((start, size, _),) = reader.packets[key]
                total += 4 + size
                require(
                    np.array_equal(packet_flags(stream, start, len(expected)), expected),
                    "precision bit mismatch",
                )
            require(total == sizes[i], "stored layer size")


def replay_mask(folder):
    meta = read(folder, "model")
    path = folder / "precision.bin"
    require(
        meta["format"] == mix.TRADE_MAGIC[:-1].decode()
        and meta["previous"] == PARENT
        and meta["precision"] == gl.ev.digest(path),
        "wrong replay mask",
    )
    return (
        np.unpackbits(np.fromfile(path, "u1"), bitorder="little")
        .reshape(LAYERS, 3, COUNT)
        .astype(bool)
    )


def plan(root, results):
    screen = read(root, "screen")
    require(
        screen["winner"] == trade.choose(screen["results"])
        and screen["parent"] == PARENT
        and screen["proposals"] == gl.ev.digest(root / "proposals.json")
        and screen["costs"] == gl.ev.digest(root / "risk.json"),
        "selection changed",
    )
    arm = screen["winner"]
    risk, costs = trade.read_costs(root)
    prices = trade.prices(arm, risk, costs)
    proposal = read(root, "proposals")[arm]
    mask = trade.cheapest(prices, int(np.sum(proposal["blocks"])))
    require(
        gl.sf.sha(np.packbits(mask, bitorder="little").tobytes()) == proposal["sha256"]
        and risk["development"] == gl.ev.digest(results / "lock.json"),
        "wrong proposal",
    )
    return arm, prices, mask


def rate_adjust(cost, mask, excess):
    # Most paired groups save just under 32 bytes. Negative excess returns
    # bits to expensive groups. Reprice using actual packet lengths each pass.
    change = round((excess + 500_000) / 31)
    return trade.cheapest(cost, int(mask.sum()) + change)


def stage(root, parent, intervals, *, results, replay):
    if replay is None:
        arm, cost, mask = plan(root, results)
    else:
        arm = read(replay, "model")["policy"]
        mask = replay_mask(replay)
    needed = TARGET - META - (parent.receipt["bytes"] - sum(b - a for a, b in intervals))
    stage_dir = root / "packets"
    stage_dir.mkdir()
    last = None
    passes = []
    sizes = np.zeros(LAYERS, dtype="i8")
    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadPoolExecutor(3) as pool,
        ThreadPoolExecutor(2) as fetch,
    ):
        # Replay needs only one pass and can stream absent layers directly
        # into memory, with the same pinned digests used for confirmation.
        get = eleven.Teacher(root, fetch) if replay is not None else mix.get
        lib = Path(tmp) / "encode.dylib"
        gm.build(lib)
        encoder = gm.Encoder(lib)
        for turn in range(4):
            for i in range(LAYERS):
                if last is not None and np.array_equal(last[i], mask[i]):
                    continue
                alloc.reserve(root, 300 << 20)
                payload = encode_layer(pool, encoder, parent.index, i, get(root, str(i)), mask[i])
                path = stage_dir / str(i)
                if turn:
                    require(
                        not path.is_symlink() and path.stat().st_size == sizes[i], "packet changed"
                    )
                with path.open("wb" if turn else "xb") as f:
                    f.write(payload)
                sizes[i] = len(payload)
                print("layer", turn, i, sizes[i], alloc.reserve(root), flush=True)
            excess = int(sizes.sum()) - needed
            passes.append({"blocks": int(mask.sum()), "excess": excess, "sizes": sizes.tolist()})
            print("pass", turn, passes[-1]["blocks"], excess, flush=True)
            if replay is not None or -2_000_000 <= excess <= 0:
                break
            if turn == 3:
                break
            last, mask = mask, rate_adjust(cost, mask, excess)
    require(excess <= 0, "measured rate exceeds budget")
    if replay is not None:
        require(passes[-1] == read(replay, "rate")["passes"][-1], "changed replay rate")
    gl.write(root / "rate.json", {"passes": passes, "policy": arm, "parent": PARENT})
    return mask, arm


def recycle(root, size):
    # Only our temporary, pinned source shards may be released. The teacher
    # provider re-fetches and rechecks these during confirmation if needed.
    inventory = read(root, "cache")["hashes"]
    cleared = []
    for i in range(LAYERS):
        if shutil.disk_usage(root).free >= size + (8 << 30):
            break
        p = root / "cache" / str(i)
        if not p.exists():
            continue
        require(
            not p.is_symlink()
            and not p.parent.is_symlink()
            and gl.ev.digest(p) == inventory[str(i)],
            "changed temporary shard",
        )
        p.unlink()
        cleared.append(i)
    return cleared


def build(root, base, results, *, replay=None, release=False):
    parent = mix.Reader(base)
    require(
        parent.receipt["sha256"] == PARENT
        and gl.ev.digest(results / "model.json") == gl.ev.digest(base / "model.json"),
        "wrong parent",
    )
    intervals = layout(parent)
    mask, arm = stage(root, parent, intervals, results=results, replay=replay)
    digest = write_mask(root / "precision.bin", mask)
    folder = root / "model"
    folder.mkdir()
    path = folder / "model.rqmx"
    if release:
        # Staged packets are consumed as the model is written. Only the
        # non-FFN tail and a single layer require space in addition to them.
        extra = parent.receipt["bytes"] - sum(b - a for a, b in intervals) + (300 << 20)
        print("recycled", recycle(root, extra), flush=True)
    with parent.path.open("rb") as src, path.open("xb") as dst:
        require(src.read(8) == mix.BLOCK_MAGIC, "parent magic")
        dst.write(mix.TRADE_MAGIC)

        def copy_until(stop):
            require(src.tell() <= stop, "backwards span")
            while src.tell() < stop:
                alloc.reserve(root, 64 << 20)
                chunk = src.read(min(stop - src.tell(), 16 << 20))
                require(len(chunk) > 0 and dst.write(chunk) == len(chunk), "short copy")

        for i, (a, b) in enumerate(intervals):
            copy_until(a)
            piece = root / "packets" / str(i)
            data = piece.read_bytes()
            alloc.reserve(root, len(data))
            require(dst.write(data) == len(data), "short frame")
            dst.flush()
            require(
                not piece.is_symlink()
                and not piece.parent.is_symlink()
                and gl.ev.digest(piece) == gl.sf.sha(data),
                "changed temporary packet",
            )
            piece.unlink()
            src.seek(b)
        copy_until(parent.receipt["bytes"])
    layers = [{"paired_blocks": layer.sum(1).tolist()} for layer in mask]
    model = dict(
        parent.receipt,
        format=mix.TRADE_MAGIC[:-1].decode(),
        layers=layers,
        previous=PARENT,
        policy=arm,
        precision=digest,
        bytes=path.stat().st_size,
        sha256=gl.ev.digest(path),
    )
    del model["block_parent"]
    if replay is not None:
        require(model == read(replay, "model"), "different model after replay")
    gl.write(folder / "model.json", model)
    size = eleven.Policy.check_size(folder)
    reader = mix.Reader(folder)
    check_packets(reader, mask, read(root, "rate")["passes"][-1]["sizes"])
    for key, items in parent.packets.items():
        if key[0].split(".")[-2] not in ROLES:
            require(
                [q[1:] for q in items] == [q[1:] for q in reader.packets[key]],
                "changed protected packet",
            )
    if replay is None:
        gl.write(
            root / "vocab.json",
            {
                "mapping": model["mapping"],
                "trials": [{"cut": model["cutoff"]}],
                "selection": gl.ev.digest(root / "screen.json"),
                "precision": digest,
                "parent": PARENT,
                "rate": gl.ev.digest(root / "rate.json"),
            },
        )
        with (root / "mapping.bin").open("xb") as f:
            f.write((results / "mapping.bin").read_bytes())
    print("verified", size, model["sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "base", "results"):
        p.add_argument(arg, type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--release-staging", action="store_true")
    a = p.parse_args()
    build(a.root, a.base, a.results, replay=a.replay, release=a.release_staging)
