"""Fit a standalone 10 GB Qwen4 hybrid by sparsifying the rotated n-gram table.

The binary encoder fits the sign and mean absolute magnitude in the original
rotated space. Retained original codes are copied byte-for-byte. Missing
rows use a per-shard fallback. The mask is in native hash order, so the runtime
never needs a frequency file, dense source table or decompressed replacement.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file

from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_small_table as table
from scripts import qwen4_ten_salience as salience
from scripts.native_hashing import digest as _digest
from scripts.qwen4_hybrid_backbone import _fresh, _valid, retarget

LIMIT = 10_000_000_000
FORMAT = "rotquant-qwen4-ten-v1"
LAYOUT = "rotquant-qwen4-sparse-ple-v1"
LAYOUT_V2 = "rotquant-qwen4-sparse-ple-v2"
SOURCE = "19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb"
STRIDES = {0: 18, **table.ROW_BYTES}
PARTS = table.base.PARTS
ROWS = table.base.ROWS
MASK_BYTES = (ROWS + 63) // 64 * 8
# Per-shard mean, signs, safetensors headers, two manifests and rounding.
RESERVE = 400_000


def _layout(bits, cold_bits=0, amplitude=0.0):
    if type(cold_bits) is not int or cold_bits not in (0, 2):
        raise ValueError("Expected zero or two bits for missing rows")
    if type(amplitude) not in (int, float) or not 0 <= amplitude <= 1:
        raise ValueError("Invalid fallback amplitude")
    if (
        not isinstance(bits, list)
        or len(bits) != PARTS
        or any(type(b) is not int or b not in STRIDES for b in bits)
    ):
        raise ValueError("Expected one sparse precision per shard")
    layout = {"format": LAYOUT, "rows_per_part": ROWS, "width": 128, "bits": bits}
    if amplitude or cold_bits:
        layout.update(format=LAYOUT_V2, cold_bits=cold_bits, amplitude=float(amplitude))
    return layout


def _pack_mask(selected):
    mask = np.zeros((len(selected) + 63) // 64 * 8, np.uint8)
    data = np.packbits(selected, bitorder="little")
    mask[: len(data)] = data
    return mask


def _check_shard(data, kept, bits, cold_bits=0):
    expected = {
        "rows": ((kept, STRIDES[bits]), np.uint8),
        "mask": ((MASK_BYTES,), np.uint8),
        "signs": ((128,), np.int8),
        "fallback": ((128,), np.float32),
    }
    if cold_bits:
        expected["fallback"] = ((4, 128), np.float32)
        expected["cold_codes"] = (((ROWS + 3) // 4,), np.uint8)
    if type(kept) is not int or not 1 <= kept <= ROWS or set(data) != set(expected):
        raise ValueError("Unexpected sparse table tensors")
    for name, (shape, dtype) in expected.items():
        if data[name].shape != shape or data[name].dtype != dtype:
            raise ValueError("Invalid sparse tensor shape or dtype")
    mask = np.unpackbits(data["mask"], bitorder="little")
    if mask[ROWS:].any() or int(mask.sum()) != kept:
        raise ValueError("Invalid sparse mask padding or count")
    if cold_bits:
        codes = ((data["cold_codes"][:, None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3).ravel()
        if codes[ROWS:].any() or np.any(codes[:ROWS] * mask[:ROWS]):
            raise ValueError("Unexpected cold codes on retained rows or padding")
    if not np.isfinite(data["fallback"]).all() or not np.all(np.abs(data["signs"]) == 1):
        raise ValueError("Invalid sparse fallback or rotation")
    scales = data["rows"][:, -2:].copy().view("<u2")
    if np.any(scales >= 0x7C00) or (bits == 0 and np.any(scales == 0)):
        raise ValueError("Invalid row scales")


def _verify_table(folder, pin):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected an ordinary sparse table directory")
    path = folder / hybrid.MANIFEST
    hybrid.serving._file(path)
    raw = path.read_bytes()
    if hybrid._sha(raw) != pin:
        raise ValueError("Wrong sparse table manifest checksum")
    index = json.loads(raw)
    parts = index["parts"]
    config = index["config"]
    layout = config["layout"]
    cold_bits = layout.get("cold_bits", 0)
    if (
        (layout.get("format") == LAYOUT_V2 and type(layout.get("amplitude")) is not float)
        or layout != _layout(layout["bits"], cold_bits, layout.get("amplitude", 0))
        or len(parts) != PARTS
    ):
        raise ValueError("Invalid sparse table geometry")
    for b in set(layout["bits"]) & {2, 3}:
        book = np.asarray(config["centroids"][str(b)], dtype=np.float32)
        if book.shape != (1 << b,) or not np.isfinite(book).all():
            raise ValueError("Invalid codebook")
    expected = {hybrid.MANIFEST}
    total = len(raw)
    for i, (part, b) in enumerate(zip(parts, layout["bits"], strict=True)):
        digest = _valid(part["sha256"])
        name = f"{i:03d}-{digest}.safetensors"
        expected.add(name)
        path = folder / name
        size = hybrid.serving._file(path)
        if part["part"] != i or part["bytes"] != size or _digest(path) != digest:
            raise ValueError(f"Invalid sparse shard {i}")
        _check_shard(load_file(path), part["kept"], b, cold_bits)
        total += size
    hybrid.serving._contents(folder, expected)
    return total, layout["format"]


def _package(body, binding, size):
    return hybrid._encode(
        {
            "format": FORMAT,
            "budget": LIMIT,
            "backbone": {"bytes": hybrid.BACKBONE_BYTES, "sha256": body},
            "table": {"artifact_bytes": size, "manifest_sha256": binding},
        }
    )


def verify(model, raw):
    """Called after the caller has authenticated the top-level manifest."""
    hybrid.serving._contents(model, {hybrid.GGUF, "ngram", hybrid.MANIFEST})
    meta = json.loads(raw)
    binding = _valid(meta["table"]["manifest_sha256"])
    body = _valid(meta["backbone"]["sha256"])
    folder = model / "ngram"
    size, layout = _verify_table(folder, binding)
    if raw != _package(body, binding, size) or size + hybrid.BACKBONE_BYTES + len(raw) > LIMIT:
        raise ValueError("Sparse model size or manifest mismatch")
    hybrid._backbone(model / hybrid.GGUF, body, binding)
    return {
        "RQ4_NGRAM_DIR": str(folder.resolve()),
        "RQ4_NGRAM_SHA256": binding,
        "RQ4_SPARSE_PLE": "2" if layout == LAYOUT_V2 else "1",
    }


def _binary(raw, bits, book):
    # Recover pre-inverse-transform signs in batches. A magnitude is shared
    # by 128 values. Each binary row needs 16 code bytes and a two-byte scale.
    out = np.empty((len(raw), 18), np.uint8)
    for start in range(0, len(raw), 32768):
        sl = slice(start, start + 32768)
        if bits == 1:
            codes, scales = table.trits._decode(torch.from_numpy(raw[sl]))
            y = codes.float().numpy() * scales.float().numpy().reshape(-1, 1)
        else:
            packed = raw[sl, :-2].copy()
            scales = raw[sl, -2:].copy().view("<f2").astype(np.float32)
            if bits == 2:
                codes = ((packed[:, :, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3).reshape(
                    -1, 128
                )
            else:
                codes = (
                    table._unpack_words(torch.from_numpy(packed.view("<i4").reshape(-1)), bits)
                    .reshape(-1, 128)
                    .numpy()
                )
            y = np.asarray(book, np.float32)[codes] * scales
        out[sl, :16] = np.packbits(y >= 0, axis=1, bitorder="little")
        out[sl, 16:] = (
            np.maximum(np.abs(y).mean(axis=1), 2**-24).astype("<f2").view(np.uint8).reshape(-1, 2)
        )
    return out


def _choose(demand, scales, count, power):
    # A smoothed count estimates repeat demand. Norm breaks frequency ties.
    if not 1 <= count <= len(demand):
        raise ValueError("Invalid sparse row quota")
    if count == len(demand):
        return np.ones(len(demand), dtype=bool)
    scores = demand * np.maximum(scales, 1e-8) ** power
    # Deterministic ordering even when many rows share an FP16 magnitude.
    threshold = np.partition(scores, len(scores) - count)[-count]
    selected = scores > threshold
    ties = np.flatnonzero(scores == threshold)
    selected[ties[: count - int(selected.sum())]] = True
    return selected


def _quotas(bits, bigram_share, cold_bits=0):
    if not 0 < bigram_share < 1:
        raise ValueError("Expected a bigram byte fraction between zero and one")
    available = LIMIT - hybrid.BACKBONE_BYTES - PARTS * MASK_BYTES - RESERVE
    if cold_bits:
        # Two bits at each possible address plus three additional F32 centroids.
        available -= PARTS * ((ROWS + 3) // 4 + 3 * 128 * 4)
    plan = []
    for i, b in enumerate(bits):
        f = bigram_share if i < PARTS // 2 else 1 - bigram_share
        count = int(available * f / (PARTS // 2) / STRIDES[b]) // 4 * 4
        if not 1 <= count <= ROWS:
            raise ValueError("Invalid shard capacity")
        plan.append(count)
    return plan


def _write_parts(folder, base, counts, encoding, share, power, fallback, ranking, amplitude):
    src = base / "ngram"
    original = json.loads((src / hybrid.MANIFEST).read_bytes())
    config = original["config"]
    before = config["layout"]["bits"]
    bits = [
        0 if encoding == "binary" or (encoding == "mixed" and i >= PARTS // 2) else b
        for i, b in enumerate(before)
    ]
    cold_bits = 2 if fallback == "projected" else 0
    layout = _layout(bits, cold_bits, amplitude)
    if cold_bits:
        from scripts import qwen4_ten_projection as projection

        metrics = projection.metrics(base / hybrid.GGUF)
    plan = _quotas(bits, share, cold_bits)
    parts = []
    hits = [0, 0]
    for i, (b, kept) in enumerate(zip(bits, plan, strict=True)):
        source = src / f"{i:03d}-{original['parts'][i]['sha256']}.safetensors"
        data = load_file(source)
        rows, signs = data["rows"], data["signs"]
        scales = rows[:, -2:].copy().view("<f2").astype(np.float32).ravel()
        freq = counts[i]
        book = config["centroids"].get(str(before[i]))
        demand = (
            salience.scores(i, rows, signs, before[i], book, freq)
            if ranking == "learned"
            else freq.astype(np.float32) + 0.05
        )
        selected = _choose(demand, scales, kept, power)
        hits[int(i >= PARTS // 2)] += int(freq[selected].sum())
        cold = np.zeros(128, dtype=np.float32)
        if cold_bits:
            codes, cold = projection.encode(
                i, metrics[i // 8], rows, signs, before[i], book, selected
            )
        elif fallback != "zero":
            ix = (
                np.flatnonzero(~selected)[::127]
                if fallback == "weighted"
                else np.arange(0, len(rows), 127)
            )
            if not len(ix):
                raise ValueError("Expected omitted rows for a weighted fallback")
            sample = torch.from_numpy(rows[ix].copy())
            y = table._decode(
                sample, before[i], torch.from_numpy(signs), torch.tensor(book) if book else None
            )
            cold = y.float().mean(0).numpy()
            if fallback == "weighted" and demand[ix].sum() > 0:
                cold = np.average(y.float().numpy(), axis=0, weights=demand[ix])
        packed = rows[selected]
        if b == 0:
            packed = _binary(packed, before[i], book)
        values = {"rows": packed, "signs": signs, "mask": _pack_mask(selected), "fallback": cold}
        if cold_bits:
            values["cold_codes"] = codes
        _check_shard(values, kept, b, cold_bits)
        path = folder / f"{i:03d}.tmp"
        save_file(values, path)
        digest = _digest(path)
        parts.append({"part": i, "kept": kept, "bytes": path.stat().st_size, "sha256": digest})
        path.rename(folder / f"{i:03d}-{digest}.safetensors")
        if (i + 1) % 16 == 0:
            print("packed", i + 1, "of", PARTS, flush=True)
    return parts, {"layout": layout, "centroids": config["centroids"]}, hits


FREQUENCY = "454b86febd2e9e7080d8875341604b1c2eb5c2d534b952559d6caafcf0cbd746"


@torch.inference_mode()
def build(
    source,
    frequency,
    output,
    encoding="original",
    share=0.60,
    power=2.0,
    fallback="zero",
    ranking="frequency",
    amplitude=0.0,
):
    lock = output.with_name(output.name + ".lock.json")
    _fresh(output)
    _fresh(lock)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be separate from the source checkpoint")
    if (
        encoding not in ("original", "binary", "mixed")
        or ranking not in ("frequency", "learned")
        or fallback not in ("zero", "mean", "weighted", "projected")
        or not 0 <= power <= 8
    ):
        raise ValueError("Invalid sparse encoding settings")
    if frequency.stat().st_size != PARTS * ROWS * 4 or _digest(frequency) != FREQUENCY:
        raise ValueError("Expected the verified training-only row counts")
    counts = np.memmap(frequency, mode="r", dtype="<u4", shape=(PARTS, ROWS))
    hybrid.verify(source, SOURCE)
    parent = json.loads((source / hybrid.MANIFEST).read_bytes())
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "model"
        folder = stage / "ngram"
        folder.mkdir(parents=True)
        parts, config, hits = _write_parts(
            folder, source, counts, encoding, share, power, fallback, ranking, amplitude
        )
        config["selection"] = {
            "source_sha256": SOURCE,
            "frequency_sha256": FREQUENCY,
            "encoding": encoding,
            "bigram_byte_fraction": share,
            "norm_power": power,
            "fallback": fallback,
        }
        if amplitude:
            config["selection"]["amplitude"] = amplitude
        if ranking != "frequency":
            config["selection"]["ranking"] = ranking
        manifest = hybrid._encode({"config": config, "parts": parts})
        binding = hybrid._sha(manifest)
        (folder / hybrid.MANIFEST).write_bytes(manifest)
        size = sum(p["bytes"] for p in parts) + len(manifest)
        info = retarget(
            source / hybrid.GGUF, stage / hybrid.GGUF, binding, parent["backbone"]["sha256"]
        )
        raw = _package(info["sha256"], binding, size)
        digest = hybrid._sha(raw)
        (stage / hybrid.MANIFEST).write_bytes(raw)
        hybrid.verify(stage, digest)
        total = hybrid.BACKBONE_BYTES + size + len(raw)
        receipt = {
            "artifact_bytes": total,
            "manifest_sha256": digest,
            "table_bytes": size,
            "kept": sum(p["kept"] for p in parts),
            "training_hits": hits,
            "training_lookups": int(counts.sum()),
            "recipe": config["selection"],
        }
        _fresh(output)
        stage.rename(output)
    with lock.open("xb") as f:
        f.write(hybrid._encode(receipt))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "frequency", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--encoding", choices=("original", "binary", "mixed"), default="original")
    parser.add_argument("--share", type=float, default=0.60)
    parser.add_argument("--power", type=float, default=2.0)
    parser.add_argument(
        "--fallback", choices=("zero", "mean", "weighted", "projected"), default="zero"
    )
    parser.add_argument("--ranking", choices=("frequency", "learned"), default="frequency")
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.0,
        help="Size of the deterministic signed offset for each missing coordinate",
    )
    torch.set_num_threads(3)
    print(json.dumps(build(**vars(parser.parse_args()))))
