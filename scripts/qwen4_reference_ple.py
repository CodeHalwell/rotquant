"""Losslessly reframe the direct fine trellis10 table, one shard at a time.

Without --target the exact new safetensors files and manifest are serialized,
hashed and checked in memory. With --target the written bytes are checked too.
The 16-byte trellis paths remain memory mapped. Load expands only the 17th
byte of each row, then gathers rows through the existing reference decoder.
"""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load, load_file, save

from rotquant import entropy, qwen4_ans
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_projection_sparse as sparse
from scripts import qwen4_source_df11 as archive
from scripts import qwen4_source_ple as ple

SOURCE = "c05806235378f63da203883082bd9286a6887ec5bebdfcc8befe9e064669f201"
FORMAT = "qwen4-bf16-ple-magnitude-v1"
MODE = "trellis10"


def _identity():
    return {**ple._identity(MODE), "format": FORMAT, "source_manifest_sha256": SOURCE}


def _parts(root, data, identity):
    parts = data["parts"]
    if (
        root.is_symlink()
        or data != {**identity, "parts": parts}
        or len(parts) != ple.PARTS
        or {p.name for p in root.iterdir()}
        != {"manifest.json", *(f"{i:03}.safetensors" for i in range(ple.PARTS))}
    ):
        raise ValueError("Unexpected PLE inventory, source or layout")
    return parts


class _Rows:
    def __init__(self, paths, magnitudes):
        self.paths = paths
        self.magnitudes = magnitudes

    def __getitem__(self, ids):
        return np.concatenate((self.paths[ids], self.magnitudes[ids, None]), axis=-1)


def _encode(original, lib):
    rows, bias, book = original
    raw = rows[:, 16].tobytes()
    payload = qwen4_ans.encode(raw, 2, lib) or raw
    return save(
        {
            "paths": torch.from_numpy(np.ascontiguousarray(rows[:, :16])),
            "magnitudes": torch.frombuffer(bytearray(payload), dtype=torch.uint8),
            "bias": torch.from_numpy(bias),
            "book": torch.from_numpy(book),
        }
    )


def _decode(data, lib):
    if set(data) != {"paths", "magnitudes", "bias", "book"}:
        raise ValueError("Unexpected magnitude table keys")
    paths, codes, bias, book = (data[k].numpy() for k in ("paths", "magnitudes", "bias", "book"))
    if (
        paths.dtype != np.uint8
        or paths.shape != (ple.ROWS, 16)
        or codes.dtype != np.uint8
        or codes.ndim != 1
        or not 0 < codes.size <= ple.ROWS
        or bias.dtype != np.float32
        or bias.shape != (ple.WIDTH,)
        or not np.isfinite(bias).all()
        or book.dtype != np.float32
        or not np.array_equal(book, ple.tc.codebook(10))
    ):
        raise ValueError("Wrong magnitude table layout")
    # The encoder falls back to literal only when compression cannot save bytes.
    if codes.size < ple.ROWS:
        raw = codes.tobytes()
        if len(raw) <= qwen4_ans._HEADER.size or qwen4_ans._HEADER.unpack_from(raw)[:2] != (
            ple.ROWS,
            2,
        ):
            raise ValueError("Wrong rANS magnitude length")
        codes = np.frombuffer(qwen4_ans.decode(raw, 2, lib), dtype=np.uint8)
    return _Rows(paths, codes), bias, book


def _mapped(path, receipt, lib):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != receipt["bytes"]
        or ple._sha256(path) != receipt["sha256"]
    ):
        raise ValueError("Changed magnitude shard")
    return _decode(load_file(path), lib)


def load_table(root, data):
    """Called by qwen4_source_ple after verifying the enclosing manifest pin."""
    parts = _parts(root, data, _identity())
    with entropy._compiled() as lib:
        mapped = [_mapped(root / f"{i:03}.safetensors", part, lib) for i, part in enumerate(parts)]
    return ple.Table(mapped, MODE)


def _write(path, raw):
    sparse.free_space(path.parent, len(raw) + (1 << 20))
    with path.open("xb") as f:
        if f.write(raw) != len(raw):
            raise OSError("Short PLE write")


def _part(src, part, stage, lib):
    original = ple._mapped(src, part, MODE)
    raw = _encode(original, lib)
    info = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if stage is None:
        rows, bias, book = _decode(load(raw), lib)
    else:
        path = stage / src.name
        _write(path, raw)
        rows, bias, book = _mapped(path, info, lib)
    if (
        not np.array_equal(rows.paths, original[0][:, :16])
        or not np.array_equal(rows.magnitudes, original[0][:, 16])
        or bias.tobytes() != original[1].tobytes()
        or book.tobytes() != original[2].tobytes()
    ):
        raise ValueError(f"PLE round trip changed {src.name}")
    return info


def _process(src, target=None):
    src = Path(src)
    manifest = src / "manifest.json"
    if manifest.is_symlink() or ple._sha256(manifest) != SOURCE:
        raise ValueError("Expected the pinned direct fine PLE")
    originals = _parts(src, json.loads(manifest.read_bytes()), ple._identity(MODE))
    size = manifest.stat().st_size + sum(p["bytes"] for p in originals)
    if target is not None:
        target = Path(target)
        if target.resolve().is_relative_to(src.resolve()):
            raise ValueError("Write outside the original PLE")
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        # The rows are interleaved in the source. No APFS clone credit is possible.
        sparse.free_space(target.parent, size + (2 << 20))
    with archive._stage(target) if target is not None else nullcontext() as stage:
        with entropy._compiled() as lib:
            parts = [
                _part(src / f"{i:03}.safetensors", part, stage, lib)
                for i, part in enumerate(originals)
            ]
        data = {**_identity(), "parts": parts}
        raw = (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()
        pin = hashlib.sha256(raw).hexdigest()
        total = len(raw) + sum(p["bytes"] for p in parts)
        if stage is not None:
            path = stage / "manifest.json"
            _write(path, raw)
            if ple._sha256(path) != pin or sum(f.stat().st_size for f in stage.iterdir()) != total:
                raise ValueError("Changed magnitude manifest or package length")
    receipt = {**_identity(), "manifest_sha256": pin, "artifact_bytes": total}
    return receipt, size


def pack(src, target):
    """Publish a new verified PLE directory and return its component receipt."""
    return _process(src, target)[0]


def measure(src, *, target=None):
    receipt, size = _process(src, target)
    return {
        **receipt,
        "source_bytes": size,
        "saved_bytes": size - receipt["artifact_bytes"],
        "round_trip": True,
        "written": target is not None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--target", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    if any(
        args.output.resolve().is_relative_to(p.resolve()) for p in (args.source, args.target) if p
    ):
        cli.error("Use a receipt path outside the models")
    report = measure(args.source, target=args.target)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    print(trace.write(args.output, report))
