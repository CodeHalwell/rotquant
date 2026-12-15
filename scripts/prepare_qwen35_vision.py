"""Rebuild the three seed-zero vision sidecars used by qwen35_hybrid."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

from rotquant.auxiliary import publish_payload
from rotquant.vision_packing import _LINEAR, pack_vision, unpack_vision
from scripts.native_hashing import digest
from scripts.qwen35_mixed_budget import AUX_HASH

# safetensors serialises a hash map in arbitrary order. Preserve the header
# ordering in the archived seed-zero files so their SHA-256s are reproducible.
_METADATA = {
    4: ("source_metadata", "matrices", "format"),
    5: ("matrices", "format", "source_metadata"),
    6: ("format", "matrices", "source_metadata"),
}


def _order_metadata(path: Path, bits: int) -> None:
    """Reorder a freshly staged header without moving the tensor payload."""
    with path.open("r+b") as stream:
        (length,) = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
        fields = header["__metadata__"]
        if set(fields) != set(_METADATA[bits]):
            raise ValueError("unexpected vision metadata")
        header["__metadata__"] = {key: fields[key] for key in _METADATA[bits]}
        data = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
        if len(data) > length:
            raise ValueError("reordered header exceeds original allocation")
        stream.seek(8)
        stream.write(data.ljust(length, b" "))


def _relative_l2(source: Path, restored: Path) -> float:
    """Measure relative L2 over the full sidecar, including retained tensors."""
    error = energy = 0.0
    with safe_open(source, framework="pt") as raw, safe_open(restored, framework="pt") as decoded:
        names = raw.keys()
        if set(names) != set(decoded.keys()) or raw.metadata() != decoded.metadata():
            raise ValueError("restored vision keys or metadata differ")
        for name in names:
            x, y = raw.get_tensor(name), decoded.get_tensor(name)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"restored tensor layout changed: {name}")
            if not _LINEAR.fullmatch(name) and not torch.equal(
                x.flatten().view(torch.uint8), y.flatten().view(torch.uint8)
            ):
                raise ValueError(f"retained tensor changed: {name}")
            # Match the original study's FP32 per-tensor reductions and
            # Python double-precision sums across tensors.
            reference = x.float()
            energy += reference.square().sum().item()
            error += (y.float() - reference).square().sum().item()
    if not math.isfinite(energy) or not math.isfinite(error) or energy <= 0:
        raise ValueError("undefined relative L2 for reconstructed vision weights")
    return (error / energy) ** 0.5


@torch.inference_mode()
def prepare(source: Path, cache: Path) -> dict:
    names = [f"vision-{b}.{ext}" for b in _METADATA for ext in ("safetensors", "json")]
    for name in names:
        if os.path.lexists(cache / name):
            raise FileExistsError(cache / name)
    if digest(source) != AUX_HASH:
        raise ValueError("expected the pinned Qwen3.5-4B FP16 sidecar SHA-256")
    cache.mkdir(parents=True, exist_ok=True)
    reports = {}
    with tempfile.TemporaryDirectory(dir=cache, prefix=".vision-") as directory:
        work = Path(directory)
        for bits in _METADATA:
            packed = work / f"vision-{bits}.safetensors"
            restored = work / "restored.safetensors"
            row = pack_vision(source, packed, bits=bits, seed=0)
            _order_metadata(packed, bits)
            unpack_vision(packed, restored, expected_bits=bits)
            row["relative_l2"] = _relative_l2(source, restored)
            row["sha256"] = digest(packed)
            restored.unlink()
            reports[bits] = row
            (work / f"vision-{bits}.json").write_text(
                json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        for name in names:
            publish_payload(work / name, cache / name)
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    print(json.dumps(prepare(args.source, args.cache), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
