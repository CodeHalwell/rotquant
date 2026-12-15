"""Package or inspect a Qwen3.5 vision sidecar with python -m scripts.pack_vision_w8."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

from rotquant.vision_packing import pack_vision_w8, unpack_vision_w8
from scripts.native_hashing import digest


def audit_vision_w8(source: Path, packed: Path) -> dict:
    """Measure weight reconstruction after reading the actual on-disk package."""
    with safe_open(packed, framework="pt") as package:
        matrices = set(json.loads(package.metadata()["matrices"]))
    count = 0
    error = energy = absolute = maximum = 0.0
    with tempfile.TemporaryDirectory() as directory:
        decoded = Path(directory) / "auxiliary.safetensors"
        unpack_vision_w8(packed, decoded)
        with safe_open(source, framework="pt") as raw, safe_open(decoded, framework="pt") as out:
            names = raw.keys()
            if set(names) != set(out.keys()) or raw.metadata() != out.metadata():
                raise ValueError("unpacked sidecar names or metadata differ")
            for name in names:
                x, y = raw.get_tensor(name), out.get_tensor(name)
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError(f"unpacked tensor layout changed: {name}")
                if name not in matrices:
                    if not torch.equal(
                        x.flatten().view(torch.uint8), y.flatten().view(torch.uint8)
                    ):
                        raise ValueError(f"unselected tensor changed: {name}")
                    continue
                count += x.numel()
                for a, b in zip(x.split(128), y.split(128), strict=True):
                    delta = a.double() - b.double()
                    error += delta.square().sum().item()
                    energy += a.double().square().sum().item()
                    absolute += delta.abs().sum().item()
                    maximum = max(maximum, delta.abs().max().item())
    if energy == 0 or not math.isfinite(error):
        raise ValueError("undefined normalised vision weight error")
    return {
        "source_bytes": source.stat().st_size,
        "packed_bytes": packed.stat().st_size,
        "source_sha256": digest(source),
        "packed_sha256": digest(packed),
        "matrices": len(matrices),
        "quantized_weights": count,
        "retained_tensors": len(names) - len(matrices),
        "weight_nmse": error / energy,
        "relative_l2": math.sqrt(error / energy),
        "weight_rmse": math.sqrt(error / count),
        "mean_abs_error": absolute / count,
        "max_abs_error": maximum,
        "scope": "Weight errors on reconstructed vision matrices only. No image evaluation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "unpack", "audit"))
    parser.add_argument("original", type=Path, help="FP16 sidecar (output for unpack)")
    parser.add_argument("packed", type=Path, help="W8 sidecar (output for pack)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.operation == "unpack":
        unpack_vision_w8(args.packed, args.original)
        return
    if args.operation == "pack":
        pack_vision_w8(args.original, args.packed)
    print(json.dumps(audit_vision_w8(args.original, args.packed), indent=2))


if __name__ == "__main__":
    main()
