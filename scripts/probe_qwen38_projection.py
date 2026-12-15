"""Fit two real Qwen3.8-27B projections using synthetic inputs on CPU.

Run with python -m scripts.probe_qwen38_projection --cache DIR --fetch --output FILE.
Omit --fetch for an offline replay. No tokenizer or full model is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from rotquant.auto_bank import VariantBank
from rotquant.auto_calibration import _seed

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SHARD = "model-00001-of-00018.safetensors"
WIDTHS = (3, 4, 5, 6)
SHAPE = (1024, 5120)
TENSOR_BYTES = math.prod(SHAPE) * 2
SHA256 = {
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "model.safetensors.index.json": "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df",
    "header.bin": "1580e5166cfc6fe79df47db60e4ed6278d86e76aebc1e3bd389db47719742311",
    "k_proj.bin": "e51b2206a8fbc35c980a3e4d2173c4a0050cd79944593e664a5b24aa21e91101",
    "v_proj.bin": "ed51ec966e2d4deeaabf444d14d121859a58f9713c42ef689d86625f2cfb7ce9",
}


def _read(cache, file, fetch, byte_range=None):
    """Download only missing pinned inputs, with an independent hard byte limit."""
    path = cache / file
    if fetch and not path.exists():
        limit = 2_000_000
        args = []
        if byte_range:
            start, end = byte_range
            limit = end - start
            if limit not in (65_536, TENSOR_BYTES):
                raise ValueError("unexpected byte range")
            args = ["--range", f"{start}-{end - 1}"]
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{SHARD if byte_range else file}"
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / file
            response = subprocess.check_output([
                "curl", "-q", "-LfsS", "--max-time", "40", "--max-filesize", str(limit),
                *args, "--write-out", "%{http_code} %header{content-range}", url,
                "--output", str(staged),
            ], text=True)
            if byte_range and not response.startswith(f"206 bytes {start}-{end - 1}/"):
                raise ValueError(f"unexpected HTTP range for {file}")
            if hashlib.sha256(staged.read_bytes()).hexdigest() != SHA256[file]:
                raise ValueError(f"checksum mismatch for {file}")
            staged.rename(path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[file]:
        raise ValueError(f"checksum mismatch for {file}")
    return data


def _relative_mse(actual, expected):
    return (actual.float().sub(expected).square().sum() / expected.square().sum()).item()


@torch.no_grad()
def _probe(bank, name, data, calibration, held_out, check):
    weights = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(SHAPE)
    source = nn.Linear(SHAPE[1], SHAPE[0], bias=False, device="meta")
    source.weight = nn.Parameter(weights, requires_grad=False)
    seed = _seed(name, 0, 0)
    fitted = bank.fit(name, source.eval(), WIDTHS, seed=seed, group_size=128,
                      activations=calibration, check_budget=check)
    reference = F.linear(held_out, weights.float())
    variants = []
    for entry in fitted:
        check()
        layer = bank.load(entry)
        predicted = layer(held_out)
        recovered = layer.act_rotation.inverse_activation(layer.qweight.dequantize().float())
        error = _relative_mse(predicted, reference)
        if layer._fp_cache is not None or not math.isfinite(error):
            raise RuntimeError("expected a finite packed replay without an FP cache")
        variants.append({
            "bits": entry.bits,
            "tensor_bytes": entry.nbytes,
            "safetensors_file_bytes": (bank.root / entry.key / "variant.safetensors").stat().st_size,
            "bits_per_weight": 8 * entry.nbytes / weights.numel(),
            "compression_ratio": TENSOR_BYTES / entry.nbytes,
            "weight_relative_mse": _relative_mse(recovered, weights.float()),
            "calibration_output_relative_mse": entry.score,
            "held_out_output_relative_mse": error,
            "held_out_output_relative_rmse": math.sqrt(error),
        })
    return {"projection": name, "rotation_seed": seed, "shape": list(SHAPE),
            "source_bf16_bytes": len(data), "variants": variants}


def run(cache, fetch):
    config = json.loads(_read(cache, "config.json", fetch))
    index = json.loads(_read(cache, "model.safetensors.index.json", fetch))
    prefix = _read(cache, "header.bin", fetch, (0, 65_536))
    offset = 8 + int.from_bytes(prefix[:8], "little")
    header = json.loads(prefix[8:offset])
    projections = []
    for role in ("k_proj", "v_proj"):
        name = f"model.language_model.layers.3.self_attn.{role}"
        key = name + ".weight"
        item = header[key]
        if (index["weight_map"][key] != SHARD or item["dtype"] != "BF16"
                or item["shape"] != list(SHAPE)):
            raise ValueError(f"unexpected projection layout for {key}")
        start, end = (offset + position for position in item["data_offsets"])
        data = _read(cache, role + ".bin", fetch, (start, end))
        if len(data) != end - start or len(data) != TENSOR_BYTES:
            raise ValueError(f"truncated projection {key}")
        projections.append((name, data, [start, end - 1]))

    torch.set_num_threads(4)
    calibration = torch.randn(128, SHAPE[1], generator=torch.Generator().manual_seed(0))
    held_out = torch.randn(64, SHAPE[1], generator=torch.Generator().manual_seed(1))
    deadline = time.monotonic() + 45

    def check():
        if time.monotonic() > deadline:
            raise TimeoutError("projection probe exceeded its CPU time budget")

    results = []
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        bank = VariantBank(Path(temp), REVISION)
        for name, data, span in projections:
            result = _probe(bank, name, data, calibration, held_out, check)
            result["shard_byte_range_inclusive"] = span
            results.append(result)
            print(f"Measured {name} at {WIDTHS} bits", flush=True)

    return {
        "model": MODEL, "revision": REVISION, "architecture": config["architectures"][0],
        "shard": SHARD, "source_sha256": SHA256, "weight_bytes_read": 2 * TENSOR_BYTES,
        "scope": "Two complete BF16 projections, synthetic inputs only. No model-level evaluation.",
        "device": "cpu", "torch": torch.__version__, "threads": torch.get_num_threads(),
        "method": "VariantBank RTN, FWHT, Gaussian scalar codes, MSE search, 8-bit scales",
        "group_size": 128, "rotation_block": 128, "base_seed": 0,
        "inputs": "FP32 standard normal, 128 calibration rows seed 0, 64 held-out rows seed 1",
        "measurement": "Packed layers reloaded from disk, FP32 forward against FP32-cast BF16 weights.",
        "relative_mse": "Sum of squared errors divided by sum of squared reference values.",
        "compression_ratio": "BF16 bytes divided by saved tensor bytes including scales and signs.",
        "projections": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output path already exists")
    args.cache.mkdir(parents=True, exist_ok=True)
    report = json.dumps(run(args.cache, args.fetch), indent=2, allow_nan=False)
    with args.output.open("x") as output:
        output.write(report + "\n")


if __name__ == "__main__":
    main()
