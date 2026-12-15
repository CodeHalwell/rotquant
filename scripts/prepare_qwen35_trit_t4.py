"""Stage the exact frozen seed-0 teacher on Colab's local disk."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

from scripts.native_hashing import digest

HEADER_HASH = "f8bb3cae9d1fdf960790c34c901657a359a1d1e9c2aac6fbf7809cede619f78f"
HEADER_BYTES = 88736
SOURCE_BYTES = 9078619816
SHARDS = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}


def teacher_header(source):
    with source.open("rb") as handle:
        if int.from_bytes(handle.read(8), "little") != HEADER_BYTES:
            raise ValueError("unrecognised FP16 teacher header size")
        header = handle.read(HEADER_BYTES)
    if hashlib.sha256(header).hexdigest() != HEADER_HASH:
        raise ValueError("unrecognised FP16 teacher header")
    return header


def reconstruct(output, header, shards):
    """Write one FP16 slice at a time in the original file's tensor order."""
    import torch
    from safetensors import safe_open

    remaining = json.loads(header)
    del remaining["__metadata__"]
    with output.open("xb") as sink:
        sink.write(len(header).to_bytes(8, "little"))
        sink.write(header)
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as source:
                for key in source.keys():  # noqa: SIM118 - safe_open exposes keys, not iteration
                    if key.startswith("mtp."):
                        continue
                    spec = remaining.pop(key, None)
                    if spec is None:
                        raise ValueError(f"unexpected or duplicate teacher tensor {key}")
                    row = source.get_slice(key)
                    shape = row.get_shape()
                    begin, end = spec["data_offsets"]
                    if (
                        shape != spec["shape"]
                        or spec["dtype"] != "F16"
                        or end - begin != math.prod(shape) * 2
                    ):
                        raise ValueError(f"inconsistent teacher tensor {key}")
                    sink.seek(8 + len(header) + begin)
                    step = max(1, (8 * 2**20) // math.prod(shape[1:]))
                    for start in range(0, shape[0], step):
                        values = row[start : start + step].to(torch.float16).contiguous()
                        sink.write(values.numpy().tobytes())
        if remaining:
            raise ValueError("incomplete frozen teacher tensor coverage")


def public_shards():
    from huggingface_hub import hf_hub_download

    from scripts.qwen35_mixed_budget import REVISION

    for name, checksum in SHARDS.items():
        path = Path(hf_hub_download("unsloth/Qwen3.5-4B", name, revision=REVISION, token=False))
        if digest(path) != checksum:
            raise ValueError(f"public shard hash mismatch for {name}")
        print("Verified", name, flush=True)
        yield path


def prepare(inputs, teacher, destination, mode):
    from scripts.replay_qwen35_fp16 import CASE_HASH, CONFIG_HASH, SOURCE_HASH

    if mode not in ("auto", "drive", "hub"):
        raise ValueError("expected auto, drive or hub")
    config = inputs / "original/config.json"
    diagnostics = inputs / "t4-diagnostics.json"
    header = inputs / "teacher-header.json"
    if (
        digest(config) != CONFIG_HASH
        or digest(diagnostics) != CASE_HASH
        or digest(header) != HEADER_HASH
    ):
        raise ValueError("mismatched replay inputs")
    model_name = "model.safetensors"

    def verify(folder):
        weights = folder / model_name
        if (
            digest(folder / "config.json") != CONFIG_HASH
            or weights.stat().st_size != SOURCE_BYTES
            or digest(weights) != SOURCE_HASH
        ):
            raise ValueError("frozen FP16 teacher hash mismatch")

    if destination.exists():
        verify(destination)
        return "verified-local-copy"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        path = Path(scratch) / "teacher"
        path.mkdir()
        shutil.copyfile(config, path / "config.json")
        if mode == "drive" or (mode == "auto" and teacher.is_file()):
            print("Copying the read-only Drive teacher to local scratch", flush=True)
            shutil.copyfile(teacher, path / model_name)
            origin = "drive"
        else:
            print("Reconstructing from the pinned public BF16 shards", flush=True)
            reconstruct(path / model_name, header.read_bytes(), public_shards())
            origin = "hub"
        verify(path)
        path.rename(destination)
    return origin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--mode", choices=["auto", "drive", "hub"], default="auto")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("use a fresh receipt path")
    origin = prepare(args.inputs, args.teacher, args.destination, args.mode)
    from scripts.replay_qwen35_fp16 import SOURCE_HASH

    record = {"origin": origin, "sha256": SOURCE_HASH, "bytes": SOURCE_BYTES}
    with args.receipt.open("x") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    main()
