"""Rebuild the neutral 12 GB package on Colab from its pinned release.

Ship just this file and qwen4_cuda_replay.py. Use an ordinary local source
directory and a fresh destination with 12 GB free. No network calls.
"""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path

if __package__:
    from . import qwen4_cuda_replay as replay
else:
    import qwen4_cuda_replay as replay

SOURCE = "3118aaf96126ef05f11529389816c7961ca64ab23d9f2355928d82b0e4871c22"
PROFILE = "router85-neutral-v1"


def _copy_body(source, target, expected):
    # Preserve every original tensor and the embedded table binding up to
    # the final eight rows. Only row 1 (the logit multiplier) is nonzero.
    head = bytearray(8 * 4 * replay.VOCAB)
    head[4 * replay.VOCAB : 8 * replay.VOCAB] = struct.pack("<f", 1.0) * replay.VOCAB
    digest = hashlib.sha256()
    with source.open("rb") as src, target.open("xb") as dst:
        remaining = replay.BACKBONE
        while remaining:
            block = src.read(min(remaining, 8 << 20))
            if not block:
                raise ValueError("Truncated source")
            digest.update(block)
            dst.write(block)
            remaining -= len(block)
        original = digest.copy()
        tail = src.read(len(head) + 1)
        original.update(tail)
        if len(tail) != len(head) or original.hexdigest() != expected:
            raise ValueError("Source changed during export")
        digest.update(head)
        dst.write(head)
    return digest.hexdigest()


def export(model: Path, output: Path):
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(model.resolve()):
        raise ValueError("Expected a fresh directory outside the original")
    meta, _, _ = replay.package(model, SOURCE)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        body = meta["backbone"]
        body["sha256"] = _copy_body(
            model / "backbone.gguf", stage / "backbone.gguf", body["sha256"]
        )
        meta["profile"] = PROFILE
        raw = (json.dumps(meta, sort_keys=True, separators=(",", ":")) + "\n").encode()
        if hashlib.sha256(raw).hexdigest() != replay.NEUTRAL_MANIFEST:
            raise ValueError("Wrong neutral head or metadata")
        (stage / "manifest.json").write_bytes(raw)
        shutil.copytree(model / "ngram", stage / "ngram", symlinks=True)
        _, size, _ = replay.package(stage, replay.NEUTRAL_MANIFEST)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    return {
        "manifest_sha256": replay.NEUTRAL_MANIFEST,
        "parent_manifest_sha256": SOURCE,
        "artifact_bytes": size,
        "backbone_sha256": body["sha256"],
        "profile": PROFILE,
        "fresh_holdout": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(export(**vars(parser.parse_args()))))
