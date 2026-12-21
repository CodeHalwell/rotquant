"""Diagnostic confidence-v1 ablations of the sealed 12 GB Qwen4 release.

Run on APFS with python -m scripts.qwen4_head_ablation --model PATH --output RUN.
Each read-only GGUF uses the original verified n-gram table and matching runtime
bindings in its verified.json. No new package is registered or served.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path

import numpy as np

from scripts import qwen4_confidence as confidence
from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_hybrid_backbone as bb
from scripts import qwen4_trellis_recover as rec
from scripts.qwen4_chat import RELEASES

PIN = RELEASES["12gb"].manifest
SHAPE = (confidence.WIDTH, rec.VOCAB)
OFFSET = hybrid.BACKBONE_BYTES
VARIANTS = ("neutral", "scale", "features")


def variant(original, arm):
    """Keep row 1 alone, its complement, or neither. Row 1 multiplies logits."""
    if arm not in VARIANTS or original.shape != SHAPE or original.dtype != np.dtype("<f4"):
        raise ValueError("Expected a confidence-v1 head and a named diagnostic")
    if not np.isfinite(original).all():
        raise ValueError("Nonfinite source coefficient")
    head = original.copy() if arm == "features" else np.zeros_like(original)
    head[1] = original[1] if arm == "scale" else 1.0
    if head[:, rec.FIRST_SPECIAL :].tobytes() != original[:, rec.FIRST_SPECIAL :].tobytes():
        raise ValueError("Protected vocabulary would change")
    return head


def _source_head(path, env):
    reader = bb._reader(path)
    t = reader.tensors[-1]
    if (
        reader.fields["rotquant.qwen4.output"].contents() != "confidence-v1"
        or reader.fields[bb.PIN].contents() != env["RQ4_NGRAM_SHA256"]
        or t.name != "output.bias"
        or t.tensor_type.name != "F32"
        or tuple(t.shape) != SHAPE[::-1]
        or t.data_offset != OFFSET
        or t.n_bytes != 4 * rec.VOCAB * confidence.WIDTH
        or path.stat().st_size != OFFSET + t.n_bytes
        or any(int(x.data_offset) + int(x.n_bytes) > OFFSET for x in reader.tensors[:-1])
    ):
        raise ValueError("Unexpected confidence head or table binding")
    return t.data.copy()


def _separate(src, before, clone):
    if (
        not stat.S_ISREG(clone.st_mode)
        or clone.st_dev != before.st_dev
        or clone.st_ino == before.st_ino
        or clone.st_nlink != 1
        or clone.st_size != before.st_size
    ):
        raise ValueError("Expected a separate same-volume copy")
    after = src.lstat()
    # A read can advance the access time. Only compare identity and mutation fields.
    fields = ("st_dev", "st_ino", "st_size", "st_nlink", "st_ctime_ns", "st_mtime_ns")
    if any(getattr(after, k) != getattr(before, k) for k in fields):
        raise ValueError("The release changed during export")


def _export(src, before, digest, env, old, arm, output):
    folder = output / f"{arm}-head"
    bb._fresh(folder)
    raw = variant(old, arm).tobytes()
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "arm"
        stage.mkdir(mode=0o700)
        path = stage / hybrid.GGUF
        if not bb._clone(src, path):
            raise OSError("Requires APFS clonefile on the source volume")
        _separate(src, before, path.lstat())
        with os.fdopen(os.open(path, os.O_RDWR | os.O_NOFOLLOW), "r+b") as stream:
            _separate(src, before, os.fstat(stream.fileno()))
            stream.seek(OFFSET)
            if stream.read(len(raw) + 1) != old.tobytes():
                raise ValueError("Source tail mismatch")
            stream.seek(OFFSET)
            if stream.write(raw) != len(raw):
                raise OSError("Incomplete head write")
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), 0o400)
            # Hash the prefix only once for each pair of actual and reversed hashes.
            prefix = hashlib.sha256()
            for block in bb._blocks(stream, 0, OFFSET):
                prefix.update(block)
            if stream.read(len(raw) + 1) != raw:
                raise ValueError("Head readback failed")
            _separate(src, before, os.fstat(stream.fileno()))
        restored = prefix.copy()
        restored.update(old.tobytes())
        if restored.hexdigest() != digest:
            raise ValueError("Non-head bytes differ from the release")
        actual = prefix.copy()
        actual.update(raw)
        info = {
            "diagnostic_only": True,
            "arm": arm,
            "source_manifest_sha256": PIN,
            "source": str(src),
            "source_sha256": digest,
            "source_inode": before.st_ino,
            "clone": str(folder / hybrid.GGUF),
            "clone_inode": path.stat().st_ino,
            "clone_nlink": path.stat().st_nlink,
            "clone_sha256": actual.hexdigest(),
            "clone_bytes": before.st_size,
            "clone_method": "APFS clonefile",
            "unchanged_prefix_sha256": prefix.hexdigest(),
            "tail_offset": OFFSET,
            "tail_bytes": len(raw),
            "shape": SHAPE,
            "source_bias_sha256": hybrid._sha(old.tobytes()),
            "clone_bias_sha256": hybrid._sha(raw),
            "env": env,
        }
        with (stage / "verified.json").open("x") as receipt:
            json.dump(info, receipt, indent=2)
            receipt.write("\n")
        bb._fresh(folder)
        stage.rename(folder)
    return info


def export(model, output, arms=VARIANTS):
    model, output = Path(model).resolve(strict=True), Path(output).resolve()
    if (
        output.is_relative_to(model)
        or not arms
        or len(set(arms)) != len(arms)
        or not set(arms) <= set(VARIANTS)
    ):
        raise ValueError("Expected new diagnostic directories outside the source model")
    src = model / hybrid.GGUF
    before = src.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("Expected an ordinary release GGUF")
    for arm in arms:
        bb._fresh(output / f"{arm}-head")
    if output.stat().st_dev != before.st_dev:
        raise ValueError("Place the output on the same volume as the model")
    env = hybrid.verify(model, PIN)
    manifest = (model / hybrid.MANIFEST).read_bytes()
    if hybrid._sha(manifest) != PIN or env.get("RQ4_CONFIDENCE") != "1":
        raise ValueError("Expected the pinned confidence-v1 release")
    digest = json.loads(manifest)["backbone"]["sha256"]
    old = _source_head(src, env)
    for arm in arms:
        info = _export(src, before, digest, env, old, arm, output)
        print(arm, info["clone"], info["clone_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=VARIANTS, default=VARIANTS)
    export(**vars(parser.parse_args()))
