"""Stage an explicitly named mounted checkpoint into a fresh Colab job directory."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from contextlib import ExitStack
from pathlib import Path

from .colab_bundle import _model_files, check_volume_model
from .colab_storage import volume_path

_CHUNK = 8 << 20


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _copy_file(folder_fd, path, info, target, advance):
    """Read only the regular file selected in the initial inventory."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path.name, flags, dir_fd=folder_fd), "rb") as src:
        if _identity(os.fstat(src.fileno())) != _identity(info):
            raise ValueError("Mounted model file changed before staging")
        digest = hashlib.sha256()
        with target.open("xb") as out:
            remaining = info.st_size
            while remaining:
                chunk = src.read(min(_CHUNK, remaining))
                if not chunk:
                    raise ValueError("Truncated mounted model file")
                digest.update(chunk)
                out.write(chunk)
                remaining -= len(chunk)
                advance(len(chunk))
        if src.read(1) or _identity(os.fstat(src.fileno())) != _identity(info):
            raise ValueError("Mounted model file changed during staging")

    return {"name": path.name, "bytes": info.st_size, "sha256": digest.hexdigest()}


def _verify(folder, files, plan):
    if [p.name for p in _model_files(folder, plan)] != [entry["name"] for entry in files]:
        raise ValueError("Model inventory changed while staging")
    for entry in files:
        path = folder / entry["name"]
        digest = hashlib.sha256()
        with path.open("rb") as staged:
            for block in iter(lambda: staged.read(_CHUNK), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError("Staged model failed verification")
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            # Validate tensor headers without materialising any tensor or unpickling data.
            with safe_open(path, framework="pt", device="cpu") as handle:
                if not handle.keys():
                    raise ValueError("Empty model shard")


def stage_volume_model(job, *, progress=None):
    """Read only the existing upload allowlist. The mounted source is never modified."""
    root = Path.cwd()
    name = job.get("volume_model")
    check_volume_model(name)
    if not job.get("volume"):
        raise ValueError("A mounted model requires a volume")
    volume = volume_path(job["volume"], root.name).parent
    plan = "--plan-only" in job["argv"]
    dest = root / "model"
    results = root / "results"
    receipt = results / "staged-model.json"
    if results.is_symlink() or receipt.is_symlink() or receipt.exists():
        raise FileExistsError("Invalid or existing staged model receipt")
    with ExitStack() as directories:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(volume, flags)
        directories.callback(os.close, fd)
        source = volume
        for child in ("models", name):
            source = source / child
            fd = os.open(child, flags, dir_fd=fd)
            directories.callback(os.close, fd)
        if any(path.is_symlink() for path in source.iterdir()):
            raise ValueError("Mounted models must not contain symlinks")
        inventory = {path: path.lstat() for path in _model_files(source, plan)}
        if not all(stat.S_ISREG(info.st_mode) for info in inventory.values()):
            raise ValueError("Expected regular mounted model files")
        total = sum(info.st_size for info in inventory.values())
        if shutil.disk_usage(root).free < total:
            raise OSError(f"Insufficient runtime disk to stage {total:,} bytes")
        copied = 0

        def advance(size):
            nonlocal copied
            copied += size
            if progress:
                progress(copied, total)

        advance(0)
        results.mkdir(mode=0o700, exist_ok=True)
        dest.mkdir(mode=0o700)
        try:
            files = [
                _copy_file(fd, path, info, dest / path.name, advance)
                for path, info in inventory.items()
            ]
            volume_path(job["volume"], root.name)
            if not os.path.samestat(source.lstat(), os.fstat(fd)) or any(
                _identity(path.lstat()) != _identity(info) for path, info in inventory.items()
            ):
                raise ValueError("Mounted model changed during staging")
            _verify(dest, files, plan)
            record = {
                "format": "rotquant-staged-model-v1",
                "volume_model": name,
                "plan_only": plan,
                "bytes": total,
                "files": files,
            }
            with receipt.open("x") as out:
                json.dump(record, out, indent=2)
        except BaseException:
            shutil.rmtree(dest)
            raise
    return record
