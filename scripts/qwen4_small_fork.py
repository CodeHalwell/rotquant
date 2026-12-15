"""Seal a new gain experiment by linking an existing Qwen4 checkpoint's payloads."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from scripts import optimise_qwen4_small as small


def _gains(gains):
    if (
        not isinstance(gains, list)
        or len(gains) != 4
        or any(type(g) not in (int, float) or not 1 <= g <= 1.25 for g in gains)
    ):
        raise ValueError("Expected four finite expert gains in [1, 1.25]")
    return [float(g) for g in gains]


def _read(path, digest):
    if path.is_symlink() or not path.is_file() or small.sha(path) != digest:
        raise ValueError(f"Wrong digest or unsafe file {path.name}")
    return json.loads(path.read_bytes())


def _flat(folder, expected):
    if folder.is_symlink() or not folder.is_dir() or {p.name for p in folder.iterdir()} != expected:
        raise ValueError(f"Unexpected files in {folder.name}")
    for entry in folder.iterdir():
        if entry.is_symlink() or not entry.is_file():
            raise ValueError("Expected regular files without symlinks")


def _aux(root, meta):
    body = root / "body"
    table = root / "ngram"
    _flat(body, {"manifest.json", small.body.PAYLOAD})
    body_meta = _read(body / "manifest.json", meta["body"]["manifest_sha256"])
    if body_meta["source_sha256"] != meta["source_sha256"]:
        raise ValueError("Body source mismatch")
    if table.is_symlink():
        raise ValueError("Unexpected n-gram symlink")
    parts = _read(table / "manifest.json", meta["table"]["manifest_sha256"])["parts"]
    if [p["part"] for p in parts] != list(range(128)):
        raise ValueError("Expected 128 ordered n-gram parts")
    files = {f"{p['part']:03d}-{p['sha256']}.safetensors": p["bytes"] for p in parts}
    _flat(table, {"manifest.json", *files})
    if any((table / name).stat().st_size != size for name, size in files.items()):
        raise ValueError("Wrong n-gram shard size")
    for path, key in ((body, "body"), (table, "table")):
        if sum(p.stat().st_size for p in path.iterdir()) != meta[key]["artifact_bytes"]:
            raise ValueError(f"Wrong {key} size")


def _payloads(root, recipe, meta):
    expected = {f"layer{i:02}.safetensors" for i in range(40)}
    if {p.name for p in root.iterdir()} != expected | {
        "body",
        "ngram",
        "tokenizer.json",
        "manifest.json",
    }:
        raise ValueError("Unexpected model file count or names")
    if any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Unexpected model symlink")
    if [v["name"] for v in meta["layers"]] != sorted(expected):
        raise ValueError("Expected 40 ordered layers")
    for record, source in zip(meta["layers"], recipe["layers"], strict=True):
        path = root / record["name"]
        if record != {k: source[k] for k in ("name", "bytes", "sha256")}:
            raise ValueError("Inconsistent layer metadata")
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise ValueError("Wrong layer size")
    if (
        not (root / "tokenizer.json").is_file()
        or small.sha(root / "tokenizer.json") != small.prep.TOKENIZER
    ):
        raise ValueError("Wrong tokenizer")
    _aux(root, meta)
    return [p for p in root.rglob("*") if p.is_file() and p != root / "manifest.json"]


def _source(trial, lock_sha256):
    root = trial / "model"
    if trial.is_symlink() or root.is_symlink():
        raise ValueError("Unexpected source symlink")
    lock = _read(trial / "lock.json", lock_sha256)
    if lock["teacher_lock"] != small.LOCK:
        raise ValueError("Wrong teacher lock")
    recipe = _read(trial / "recipe.json", lock["recipe_sha256"])
    meta = _read(root / "manifest.json", lock["manifest_sha256"])
    if (meta["format"], meta["model"], meta["revision"], meta["tokenizer_sha256"]) != (
        small.FORMAT,
        small.MODEL,
        small.REVISION,
        small.prep.TOKENIZER,
    ):
        raise ValueError("Unexpected model or format")
    for key in ("format", "source_sha256", "spec", "counts", "body", "table"):
        if recipe[key] != meta[key]:
            raise ValueError(f"Inconsistent {key}")
    if meta["body"]["source_sha256"] != meta["source_sha256"]:
        raise ValueError("Wrong body source")
    payloads = _payloads(root, recipe, meta)
    size = sum(p.stat().st_size for p in payloads) + (root / "manifest.json").stat().st_size
    if size != lock["artifact_bytes"] or size > meta["spec"]["target"]:
        raise ValueError("Incorrect source artifact size or budget")
    return recipe, meta, payloads


def fork(trial: Path, lock_sha256: str, destination: Path, gains: list[float]) -> str:
    """Create a fresh standalone trial, returning the SHA-256 of its new lock.

    Check all metadata digests and the payload inventory and sizes here.
    The normal model loader verifies the linked weight digests before scoring.
    """
    gains = _gains(gains)
    trial, destination = Path(trial), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if destination.resolve().is_relative_to(trial.resolve()):
        raise ValueError("Expected a separate candidate directory")
    recipe, meta, payloads = _source(trial, lock_sha256)
    for record in (recipe, meta):
        record["spec"]["name"] = destination.name
        record["expert_gains"] = gains
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        root = stage / "model"
        root.mkdir()
        (root / "ngram").mkdir()
        (root / "body").mkdir()
        for path in payloads:
            os.link(path, root / path.relative_to(trial / "model"), follow_symlinks=False)
        digest = small.write(root / "manifest.json", meta)
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        if size > meta["spec"]["target"]:
            raise ValueError("Complete checkpoint exceeds budget")
        lock = {
            "manifest_sha256": digest,
            "artifact_bytes": size,
            "recipe_sha256": small.write(stage / "recipe.json", recipe),
            "teacher_lock": small.LOCK,
        }
        result = small.write(stage / "lock.json", lock)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    return result
