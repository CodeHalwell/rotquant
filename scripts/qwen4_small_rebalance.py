"""Rebalance the 18 GB checkpoint between n-gram rows and the dense body."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path

from scripts import qwen4_small_fork as sealed
from scripts import qwen4_small_table as table

small = sealed.small
PARENTS = ("under18", "under15", "under2075")
BUDGET = 18_000_000_000
HEADROOM = 400_000


def _parents(root, locks):
    sources = [sealed._source(root / name, pin) for name, pin in zip(PARENTS, locks, strict=True)]
    recipe, meta, _ = sources[0]
    rich = sources[2][1]["body"]
    for name, (_, parent, _) in zip(PARENTS, sources, strict=True):
        if parent["spec"]["name"] != name or parent["source_sha256"] != meta["source_sha256"]:
            raise ValueError("Unexpected parent name or source")
    if meta["spec"]["target"] != BUDGET or (rich["bits"], rich["vocab_bits"]) != (6, 6):
        raise ValueError("Expected an 18 GB budget and W6 body")
    tables = []
    for name, (_, parent, _) in zip(PARENTS[:2], sources[:2], strict=True):
        folder = root / name / "model" / "ngram"
        config, parts = table._manifest(folder, parent["table"]["manifest_sha256"])
        if config["layout"]["bits"] != parent["table"]["bits"]:
            raise ValueError("Parent table precision mismatch")
        tables.append((folder, config, parts))
    if tables[0][1]["sources"] != tables[1][1]["sources"]:
        raise ValueError("Parent n-gram source mismatch")
    return recipe, meta, rich, tables


def _rank(medium, compact):
    choices = []
    for i, (old, new) in enumerate(zip(medium, compact, strict=True)):
        saving = old["bytes"] - new["bytes"]
        delta = new["stats"][0] - old["stats"][0]
        if not math.isfinite(delta):
            raise ValueError("Invalid shard squared error")
        if saving > 0:
            choices.append((delta / saving, i))
    return [i for _, i in sorted(choices)]


def _mixed(tables, swapped):
    selected = [tables[int(i in swapped)] for i in range(table.base.PARTS)]
    bits = [config["layout"]["bits"][i] for i, (_, config, _) in enumerate(selected)]
    books = {}
    for b, (_, config, _) in zip(bits, selected, strict=True):
        if b != 1:
            values = config["centroids"][str(b)]
            if books.setdefault(str(b), values) != values:
                raise ValueError("Incompatible parent centroids")
    config = {
        "layout": table._layout(bits),
        "sources": tables[0][1]["sources"],
        "centroids": books,
    }
    records = [parts[i] for i, (_, _, parts) in enumerate(selected)]
    return config, records, selected


def _choose(model, tables, meta, fixed):
    limit = BUDGET - HEADROOM
    order = _rank(tables[0][2], tables[1][2])
    for count in range(len(order) + 1):
        config, records, selected = _mixed(tables, set(order[:count]))
        if fixed + sum(r["bytes"] for r in records) > limit:
            continue
        # Include both serialized manifests at the exact cutoff.
        with tempfile.TemporaryDirectory(dir=model) as tmp:
            path = Path(tmp)
            receipt = table._finish(path, config, records)
            manifest = path / "candidate.json"
            meta["table"] = receipt
            digest = small.write(manifest, meta)
            size = fixed + receipt["artifact_bytes"] + manifest.stat().st_size
            if size > limit:
                continue
            manifest.rename(model / "manifest.json")
            (path / "manifest.json").rename(model / "ngram" / "manifest.json")
        for i, ((folder, parent, _), record) in enumerate(zip(selected, records, strict=True)):
            if table._plan(parent, i) != table._plan(config, i):
                raise ValueError("Changed n-gram decoding plan")
            name = f"{i:03d}-{record['sha256']}.safetensors"
            os.link(folder / name, model / "ngram" / name, follow_symlinks=False)
        return digest, size, order[:count]
    raise ValueError("Insufficient shard savings for W6 body and headroom")


def _bytes(model):
    return sum(p.stat().st_size for p in model.rglob("*") if p.is_file())


def rebalance(root: Path, output: Path, locks: list[str]) -> str:
    """Build a standalone sealed trial, returning its new lock digest."""
    root, output = Path(root), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if any(output.resolve().is_relative_to((root / p).resolve()) for p in PARENTS):
        raise ValueError("Output must be separate from the original trials")
    recipe, meta, body, tables = _parents(root, locks)
    for data in (recipe, meta):
        data["spec"].update(name=output.name, body="body66", table="balanced")
        data["body"] = body
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        model = stage / "model"
        (model / "ngram").mkdir(parents=True)
        small._link_tree(root / "under2075" / "model" / "body", model / "body")
        for name in ["tokenizer.json", *(r["name"] for r in meta["layers"])]:
            os.link(root / "under18" / "model" / name, model / name, follow_symlinks=False)
        digest, size, swaps = _choose(model, tables, meta, _bytes(model))
        if size != _bytes(model) or size > BUDGET - HEADROOM:
            raise ValueError("Rebalanced model size mismatch")
        recipe["table"] = meta["table"]
        recipe["rebalance"] = {
            "parents": dict(zip(PARENTS, locks, strict=True)),
            "small_parts": swaps,
            "headroom": HEADROOM,
        }
        lock = {
            "manifest_sha256": digest,
            "artifact_bytes": size,
            "recipe_sha256": small.write(stage / "recipe.json", recipe),
            "teacher_lock": small.LOCK,
        }
        pin = small.write(stage / "lock.json", lock)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    print("sealed", pin, size, "swapped", len(swaps), flush=True)
    return pin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--locks", nargs=3, required=True, metavar=PARENTS)
    rebalance(**vars(parser.parse_args()))
