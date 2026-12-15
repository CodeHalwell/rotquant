"""Reproduce a pinned n-gram table despite unordered safetensors metadata keys."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from scripts.optimise_qwen4_prefix import sha

PIN = "2bb93ff27c9b25805f25f75e87ff5210385dcb0d404963c156746d3618447516"


def header(stream):
    prefix = stream.read(8)
    length = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 0 < length <= 65536:
        raise ValueError("Invalid table header")
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("Incomplete table header")
    return prefix + raw


def capture(table, output):
    manifest = table / "manifest.json"
    if sha(manifest) != PIN:
        raise ValueError("Unexpected reference table")
    output.mkdir(parents=True)
    shutil.copyfile(manifest, output / "ngram.json")
    for r in json.loads(manifest.read_bytes())["parts"]:
        name = f"{r['part']:03}"
        with (table / f"{name}-{r['sha256']}.safetensors").open("rb") as f:
            (output / (name + ".header")).write_bytes(header(f))


def replay(src, expected, target, digest):
    with src.open("rb") as f:
        original = header(f)
        if json.loads(original[8:]) != json.loads(expected[8:]):
            raise ValueError("Tensor layout or metadata changed")
        if original == expected:
            os.link(src, target)
        else:
            with target.open("xb") as out:
                out.write(expected)
                shutil.copyfileobj(f, out, length=4 << 20)
    if sha(target) != digest:
        raise ValueError("Reconstructed n-gram payload differs from B18")
    return int(original != expected)


def restore(table, headers, output):
    manifest = headers / "ngram.json"
    if sha(manifest) != PIN or output.exists() or output.is_symlink():
        raise ValueError("Expected pinned headers and a fresh destination")
    original = json.loads(manifest.read_bytes())
    rebuilt = json.loads((table / "manifest.json").read_bytes())
    if any(original[k] != rebuilt[k] for k in ("config", "metrics")):
        raise ValueError("Table settings or metrics changed")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "model"
        folder.mkdir()
        changed = 0
        for a, b in zip(original["parts"], rebuilt["parts"], strict=True):
            name = f"{a['part']:03}"
            src = table / f"{name}-{b['sha256']}.safetensors"
            if sha(src) != b["sha256"]:
                raise ValueError("Source shard changed")
            expected = (headers / (name + ".header")).read_bytes()
            dest = folder / f"{name}-{a['sha256']}.safetensors"
            changed += replay(src, expected, dest, a["sha256"])
        shutil.copyfile(manifest, folder / "manifest.json")
        folder.rename(output)
    print("B18 verified", len(original["parts"]), "reordered", changed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("table", "headers", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    restore(args.table, args.headers, args.output)
