"""Build the 15 GB Qwen4 candidate's n-gram table from the pinned corrected model.

Resume by repeating the command against the same dedicated output directory.
Only changed shards read BF16 rows from the original source cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rotquant.checkpoint import _sha256
from scripts import qwen4_small_table as table
from scripts.qwen4_small_compare import SOURCE
from scripts.qwen4_speed import CHECKPOINT

# E15's aux/probe.json SHA256 is
# 09bbe0ded00b6c5f8551f2ba1d1935c415ef0686a89a915aef6e154ada9ca1a8.
# qwen4_small_aux.table_plan(probe, 122, 0) retains these six shards, listed
# in descending ternary minus W2 MSE over 1,024 deterministic rows per shard.
W2 = (21, 38, 65, 32, 88, 15)
# Canonical digest of the corrected table configuration with only bits changed.
_CONFIG = "11aa464ec2696a5b4c11cec155979494cb199b8814033f19fc486be36bf9b0d5"


def plan():
    return [2 if i in W2 else 1 for i in range(table.base.PARTS)]


def _prior(cache, model):
    path = model / "manifest.json"
    if path.is_symlink() or _sha256(path) != CHECKPOINT:
        raise ValueError("Wrong corrected model manifest")
    previous = json.loads(path.read_bytes())
    source = cache / "sources.json"
    if source.is_symlink() or not _sha256(source) == previous["source_sha256"] == SOURCE:
        raise ValueError("Wrong original source cache")
    folder = model / "ngram"
    digest = previous["table"]["manifest_sha256"]
    if folder.is_symlink() or (folder / table.base.MANIFEST).is_symlink():
        raise ValueError("Expected the corrected n-gram directory")
    table.verify_sources(cache, folder, digest)
    config, _ = table._manifest(folder, digest)
    target = {**config, "layout": table._layout(plan())}
    if table.base._digest(target) != _CONFIG or config["centroids"]["2"] != table._book(2).tolist():
        raise ValueError("Changed n-gram sources or W2 centroids")
    return folder, digest


def metadata(output: Path):
    """Recheck every completed shard and recover the standard table receipt."""
    output = Path(output)
    path = output / table.base.MANIFEST
    if output.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Missing or invalid completed n-gram manifest")
    config, records = table._manifest(output, _sha256(path))
    if table.base._digest(config) != _CONFIG or config["layout"]["bits"] != plan():
        raise ValueError("Unexpected 15 GB n-gram configuration")
    found = table._resume(output, config)
    if records != [found[i] for i in range(table.base.PARTS)]:
        raise ValueError("N-gram receipt differs from its shards")
    # With an existing manifest _finish validates its canonical bytes and
    # aggregate metrics before returning the same receipt as compress().
    return table._finish(output, config, records)


def build(cache: Path, model: Path, output: Path, *, device="cuda"):
    """Hardlink compatible shards and refit only missing ternary shards."""
    cache, model, output = Path(cache), Path(model), Path(output)
    if (
        output.is_symlink()
        or (output / table.base.MANIFEST).is_symlink()
        or output.resolve().is_relative_to(model.resolve())
        or output.resolve() == cache.resolve()
    ):
        raise ValueError("Use a separate output directory")
    prior = _prior(cache, model)
    return table.compress(cache, output, bits=plan(), device=device, reuse=[prior])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    report = build(args.cache, args.model, args.output, device=args.device)
    print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
