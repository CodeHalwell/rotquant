"""Upgrade the 14.606 GB hybrid's PLE table using only the original BF16 source.

Pack on the source host. Transfer just the resulting directory and pin the
printed digest on the receiving host. Apply builds a new table ready for
qwen4_hybrid seal. Neither step changes the existing model.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from rotquant.checkpoint import _sha256
from scripts import qwen4_small_table as table

# Reproduce with allocation() using the 1,024-row per shard aux/probe.json
# 09bbe0ded00b6c5f8551f2ba1d1935c415ef0686a89a915aef6e154ada9ca1a8.
# All source hashes, codebooks, layout and the resulting choices are pinned.
CONFIG = "f6a540614658b30912de419d20c5db8943791fc2eca30da99beb115ef2c538f8"
W3 = (5, 7, 10, 15, 21, 25, 28, 35, 38, 42, 51, 65, 87, 88, 95)
CHANGED = (
    5,
    7,
    8,
    10,
    28,
    31,
    35,
    38,
    39,
    40,
    42,
    45,
    46,
    51,
    55,
    60,
    62,
    63,
    67,
    69,
    74,
    82,
    86,
    87,
    88,
    93,
    95,
    96,
    99,
    105,
    110,
    127,
)


def allocation(probe, prior, budget=15_000_000_000 - 14_605_501_496 - 16_384):
    """Minimise sampled MSE over all per-shard upgrades, reserving header space."""
    costs = table.ROW_BYTES
    states = {0: (0.0, [])}
    for row, before in zip(probe["by_part"], prior, strict=True):
        next_states = {}
        for used, (loss, bits) in states.items():
            for b in range(before, 4):
                total = used + (costs[b] - costs[before]) * table.base.ROWS
                if total <= budget:
                    trial = (loss + row[str(b)]["mse"], [*bits, b])
                    if total not in next_states or trial < next_states[total]:
                        next_states[total] = trial
        states = next_states
    return min(states.values())[1]


def _target(sources):
    bits = [1 if i == 77 else 3 if i in W3 else 2 for i in range(table.base.PARTS)]
    config = {
        "layout": table._layout(bits),
        "sources": sources,
        "centroids": {str(b): table._book(b).tolist() for b in (2, 3)},
    }
    if table.base._digest(config) != CONFIG:
        raise ValueError("Unexpected target layout, sources or codebooks")
    return config


def _fresh(output, *roots):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if any(output.resolve().is_relative_to(root.resolve()) for root in roots):
        raise ValueError("Use a separate output directory")


@torch.inference_mode()
def pack(cache: Path, output: Path, device="cuda"):
    _fresh(output, cache)
    root, specs = table.base._sources(cache / "table.json")
    config = _target([s["sha256"] for s in specs])
    books = {int(k): torch.tensor(v, device=device) for k, v in config["centroids"].items()}
    skip = set(range(len(specs))) - set(CHANGED)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "delta"
        stage.mkdir()
        parts = []
        for i, source in table._prefetch(root, specs, skip):
            b = config["layout"]["bits"][i]
            tensors, stats = table._pack(source, i, b, books[b], device)
            parts.append(table.base._commit(stage, i, table._plan(config, i), tensors, stats))
            print(f"Upgraded {len(parts)}/{len(CHANGED)} part {i} W{b}", flush=True)
        path = stage / "delta.json"
        path.write_text(table.base._json({"config_sha256": CONFIG, "parts": parts}) + "\n")
        result = {
            "delta_sha256": _sha256(path),
            "bytes": sum(p.stat().st_size for p in stage.iterdir()),
        }
        _fresh(output, cache)
        stage.rename(output)
    return result


def apply(base: Path, delta: Path, digest: str, output: Path):
    from scripts import qwen4_hybrid as hybrid

    _fresh(output, base, delta)
    prior, parts = hybrid._inventory(base, hybrid.BASE_TABLE)
    config = _target(prior["sources"])
    path = delta / "delta.json"
    hybrid.serving._verify(path, digest)
    receipt = json.loads(path.read_bytes())
    changed = [i for i in range(len(parts)) if table._plan(prior, i) != table._plan(config, i)]
    patches = receipt["parts"]
    if receipt["config_sha256"] != CONFIG or [r["part"] for r in patches] != changed:
        raise ValueError("Unexpected delta configuration or coverage")
    expected = {"delta.json"} | {f"{r['part']:03d}-{r['sha256']}.safetensors" for r in patches}
    hybrid.serving._contents(delta, expected)
    for record in patches:
        parts[record["part"]] = record
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "ngram"
        stage.mkdir()
        for i, record in enumerate(parts):
            src = table._verified_path(delta if i in changed else base, config, record)
            table._mapped(src, config["layout"]["bits"][i])
            os.link(src, stage / src.name)
        result = table._finish(stage, config, parts)
        size = result["artifact_bytes"]
        raw = hybrid._manifest(hybrid.BASE_BACKBONE, result["manifest_sha256"], size)
        result["hybrid_bytes"] = hybrid._size(raw, size)
        _fresh(output, base, delta)
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("pack")
    build.add_argument("--cache", type=Path, required=True)
    build.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    merge = commands.add_parser("apply")
    merge.add_argument("--base", type=Path, required=True)
    merge.add_argument("--delta", type=Path, required=True)
    merge.add_argument("--digest", required=True)
    for command in (build, merge):
        command.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    action = {"pack": pack, "apply": apply}[args.pop("command")]
    print(json.dumps(action(**args), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
