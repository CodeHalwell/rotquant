"""Replay the two frozen Qwen3.8-27B block-0 arms under the production page codec.

Requires the prior offline block cache. The original hybrid and the W4 gate
substitution use identical inputs, paired with the BF16 source run in FP32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import save_file

from rotquant.auto_bank import VariantBank
from rotquant.auto_calibration import _seed
from rotquant.auto_search import fingerprint
from rotquant.entropy_linear import EntropyLinear
from rotquant.entropy_pages import _lengths
from rotquant.trits import TritLinear
from scripts.probe_qwen38_block import (
    MODEL,
    PREFIX,
    REVISION,
    SITES,
    _calibrate,
    _forward,
    _load,
    _Rows,
    _score,
)
from scripts.replay_qwen38_hybrid import LOCK

# Reuse the same sixteen prompts as the earlier CPU reinvestment check.
PROMPTS = [
    "I have been to the city twice this year.",
    "What is the cost of two books at five each?",
    "Can I get there in time if we start now?",
    "The house is on the other side of the road.",
    "Write a list of things to take to school.",
    "Why do some people use a car to get to work?",
    "Is it safe to go out in the rain?",
    "Can you explain what will happen next in this story?",
    "Find a way to make this number less than ten.",
    "It took a long time to walk back home.",
    "Write the name of a country in the north.",
    "At what time did she get home last night?",
    "If I give him two more will we have the same number?",
    "Please put the book back on the table when you are done.",
    "How many days are there in a week?",
    "Can you help me with a change in my plan?",
]
QKV = "linear_attn.in_proj_qkv"
GATE = "linear_attn.in_proj_z"


def _tiles(bank, site, label, dims, spec):
    width, out = dims
    seed = _seed(PREFIX + site, 0, 0)
    variants = []
    for i, _ in enumerate(range(0, out, 512 if width > 6144 else 1024)):
        key = f"{site}.{i}"
        if label.startswith("t"):
            v = bank.lookup_ternary(key, seed=seed, block=int(label[1:]))
        else:
            records = bank.lookup(key, (int(label[1:]),), seed=seed, group_size=128, gptq=False)
            v = records[0] if records else None
        if v is None:
            raise FileNotFoundError(f"missing {key} {label}")
        variants.append(v)
    if (
        fingerprint([v.key for v in variants]) != spec["tiles_sha256"]
        or sum(v.nbytes for v in variants) != spec["bytes"]
    ):
        raise ValueError("tile identity or byte cost differs from frozen study")
    return _Rows(bank.load(v) for v in variants).eval()


def _encode(tiles, spec):
    rotation = tiles[0].act_rotation
    if any(
        t.bias is not None
        or t.act_rotation.block != rotation.block
        or not torch.equal(t.act_rotation.signs, rotation.signs)
        for t in tiles
    ):
        raise ValueError("expected a single shared rotation per bias-free projection")
    raw = TritLinear(torch.cat([t.blocks for t in tiles]), rotation, dtype=torch.float32)
    cost = sum(t.nbytes for t in raw.state_dict().values())
    if cost + (len(tiles) - 1) * rotation.signs.nbytes != spec["bytes"]:
        raise ValueError("unexpected tile overhead")
    coded = EntropyLinear.from_linear(raw)
    restored = coded.restore()
    if not torch.equal(raw.blocks, restored.blocks) or not torch.equal(
        rotation.signs, restored.act_rotation.signs
    ):
        raise RuntimeError("Huffman replay changed PTQ1_0 bytes or signs")
    # Count the exact original symbols, excluding the raw low scale byte.
    bits = 0
    for part in (slice(0, 24), slice(24, 26), slice(27, 28)):
        hist = np.bincount(raw.blocks.numpy()[..., part].ravel(), minlength=256)
        bits += int(hist @ _lengths(hist))
    padding = 8 * coded.payload.nbytes - bits
    pages = coded.page_count
    if not 0 <= padding <= pages * 7:
        raise ValueError("inconsistent page padding accounting")
    return coded, {
        "tiles_sha256": spec["tiles_sha256"],
        "tiles": len(tiles),
        "weights": raw.in_features * raw.out_features,
        "original_tiled_bytes": spec["bytes"],
        "raw_bytes_shared_signs": cost,
        "sign_duplication_removed": spec["bytes"] - cost,
        "coded_bytes": coded.nbytes,
        "pages": pages,
        "page_padding_bits": padding,
        "tensor_bytes": {k: t.nbytes for k, t in coded.state_dict().items()},
        "ptq1_0_sha256": hashlib.sha256(raw.blocks.numpy().data).hexdigest(),
        "exact": True,
    }


def _export(path, tile, inputs):
    x = inputs[:32].float().contiguous().clone()
    tensors = {
        "blocks": tile.blocks,
        "signs": tile.act_rotation.signs,
        "inputs": x,
        "reference": tile(x),
        "reference_fp16": tile(x.half()),
    }
    save_file(
        tensors,
        path,
        metadata={"site": QKV, "revision": REVISION, "block": str(tile.act_rotation.block)},
    )
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rotation_block": tile.act_rotation.block,
        "bytes": path.stat().st_size,
        "shapes": {k: list(t.shape) for k, t in tensors.items()},
    }


@torch.no_grad()
def probe(cache, destination, study):
    start = time.monotonic()
    data = study.read_bytes()
    if hashlib.sha256(data).hexdigest() != LOCK:
        raise ValueError("expected the frozen hybrid study")
    frozen = json.loads(data)
    baseline = frozen["results"]["w2_hybrid"]
    table = frozen["projection_scores"]
    layer, calib, batch = _load(cache, False, held_prompts=PROMPTS)
    target, activations = _calibrate(layer, batch)
    lengths = list(map(len, batch[2]))
    bank = VariantBank(
        cache / "block0-packs",
        fingerprint([REVISION, calib[2], "block0-v1", torch.__version__, transformers.__version__]),
    )
    dims = {
        s: (layer.get_submodule(s).in_features, layer.get_submodule(s).out_features) for s in SITES
    }
    destination.mkdir(parents=True, exist_ok=False)
    records = {}
    original = summed = coded = frozen["retained_bf16_bytes"]
    recipe = baseline["recipe"]
    for site, label in recipe.items():
        spec = table[site][label]
        row = _tiles(bank, site, label, dims[site], spec)
        if site == QKV:
            tile = _export(destination / "tile.safetensors", row[0], activations[site])
            print("Exported", tile, flush=True)
        original += spec["bytes"]
        if label.startswith("t"):
            row, receipt = _encode(row, spec)
            records[site] = receipt
            summed += receipt["raw_bytes_shared_signs"]
            coded += receipt["coded_bytes"]
            print(site, receipt["raw_bytes_shared_signs"], receipt["coded_bytes"], flush=True)
        else:
            coded += spec["bytes"]
            summed += spec["bytes"]
        layer.set_submodule(site, row)
    if original != baseline["tensor_bytes"]:
        raise ValueError("wrong source tensor budget")
    gate_cost = table[GATE]["w4"]["bytes"] - table[GATE][recipe[GATE]]["bytes"]
    results = {}
    for arm, extra in [("hybrid", 0), ("gate_w4", gate_cost)]:
        if extra:
            layer.set_submodule(GATE, _tiles(bank, GATE, "w4", dims[GATE], table[GATE]["w4"]))
        actual = _forward(layer, batch)
        scores = [
            _score(a, b)["relative_mse"]
            for a, b in zip(actual.split(lengths), target.split(lengths))
        ]
        results[arm] = {
            "recipe": recipe | ({GATE: "w4"} if extra else {}),
            "original_tiled_bytes": original + extra,
            "raw_bytes_shared_signs": summed + extra,
            "coded_tensor_bytes": coded + extra,
            "margin_vs_original_tiled": original - coded - extra,
            "margin_vs_original_shared_signs": summed - coded - extra,
            "prompt_relative_mse": scores,
            **_score(actual, target),
        }
        if extra:
            base = results["hybrid"]
            results[arm]["wins"] = sum(x < y for x, y in zip(scores, base["prompt_relative_mse"]))
            results[arm]["relative_error_reduction"] = (
                1 - results[arm]["relative_mse"] / base["relative_mse"]
            )
        print(arm, coded + extra, results[arm]["relative_mse"], flush=True)
    return {
        "model": MODEL,
        "revision": REVISION,
        "study_sha256": LOCK,
        "layer": 0,
        "scope": "Replayed 16 previously used prompts from cached IDs. Four merged PTQ1_0 "
        "projections use EntropyLinear with CPU decoding. Each shares one int8 sign vector. "
        "Scalar tiles and retained BF16 costs follow the frozen study. Coded tensors include "
        "all LUTs, scales, page padding, offsets and signs. Excludes file framing and workspace. "
        "FP32 execution, block output error only.",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "prompts": PROMPTS,
        "token_ids": batch[2],
        "tokens": sum(lengths),
        "projections": records,
        "gate_upgrade_bytes": gate_cost,
        "savings_from_codec": summed - coded,
        "savings_from_shared_signs": original - summed,
        "tile": tile,
        "results": results,
        "seconds": time.monotonic() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--study", type=Path, default=Path("research/results/qwen38_27b_hybrid_2026_12_12.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = probe(args.cache, args.output_dir, args.study)
    with (args.output_dir / "receipt.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
