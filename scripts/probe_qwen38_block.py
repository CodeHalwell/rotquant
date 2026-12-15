"""Compare W3, W4 and a calibration-selected mix on real decoder block zero.

python -m scripts.probe_qwen38_block --cache DIR --fetch --output FILE
Omit --fetch for offline replay. Uses only pinned public byte ranges.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from rotquant.auto_bank import VariantBank
from rotquant.auto_calibration import _seed
from rotquant.auto_search import fingerprint
from scripts.probe_qwen38_projection import MODEL, REVISION, SHA256, SHARD, _read

EMBED = "model-00003-of-00018.safetensors"
PREFIX = "model.language_model.layers.0."
SITES = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.down_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
)
CALIBRATION = (
    "The sun is up and the sky is blue. I can see the sea from here.",
    "A man had three books. He gave one to his son and two to his friend.",
    "When the rain came, we ran back to the house and closed the door.",
    "How many days are there in a week? There are seven days in a week.",
)
HELD_OUT = (
    "I read the news every day to find out what is going on in the world.",
    "The first train left at ten and the last train got in at four.",
    "She put down the book and went out to play with her dog.",
    "What is the best way to get from the city to the other side of the river?",
)
# Half-open intervals. Only the model tokenizer is requested as a complete file.
FILES = {
    "tokenizer.json": (
        "tokenizer.json",
        0,
        12809320,
        "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    ),
    "embedding-header.bin": (
        EMBED,
        0,
        65536,
        "e9b7d6c7a5b37e6a00f99aa5e7b18b402cd1e2c708425d0307c692f9c5f77797",
    ),
    "block0-embeddings.bin": (
        EMBED,
        112792,
        147128472,
        "4e9fbb9cdc7dd11766ffb06bd2eb5784bbc4fed2f827b267ec74fe72aab71761",
    ),
    "block0-gdn.bin": (
        SHARD,
        45400,
        231807768,
        "5736823ac6a77037faea7e4846c4c370853f6373f144a35202e5db79a63ca569",
    ),
    "block0-down.bin": (
        SHARD,
        231807768,
        410065688,
        "dec9dc95995a34a6478bfcb8e080059bf311dcde959030eb8a55fa77603e4783",
    ),
    "block0-gate.bin": (
        SHARD,
        410065688,
        588323608,
        "33f8e7677f361290d5f6a415c00cb56149a8fdbea20122bc13f0e1004b469565",
    ),
    "block0-up.bin": (
        SHARD,
        588323608,
        766591768,
        "94aade81780e790a6ae4f927365351af0582f3a1ab0766e7b0816a7a7b36a25b",
    ),
}


def _verify(cache, fetch):
    for name, (source, start, end, digest) in FILES.items():
        path = cache / name
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            check = path
            if fetch and not path.exists():
                check = Path(temp) / name
                span = ["--range", f"{start}-{end - 1}"] if source != name else []
                response = subprocess.check_output(
                    [
                        "curl",
                        "-q",
                        "-LfsS",
                        "--max-time",
                        "75",
                        "--max-filesize",
                        str(end - start),
                        *span,
                        "--write-out",
                        "%{http_code} %header{content-range}",
                        f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{source}",
                        "--output",
                        str(check),
                    ],
                    text=True,
                )
                if span and not response.startswith(f"206 bytes {start}-{end - 1}/"):
                    raise ValueError(f"invalid HTTP range for {name}")
            h = hashlib.sha256()
            with check.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    h.update(block)
            if check.stat().st_size != end - start or h.hexdigest() != digest:
                raise ValueError(f"invalid pinned input {name}")
            if check != path:
                check.rename(path)


def _header(data):
    offset = int.from_bytes(data[:8], "little") + 8
    return offset, json.loads(data[8:offset])


def _load(cache, fetch, *, held_prompts=HELD_OUT):
    cfg = json.loads(_read(cache, "config.json", fetch))["text_config"]
    index = json.loads(_read(cache, "model.safetensors.index.json", fetch))["weight_map"]
    base, header = _header(_read(cache, "header.bin", fetch, (0, 65536)))
    _verify(cache, fetch)
    state = {}
    for file, (shard, left, right, _) in FILES.items():
        if shard != SHARD:
            continue
        data = torch.from_file(str(cache / file), size=(right - left) // 2, dtype=torch.bfloat16)
        for key, spec in header.items():
            if not key.startswith(PREFIX):
                continue
            a, b = (base + off for off in spec["data_offsets"])
            if not left <= a < b <= right:
                continue
            if index[key] != SHARD or spec["dtype"] != "BF16":
                raise ValueError(f"unexpected tensor {key}")
            state[key.removeprefix(PREFIX)] = data[(a - left) // 2 : (b - left) // 2].view(
                spec["shape"]
            )
    config = qwen.Qwen3_5TextConfig(**cfg)
    with torch.device("meta"):
        layer = qwen.Qwen3_5DecoderLayer(config, 0)
    layer.load_state_dict(state, strict=True, assign=True)
    if config.layer_types[0] != "linear_attention":
        raise ValueError("expected Gated DeltaNet in layer zero")
    offset, header = _header((cache / "embedding-header.bin").read_bytes())
    key = "model.language_model.embed_tokens.weight"
    item = header[key]
    hidden = config.hidden_size
    _, start, end, _ = FILES["block0-embeddings.bin"]
    if (
        index[key] != EMBED
        or item["dtype"] != "BF16"
        or item["shape"][1] != hidden
        or start != offset + item["data_offsets"][0] + 11 * hidden * 2
    ):
        raise ValueError("unexpected embedding range")
    table = torch.from_file(
        str(cache / "block0-embeddings.bin"), size=(end - start) // 2, dtype=torch.bfloat16
    ).view(-1, hidden)
    tokenizer = Tokenizer.from_file(str(cache / "tokenizer.json"))

    def batch(prompts):
        tokens = [tokenizer.encode(text, add_special_tokens=False).ids for text in prompts]
        ids = nn.utils.rnn.pad_sequence([torch.tensor(x) for x in tokens], batch_first=True)
        mask = torch.arange(ids.size(1))[None] < torch.tensor([len(x) for x in tokens])[:, None]
        selected = ids[mask] - 11
        if selected.min() < 0 or selected.max() >= table.size(0):
            raise ValueError("prompt tokens outside pinned embedding range")
        x = torch.zeros(*ids.shape, hidden)
        x[mask] = table[selected].float()
        return x, mask, tokens

    return layer.eval().float(), batch(CALIBRATION), batch(held_prompts)


def _forward(layer, batch):
    x, mask, _ = batch
    # Gated DeltaNet consumes the padding mask and has no positional rotation.
    return layer(x, attention_mask=mask.long(), position_embeddings=None)[mask]


def _calibrate(layer, batch):
    activations = {}
    handles = []
    for name in SITES:

        def record(module, inputs, site=name):
            activations[site] = inputs[0][batch[1]].clone()

        handles.append(layer.get_submodule(name).register_forward_pre_hook(record))
    try:
        reference = _forward(layer, batch)
    finally:
        for handle in handles:
            handle.remove()
    return reference, activations


class _Rows(nn.ModuleList):
    """Disjoint output rows use the same rotation and aligned scale groups."""

    def forward(self, x):
        return torch.cat([tile(x) for tile in self], dim=-1)


def _fit(bank, name, module, x, check):
    seed = _seed(PREFIX + name, 0, 0)
    rows = 512 if module.in_features > 6144 else 1024
    variants = {3: [], 4: []}
    scores = {3: 0.0, 4: 0.0}
    energy = 0.0
    for i, weight in enumerate(module.weight.split(rows)):
        check()
        part = nn.Linear(module.in_features, weight.shape[0], bias=False, device="meta")
        part.weight = nn.Parameter(weight, requires_grad=False)
        sample_energy = F.linear(x, weight).square().sum().item()
        energy += sample_energy
        for entry in bank.fit(
            f"{name}.{i}",
            part,
            (3, 4),
            seed=seed,
            group_size=128,
            activations=x,
            check_budget=check,
        ):
            variants[entry.bits].append(entry)
            scores[entry.bits] += entry.score * sample_energy
    table = {
        bits: {
            "bytes": sum(v.nbytes for v in entries),
            "calibration_relative_mse": scores[bits] / energy,
        }
        for bits, entries in variants.items()
    }
    return variants, table


def _select(table):
    cap = sum(table[n][b]["bytes"] for b in (3, 4) for n in SITES) // 2
    feasible = []
    for choice in itertools.product((3, 4), repeat=len(SITES)):
        entries = [table[n][b] for n, b in zip(SITES, choice)]
        cost = sum(e["bytes"] for e in entries)
        if cost <= cap:
            feasible.append((sum(e["calibration_relative_mse"] for e in entries), cost, choice))
    return cap, len(feasible), dict(zip(SITES, min(feasible)[2]))


def _score(predicted, reference):
    relative = ((predicted - reference).square().sum() / reference.square().sum()).item()
    return {
        "relative_mse": relative,
        "relative_rmse": math.sqrt(relative),
        "mean_token_cosine": F.cosine_similarity(predicted, reference, dim=-1).mean().item(),
    }


def _rescore(layer, bank, variants, table, cap, batch, target, check):
    """Screen feasible combinations on the intact block, reusing both fitted widths."""
    choices = {}
    for name in SITES:
        for bits in (3, 4):
            check()
            rows = _Rows(bank.load(v) for v in variants[name][bits]).eval()
            for tile in rows:
                tile._fp_cache = tile.qweight.dequantize().float()
                tile.fallback = True
            choices[name, bits] = rows
    scores = []
    for widths in itertools.product((3, 4), repeat=len(SITES)):
        check()
        cost = sum(table[n][b]["bytes"] for n, b in zip(SITES, widths))
        if cost > cap:
            continue
        for name, bits in zip(SITES, widths):
            layer.set_submodule(name, choices[name, bits])
        loss = _score(_forward(layer, batch), target)["relative_mse"]
        if not math.isfinite(loss):
            raise ValueError("nonfinite block loss")
        scores.append((loss, cost, widths))
    return dict(zip(SITES, min(scores)[2])), sorted(scores)


@torch.no_grad()
def run(cache, fetch, rescore=False):
    torch.set_num_threads(4)
    layer, calibration, held = _load(cache, fetch)
    start = time.monotonic()

    def check():
        if time.monotonic() - start > 165:
            raise TimeoutError("decoder block probe exceeded wall-clock budget")

    source_bytes = 2 * sum(p.numel() for p in layer.parameters())
    keep = source_bytes - 2 * sum(layer.get_submodule(n).weight.numel() for n in SITES)
    reference, activations = _calibrate(layer, calibration)
    variants, table, results = {}, {}, {}
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        key = fingerprint(
            [REVISION, calibration[2], "block0-v1", torch.__version__, transformers.__version__]
        )
        bank = VariantBank(cache / "block0-packs" if rescore else Path(temp), key)
        for name in SITES:
            variants[name], table[name] = _fit(
                bank, name, layer.get_submodule(name), activations[name], check
            )
            print(f"Fitted {name} ({time.monotonic() - start:.1f}s)", flush=True)
        cap, feasible, mixed = _select(table)
        plans = {"w3": dict.fromkeys(SITES, 3), "w4": dict.fromkeys(SITES, 4), "mixed": mixed}
        # No held-out activations or metrics are used during fitting or selection.
        expected = _forward(layer, held)
        if rescore:
            plans["block_selected"], scores = _rescore(
                layer, bank, variants, table, cap, calibration, reference, check
            )
            if len(scores) != feasible:
                raise ValueError("incomplete assignment coverage")
        for label, plan in plans.items():
            for name, bits in plan.items():
                check()
                layer.set_submodule(name, _Rows(bank.load(v) for v in variants[name][bits]).eval())
            stored = keep + sum(table[n][b]["bytes"] for n, b in plan.items())
            results[label] = {
                "bits": plan,
                "stored_block_tensor_bytes": stored,
                "compression_ratio": source_bytes / stored,
                "calibration": _score(_forward(layer, calibration), reference),
                "held_out": _score(_forward(layer, held), expected),
            }
            check()
            print(label, results[label]["held_out"], flush=True)

    return {
        "model": MODEL,
        "revision": REVISION,
        "layer": 0,
        "block_type": "linear_attention",
        "scope": "One decoder block on plain text. No language-model evaluation.",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cpu_threads": 4,
        "source": "BF16 block and embedding rows 11 through 14367, FP32 compute for all arms.",
        "source_block_bytes": source_bytes,
        "retained_bf16_bytes": keep,
        "ranges": "File, inclusive start, exclusive end and SHA-256 for each input.",
        "files": FILES,
        "metadata_sha256": {
            n: SHA256[n] for n in ("config.json", "model.safetensors.index.json", "header.bin")
        },
        "method": "VariantBank RTN, FWHT-128, Gaussian codes, group 128, MSE search, 8-bit scales.",
        "tiles": "512 output rows for down_proj, 1024 elsewhere. Shared site seed from base 0.",
        "sizes": "Tensor payload including per-tile signs and scales, plus unmodified BF16 tensors.",
        "selection": "Minimum summed per-projection calibration relative MSE under midpoint byte cap.",
        **(
            {
                "block_search": {
                    "objective": "Minimise full block relative MSE on calibration",
                    "sites": SITES,
                    "rows_loss_bytes_widths": scores,
                }
            }
            if rescore
            else {}
        ),
        "projection_byte_cap": cap,
        "feasible_assignments": feasible,
        "projection_scores": table,
        "scoring": "Squared Frobenius error over squared reference norm, valid output tokens only.",
        "calibration": {
            "prompts": CALIBRATION,
            "token_ids": calibration[2],
            "tokens": int(calibration[1].sum()),
        },
        "held_out": {"prompts": HELD_OUT, "token_ids": held[2], "tokens": int(held[1].sum())},
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Cache fitted tiles and test every feasible assignment on calibration",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output path already exists")
    args.cache.mkdir(parents=True, exist_ok=True)
    result = json.dumps(run(args.cache, args.fetch, args.rescore), indent=2, allow_nan=False)
    with args.output.open("x") as output:
        output.write(result + "\n")


if __name__ == "__main__":
    main()
