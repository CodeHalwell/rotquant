"""Collect first-layer Qwen4 MoE inputs from plain text and a pinned header audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import torch

from scripts.audit_qwen4_moe import BASE, REVISION, _inventory, _sources

TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
CONFIG = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
BLOCK = "model.language_model.layers.0."
EMBED = "model.language_model.embed_tokens.weight"
TEXT = {
    "calibration": [
        "The first train to London leaves the station just after seven in the morning.",
        "Write a function that adds the numbers in a list and returns the result.",
        "Why does the sky change colour when the sun sets over the sea?",
    ],
    "held_out": [
        "A small boat crossed the lake before the wind changed direction.",
        "If a box has twelve apples and three are removed, how many remain?",
        "def mean(values):\n    return sum(values) / len(values)\n",
    ],
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _spans(audit, ids):
    """Map individual input rows and the layer-zero prefix to physical BF16 ranges."""
    inventory, _ = _inventory(*_sources(audit, fetch=False))
    for name, desc in inventory.items():
        if name != EMBED and not (name.startswith(BLOCK) and ".mlp." not in name):
            continue
        shard, base, shape = desc["shard"], desc["start"], desc["shape"]
        if desc["dtype"] != "BF16":
            raise ValueError("Invalid tensor dtype")
        if name == EMBED:
            if shape != [248320, 2048] or not ids or min(ids) < 0 or max(ids) >= shape[0]:
                raise ValueError("Invalid token rows")
            for i in sorted(set(ids)):
                yield i, shard, base + 4096 * i, 4096, (2048,)
        else:
            yield name.removeprefix(BLOCK), shard, base, desc["stop"] - base, shape


def _get(url, start=None, size=None):
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start + size - 1}"
        url += f"?block={start}-{start + size - 1}"
    with urlopen(Request(url, headers=headers), timeout=90) as r:
        if start is not None:
            span = r.headers.get("Content-Range", "").split("/")[0]
            if r.status != 206 or span != f"bytes {start}-{start + size - 1}":
                raise ValueError("Server did not return the requested range")
        data = r.read((size or 16_000_000) + 1)
        if size is not None and len(data) != size:
            raise ValueError("Truncated range")
        return data


def _fetch(cache, span):
    key, shard, start, size, shape = span
    path = cache / f"{shard}.{start}.{size}.bin"
    digest = path.with_suffix(".sha256")
    if not path.exists() or not digest.exists() or _sha(path.read_bytes()) != digest.read_text():
        for attempt in range(4):
            try:
                data = _get(f"{BASE}/{shard}", start, size)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        path.write_bytes(data)
        digest.write_text(_sha(data))
    data = bytearray(path.read_bytes())
    tensor = torch.frombuffer(data, dtype=torch.bfloat16).view(shape)
    return key, tensor, {"file": shard, "offset": start, "bytes": size, "sha256": _sha(data)}


def _prefix(config, state):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextConfig,
        Qwen4MoeTextDecoderLayer,
    )

    config = Qwen4MoeTextConfig(**config)
    if config.layer_types[0] != "linear_attention" or 1 in config.ple_layer_ids:
        raise ValueError("Expected layer zero without PLE or rotary attention")
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(config, 0)
    # Use the official forward for the whole path up to the MoE boundary.
    layer.mlp = torch.nn.Identity()
    layer.load_state_dict(state, strict=True, assign=True)
    return layer.eval()


@torch.inference_mode()
def _collect(layer, rows, inputs, hc_count):
    seen = []
    hook = layer.mlp.register_forward_pre_hook(lambda _, x: seen.append(x[0][0].float()))
    try:
        for ids in inputs:
            x = torch.stack([rows[i] for i in ids])[None].repeat(1, 1, hc_count)
            layer(x, position_embeddings=None, cache=None)
    finally:
        hook.remove()
    result = torch.cat(seen)
    if len(result) != sum(map(len, inputs)) or not torch.isfinite(result).all():
        raise ValueError("Bad captured activations")
    return result.contiguous()


def collect(audit, cache, output):
    from safetensors.torch import save_file
    from tokenizers import Tokenizer

    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Use a fresh output file")
    cache.mkdir(parents=True, exist_ok=True)
    tokenizer = cache / "tokenizer.json"
    if not tokenizer.exists():
        tokenizer.write_bytes(_get(f"{BASE}/tokenizer-compat/tokenizer.json"))
    config = (audit / "config.json").read_bytes()
    if _sha(tokenizer.read_bytes()) != TOKENIZER or _sha(config) != CONFIG:
        raise ValueError("Wrong tokenizer or config revision")
    model = json.loads(config)["text_config"]
    tok = Tokenizer.from_file(str(tokenizer))
    tokens = {k: [tok.encode(x, add_special_tokens=False).ids for x in v] for k, v in TEXT.items()}
    spans = list(_spans(audit, [i for split in tokens.values() for row in split for i in row]))
    if sum(s[3] for s in spans) > 100_000_000:
        raise ValueError("Unexpected layer size")
    state, rows, receipts = {}, {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, tensor, receipt in pool.map(lambda span: _fetch(cache, span), spans):
            if str(key) in receipts:
                raise ValueError("Duplicate tensor")
            receipts[str(key)] = receipt
            (rows if isinstance(key, int) else state)[key] = tensor
    layer = _prefix(model, state)
    captured = {k: _collect(layer, rows, v, model["hc_count"]) for k, v in tokens.items()}
    output.parent.mkdir(exist_ok=True, parents=True)
    save_file(captured, output)
    record = {
        "revision": REVISION,
        "sha256": _sha(output.read_bytes()),
        "texts": TEXT,
        "token_ids": tokens,
        "tokenizer_sha256": TOKENIZER,
        "config_sha256": CONFIG,
        "tensors": receipts,
    }
    output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(record["sha256"], {k: list(v.shape) for k, v in captured.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    collect(**vars(parser.parse_args()))
