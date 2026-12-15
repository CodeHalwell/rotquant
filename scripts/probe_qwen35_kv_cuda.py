"""Reproduce the frozen T4 KV stress replay on Qwen3.5-4B attention layer 3."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import DynamicCache, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

from scripts.native_hashing import digest
from scripts.probe_kv_adaptive import PROBES, benchmark
from scripts.probe_kv_qwen35 import _project
from scripts.qwen35_mixed_eval import prepare_layer
from scripts.replay_qwen35_fp16 import CASE_HASH, CONFIG_HASH, SOURCE_HASH

CONTEXTS = (4096, 32768)
DECODE = 4
CHUNK = 1024


def _prefix(weights, config, ids):
    """Carry the native recurrent state across all chunks and both stress lengths."""
    rotary = Qwen3_5TextRotaryEmbedding(config).cuda()
    with safe_open(weights, framework="pt") as source:
        hidden = source.get_tensor("model.language_model.embed_tokens.weight")[ids].cuda()
        cache = DynamicCache(config=config)
        for index in range(3):
            layer = prepare_layer(config, index, source.get_tensor, {}, "cuda")
            keyword = (
                "cache"
                if "cache" in inspect.signature(layer.forward).parameters
                else "past_key_values"
            )
            for start in range(0, ids.shape[1], CHUNK):
                block = hidden[:, start : start + CHUNK]
                positions = torch.arange(start, start + block.shape[1], device="cuda")[None]
                embeddings = rotary(block, positions[None].expand(3, -1, -1))
                block.copy_(
                    layer(
                        block,
                        position_ids=positions,
                        position_embeddings=embeddings,
                        attention_mask=None,
                        use_cache=True,
                        **{keyword: cache},
                    )
                )
            if not torch.isfinite(hidden).all():
                raise RuntimeError(f"nonfinite output from prefix layer {index}")
            print("Prefix layer", index, flush=True)
        layer = prepare_layer(config, 3, source.get_tensor, {}, "cpu")
    return layer, rotary.cpu(), hidden.cpu()


def _measure(layer, rotary, hidden, period):
    # The original stress run computed Q/K/V and the gated output projection
    # on CPU and timed only cache writes and attention on CUDA.
    q, k, v, gate = _project(layer, rotary, hidden, PROBES + DECODE)

    def project(y):
        return layer.self_attn.o_proj(y * gate[:, PROBES:])

    source = {
        "layer_index": 3,
        "model": "Qwen3.5-4B FP16",
        "teacher": SOURCE_HASH,
        "diagnostics": CASE_HASH,
        "prompt": "Cyclic concatenation of eight saved prompt_ids",
        "period": period,
        "device": torch.cuda.get_device_name(),
    }
    projections = (q[:, :, PROBES:], k, v, q[:, :, :PROBES])
    return benchmark((projections, source, project), torch.device("cuda"), 2)


@torch.no_grad()
def replay(source: Path, diagnostics: Path, output: Path):
    if os.path.lexists(output):
        raise FileExistsError(output)
    config_path = source / "config.json"
    weights = source / "model.safetensors"
    for path, expected in (
        (diagnostics, CASE_HASH),
        (config_path, CONFIG_HASH),
        (weights, SOURCE_HASH),
    ):
        if digest(path) != expected:
            raise ValueError(f"unexpected SHA-256 for {path.name}")
    if not torch.cuda.is_available():
        raise RuntimeError("this stress replay requires CUDA")
    cfg = Qwen3_5TextConfig(**json.loads(config_path.read_text())["text_config"])
    cfg._attn_implementation = "sdpa"
    sequence = [
        token for row in json.loads(diagnostics.read_text())["cases"] for token in row["prompt_ids"]
    ]
    length = max(CONTEXTS) + DECODE
    ids = torch.tensor((sequence * (1 + length // len(sequence)))[:length]).unsqueeze(0)
    output.mkdir(parents=True, exist_ok=False)
    layer, rotary, hidden = _prefix(weights, cfg, ids)
    for context in CONTEXTS:
        data = _measure(layer, rotary, hidden[:, : context + DECODE], len(sequence))
        payload = json.dumps(data, indent=2, allow_nan=False)
        with (output / f"kv-{context}.json").open("x") as handle:
            handle.write(payload)
        print(
            "KV RESULT",
            context,
            {
                name: (
                    row["storage_bytes"],
                    row["projected_relative_mse"],
                    row["decode_queries_per_second"],
                )
                for name, row in data["results"].items()
            },
            flush=True,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    replay(**vars(args))


if __name__ == "__main__":
    main()
