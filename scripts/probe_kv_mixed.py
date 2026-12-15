"""Replay one fixed 4,096+4 calibration sequence through a verified mixed Qwen checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from rotquant.codebooks import build_scalar_codebook
from rotquant.kv_cache import KVQuantConfig
from rotquant.kv_runtime import (
    RotatedKVCache,
    RotatedKVLayer,
    _packed_attention_route,
    cache_storage_bytes,
)
from rotquant.pack import pack_indices, unpack_indices
from scripts.probe_kv_qwen35 import DECODE, PROMPT, _calibration, _layer, _vocabulary
from scripts.qwen35_mixed_budget import REVISION, Bank

MANIFEST = "2f8ab4b674e5a30326525b7244715f937262a66e6a80fdbfacecfbe0c3da5623"
RECIPE = "661415d94fad7ba9aab6a243fe91caf2f8d9aa490f5828e056e77cbaaf32b1b3"
TOKEN_DIGEST = "7fa72f8964331c290305c215f8da8d0f2008eb1431cc08024d05cb58f2290c2d"
CONFIG = KVQuantConfig(bits=4, group_size=64, sink_tokens=4, recent_window=32)
PAGE_SIZE = 256


def _check_device(device):
    """Exercise the actual scalar grid, bitstream, tier transition and streamed GQA."""
    grid = build_scalar_codebook("gaussian", 16).to(device)
    indices = grid.encode(grid.centroids)
    packed = pack_indices(indices, 4)
    if packed.data.device.type != device or not torch.equal(
            unpack_indices(packed).cpu(), torch.arange(16)):
        raise RuntimeError("device codebook or packing check failed")
    layer = RotatedKVLayer(CONFIG, PAGE_SIZE)
    k, v = torch.randn(2, 1, 4, 301, 256, dtype=torch.float16)
    q = torch.randn(1, 16, 1, 256, dtype=torch.float16)
    layer.update(k[:, :, :-1].to(device), v[:, :, :-1].to(device))
    layer.update(k[:, :, -1:].to(device), v[:, :, -1:].to(device))
    actual = layer.attend(q.to(device), 1 / 16).cpu()
    tiles = list(layer._tiles())
    keys, values = (torch.cat(parts, dim=2).cpu() for parts in zip(*tiles))
    query = layer.rotations[0].rotate_activation(q.float().to(device)).cpu()
    scores = query.view(1, 4, 4, 256) @ keys.transpose(-1, -2) / 16
    reduced = (scores.softmax(-1) @ values).reshape_as(q)
    expected = layer.rotations[1].inverse_activation(reduced.to(device)).cpu()
    torch.testing.assert_close(actual.float(), expected, atol=5e-4, rtol=2e-3)
    return {"gaussian_grid_roundtrip": True, "packed_words_device": device,
            "integer_pack_unpack_device": "cpu" if device == "mps" else device,
            "streamed_vs_dense_reconstructed_max_abs": float((actual - expected).abs().max())}


def _forward(layer, rotary, x, cache, prompt):
    """Process a complete unpadded prompt, then advance one token per call."""
    keyword = "cache" if "cache" in inspect.signature(layer.forward).parameters else "past_key_values"
    outputs = []
    start = 0
    for part in (x[:, :prompt], *x[:, prompt:].split(1, dim=1)):
        positions = torch.arange(start, start + part.shape[1], device=x.device)[None]
        embeddings = rotary(part, positions[None].expand(3, -1, -1))
        outputs.append(layer(part, position_ids=positions, position_embeddings=embeddings,
                             attention_mask=None, use_cache=True, **{keyword: cache}))
        start += part.shape[1]
    return torch.cat(outputs, dim=1)


def _stream(config, embeddings, rotary, load_layer, prompt):
    """Evaluate layer by layer. The two arms share weights and no mutable cache state."""
    if config._attn_implementation != "sdpa":
        raise ValueError("unpadded causal replay requires SDPA")
    source = DynamicCache(config=config)
    packed = RotatedKVCache(config, CONFIG, PAGE_SIZE)
    dense_x, packed_x = embeddings, embeddings.clone()
    device = embeddings.device.type
    started = time.monotonic()
    for idx in range(config.num_hidden_layers):
        layer = load_layer(idx)
        dense_x = _forward(layer, rotary, dense_x, source, prompt)
        route = (_packed_attention_route([layer.self_attn], packed)
                 if hasattr(layer, "self_attn") else nullcontext())
        with route:
            packed_x = _forward(layer, rotary, packed_x, packed, prompt)
        del layer
        if not torch.equal(dense_x[:, :prompt], packed_x[:, :prompt]):
            raise RuntimeError(f"prefill drift at layer {idx}")
        if not (dense_x.isfinite().all() and packed_x.isfinite().all()):
            raise RuntimeError(f"nonfinite activations at layer {idx}")
        if (idx + 1) % 4 == 0:
            print(f"Layer {idx+1}/{config.num_hidden_layers} ({time.monotonic()-started:.1f}s)",
                  file=sys.stderr, flush=True)
    for idx, layer in enumerate(packed.layers):
        if isinstance(layer, RotatedKVLayer) and (
                layer.get_seq_length() != embeddings.shape[1]
                or source.layers[idx].get_seq_length() != embeddings.shape[1]):
            raise RuntimeError(f"cache coverage mismatch at layer {idx}")
    baseline = cache_storage_bytes(source, require_device=device)
    candidate = cache_storage_bytes(packed, require_device=device)
    if (baseline["non_kv"] <= 0 or baseline["non_kv"] != candidate["non_kv"]
            or candidate["codes"] <= 0 or candidate["total"] >= baseline["total"]):
        raise RuntimeError("unexpected hybrid cache storage")
    storage = {"dense": baseline, "packed": candidate,
               "kv_ratio": baseline["kv"] / candidate["kv"],
               "total_ratio": baseline["total"] / candidate["total"]}
    return torch.cat((dense_x[:, prompt:], packed_x[:, prompt:])), storage


def _metrics(logits):
    if not logits.isfinite().all():
        raise RuntimeError("nonfinite final logits")
    teacher, candidate = logits.cpu().double().log_softmax(-1)
    divergences = (teacher.exp() * (teacher - candidate)).sum(-1)
    a, b = teacher.argmax(-1), candidate.argmax(-1)
    return {"mean_teacher_kl": float(divergences.mean()),
            "top1_agreement": float((a == b).double().mean()),
            "per_query_kl": divergences.tolist(),
            "dense_top1": a.tolist(), "packed_top1": b.tolist()}


@torch.inference_mode()
def replay(root, checkpoint, device, expected_manifest_sha256=MANIFEST):
    ids, data = _calibration(root)
    if data["token_ids_sha256"] != TOKEN_DIGEST:
        raise ValueError("expected the same frozen calibration tokens as the layer-3 probe")
    check = _check_device(device)
    print(f"Device check passed on {device}", file=sys.stderr, flush=True)
    with Bank({"w4": checkpoint}, expected={"w4": expected_manifest_sha256}) as bank:
        manifest = bank.manifests["w4"]
        sources = json.dumps(manifest["deployment"]["sources"], sort_keys=True, separators=(",", ":"))
        if (hashlib.sha256(sources.encode()).hexdigest() != RECIPE
                or manifest["base_model_revision"] != REVISION
                or manifest["tied_vocabulary"]["config"]["bits"] != 6
                or manifest["tied_vocabulary"]["projection_mode"] != "dense_equivalent"):
            raise ValueError("expected the w8mixed_1_step0 matrix allocation and W6 vocabulary")
        cfg = json.loads((checkpoint / "config.json").read_text())["text_config"]
        config = qwen.Qwen3_5TextConfig.from_dict(cfg)
        config._attn_implementation = "sdpa"
        if (config.layer_types != (["linear_attention"] * 3 + ["full_attention"]) * 8
                or not config.tie_word_embeddings):
            raise ValueError("expected the 32-layer tied Qwen3.5-4B text backbone")
        owner = _vocabulary(bank)
        hidden, storage = _stream(
            config, owner.lookup(ids).to(device), qwen.Qwen3_5TextRotaryEmbedding(config).to(device),
            lambda idx: _layer(bank, config, idx, device), PROMPT)
        norm = qwen.Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.weight = torch.nn.Parameter(
            bank.dense("model.language_model.norm.weight").to(device), requires_grad=False)
        normalized = norm(hidden)
        # Reconstruct each FP16 vocabulary chunk once for both arms.
        logits = torch.cat([F.linear(normalized, table.to(device)).cpu()
                            for _, table in owner.reconstructed_chunks()], dim=-1)
        if tuple(logits.shape) != (2, DECODE, config.vocab_size):
            raise RuntimeError("incomplete final projection")
        return {
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": device, "device_check": check, "checkpoint_manifest_sha256": expected_manifest_sha256,
            "model": bank.manifests["w4"]["base_model"], "checkpoint": "w8mixed_1_step0",
            "input": data, "prompt_tokens": PROMPT, "fixed_decode_tokens": DECODE,
            "layers": 32, "full_attention": 8, "recurrent": 24, "prefill_identical": True,
            "baseline": "same mixed FP16 execution with dense FP16 KV and native SDPA",
            "candidate": "Gaussian K4/V4, group 64, FP16 scales, four sinks, 32 recent",
            "rotation_block": CONFIG.rotation_block, "seed": CONFIG.seed, "page_size": PAGE_SIZE,
            "measurement": "retained cache tensor storage only, excluding weights and temporaries",
            "cache_bytes": storage, "logits": _metrics(logits),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--expected-manifest-sha256", default=MANIFEST,
                        help="Pin a regenerated equivalent mixed checkpoint by its new manifest digest")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    result = replay(args.root, args.checkpoint, args.device, args.expected_manifest_sha256)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
