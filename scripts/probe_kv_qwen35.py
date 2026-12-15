"""One verified W4/V6 checkpoint prefix for the optional real KV probe."""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from rotquant.kv_cache import KVQuantConfig
from rotquant.kv_runtime import RotatedKVLayer, cache_storage_bytes
from rotquant.vocabulary import PackedVocabulary, VocabularyConfig
from scripts.qwen35_mixed_budget import REVISION, Bank, checkpoint_paths, digest
from scripts.qwen35_mixed_eval import RotatedLinear, prepare_layer

FROZEN = "ternary_research_v1/fdebcb3d309c34fb-s0/stages/freeze/attempt-001/data.json"
PROMPT, DECODE = 4096, 4


def _calibration(root):
    rows = json.loads((root / FROZEN).read_text())["documents"]["calibration"][:9]
    if len(rows) != 9 or any(len(row["input_ids"]) != 512 for row in rows):
        raise ValueError("expected nine frozen 512-token calibration windows")
    tokens = [token for row in rows for token in row["input_ids"]][:PROMPT + DECODE]
    payload = json.dumps(tokens, separators=(",", ":")).encode()
    return torch.tensor([tokens]), {
        "split": "calibration", "stitched": True, "rows": [row["source_row"] for row in rows],
        "token_ids_sha256": hashlib.sha256(payload).hexdigest(),
    }


def _vocabulary(bank):
    spec = bank.manifests["w4"]["tied_vocabulary"]
    owner = PackedVocabulary(list(bank.vocabulary()), VocabularyConfig(**spec["config"]),
                             spec["shape"], torch.float16, spec["source_digest"])
    owner.rotation.signs = bank.dense(spec["head"] + ".owner.rotation.signs")
    return owner


def _layer(bank, config, index, device="cpu"):
    prefix = f"model.language_model.layers.{index}."
    operators = {name.removeprefix(prefix): RotatedLinear(*bank.matrix("w4", name), device)
                 for name in bank.specs["w4"] if name.startswith(prefix)}
    return prepare_layer(config, index, bank.dense, operators, device)


def _prefix(bank, config, rotary, tokens):
    """Bound recurrent temporary storage while carrying the native state across chunks."""
    hidden = _vocabulary(bank).lookup(tokens)
    state = DynamicCache(config=config)
    for index in range(3):
        layer = _layer(bank, config, index)
        key = "cache" if "cache" in inspect.signature(layer.forward).parameters else "past_key_values"
        for start in range(0, hidden.shape[1], 256):
            block = hidden[:, start:start + 256]
            positions = torch.arange(start, start + block.shape[1])[None]
            embeddings = rotary(block, positions[None].expand(3, -1, -1))
            block.copy_(layer(block, position_ids=positions, position_embeddings=embeddings,
                              attention_mask=None, use_cache=True, **{key: state}))
        if not hidden.isfinite().all():
            raise RuntimeError(f"nonfinite output in recurrent layer {index}")
        del layer
        print(f"Computed recurrent layer {index}", file=sys.stderr, flush=True)
    return hidden, cache_storage_bytes(SimpleNamespace(layers=state.layers[:3]))["non_kv"]


def _project(layer, rotary, hidden, decode):
    """Qwen3.5 post-RoPE Q/K and raw V. Only the last queries are needed."""
    x = layer.input_layernorm(hidden)
    attn = layer.self_attn
    dim = attn.head_dim
    q, gate = attn.q_proj(x[:, -decode:]).view(1, decode, -1, 2 * dim).chunk(2, -1)
    q = attn.q_norm(q).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(x).view(1, x.shape[1], -1, dim)).transpose(1, 2)
    v = attn.v_proj(x).view(1, x.shape[1], -1, dim).transpose(1, 2)
    pos = torch.arange(x.shape[1]).view(1, 1, -1).expand(3, -1, -1)
    cos, sin = rotary(x, pos)
    # K spans the full context, while Q has only the suffix positions.
    _, k = qwen.apply_rotary_pos_emb(k, k, cos, sin)
    q, _ = qwen.apply_rotary_pos_emb(q, q, cos[:, -decode:], sin[:, -decode:])
    return q, k, v, gate.reshape(1, decode, -1).sigmoid()


def _error(actual, expected):
    x, y = actual.float().flatten(1), expected.float().flatten(1)
    if not x.isfinite().all() or not y.isfinite().all() or y.square().sum() == 0:
        raise ValueError("invalid real attention comparison")
    return {"relative_mse": float((x-y).square().sum() / y.square().sum()),
            "cosine": float(F.cosine_similarity(x, y).mean())}


def _compare(layer, projected, page_size):
    queries, keys, values, gate = projected
    attn = layer.self_attn
    prompt = keys.shape[2] - queries.shape[2]
    dense = DynamicLayer()
    dense.update(keys[:, :, :prompt], values[:, :, :prompt])
    teacher = []
    for step, q in enumerate(queries.split(1, 2), prompt):
        k, v = dense.update(keys[:, :, step:step + 1], values[:, :, step:step + 1])
        out, _ = qwen.ALL_ATTENTION_FUNCTIONS["sdpa"](attn, q, k, v, None, scaling=attn.scaling)
        teacher.append(out.flatten(2))
    expected = torch.cat(teacher, dim=1)
    expected_output = attn.o_proj(expected * gate)
    baseline = cache_storage_bytes(SimpleNamespace(layers=[dense]))
    measurements = []
    for kb, vb in ((8, 8), (4, 4), (4, 3), (3, 4), (3, 3)):
        config = KVQuantConfig(key_bits=kb, value_bits=vb, sink_tokens=4, recent_window=32,
                               seed=2 * attn.layer_idx)
        packed = RotatedKVLayer(config, page_size)
        packed.update(keys[:, :, :prompt], values[:, :, :prompt])
        candidate = []
        for step, q in enumerate(queries.split(1, 2), prompt):
            packed.update(keys[:, :, step:step + 1], values[:, :, step:step + 1])
            candidate.append(packed.attend(q, attn.scaling).transpose(1, 2).flatten(2))
        actual = torch.cat(candidate, dim=1)
        storage = cache_storage_bytes(SimpleNamespace(layers=[packed]))
        measurements.append({
            "key_bits": kb, "value_bits": vb, "storage_bytes": storage,
            "dense_over_packed": baseline["kv"] / storage["kv"],
            "attention": _error(actual, expected),
            "after_gate_and_o_proj": _error(attn.o_proj(actual * gate), expected_output),
        })
    return {"dense_storage_bytes": baseline, "measurements": measurements}


@torch.inference_mode()
def real_layer(root, page_size):
    """Read local frozen inputs only. No model hub, dataset calls or generation."""
    torch.set_num_threads(2)
    tokens, source = _calibration(root)
    path = checkpoint_paths(root)["w4"]
    with Bank({"w4": path}) as bank:
        manifest = bank.manifests["w4"]
        if (manifest["base_model_revision"] != REVISION or manifest["torch_dtype"] != "float16"
                or manifest["tied_vocabulary"]["config"]["bits"] != 6
                or any(m["qweight"]["packed"]["bits"] != 4 for m in bank.specs["w4"].values())):
            raise ValueError("expected the retained Qwen3.5-4B W4/V6 checkpoint")
        config = qwen.Qwen3_5TextConfig.from_dict(json.loads((path / "config.json").read_text())["text_config"])
        config._attn_implementation = "sdpa"
        if config.layer_types[:4] != ["linear_attention"] * 3 + ["full_attention"]:
            raise ValueError("unexpected first full-attention position")
        rotary = qwen.Qwen3_5TextRotaryEmbedding(config)
        hidden, recurrent_bytes = _prefix(bank, config, rotary, tokens)
        layer = _layer(bank, config, 3)
        comparison = _compare(layer, _project(layer, rotary, hidden, DECODE), page_size)
        return {
            "model": manifest["base_model"], "revision": REVISION,
            "checkpoint_manifest_sha256": digest(path / "rotquant_config.json"),
            "weights": "W4/V6", "input": source, "full_attention_layer": 3,
            "recurrent_layers": [0, 1, 2], "recurrent_chunk_tokens": 256,
            "recurrent_storage_bytes_separate": recurrent_bytes,
            "prompt_tokens": PROMPT, "decode_tokens": DECODE, "page_size": page_size,
            "sink_tokens": 4, "recent_window": 32, "group_size": 64, "scale_bits": 16,
            "codebook": "gaussian", "rotation_block": 128, "layer_rotation_seed": 6,
            "baseline": "same W4/V6 projections with FP16 KV and SDPA",
            **comparison,
        }
