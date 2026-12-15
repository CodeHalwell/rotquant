"""Load the verified mixed GPTQ checkpoint or freshly pack the pinned FP16 teacher.

The fresh RMS fit exercises the same shapes, bit assignment, rotations and
scale storage. Its outputs must never be attributed to the earlier GPTQ fit.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

from rotquant.linear import QuantLinear
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard
from rotquant.vocabulary import (
    PackedEmbedding,
    PackedOutputHead,
    PackedVocabulary,
    VocabularyConfig,
    tensor_digest,
)
from scripts.native_hashing import digest
from scripts.probe_kv_mixed import MANIFEST, RECIPE
from scripts.probe_kv_qwen35 import _vocabulary
from scripts.qwen35_mixed_budget import Bank
from scripts.qwen35_mixed_eval import prepare_layer
from scripts.replay_qwen35_fp16 import CONFIG_HASH, SOURCE_HASH

PREFIX = "model.language_model."
PLAN = Path(__file__).resolve().parents[1] / "research/results/qwen35_mixed_2750_2026_12_12.json"


def verify_recipe(recipe):
    data = json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != RECIPE:
        raise ValueError("unexpected allocation for the 4B speed benchmark")
    return {name: {"w4": 4, "w5": 5, "bits": 3}[v] for name, v in recipe.items()}


def _fresh_vocab(weight, device):
    config = VocabularyConfig(bits=6, chunk_rows=4096)
    rotation = RandomizedHadamard(weight.shape[1], config.block, seed=0, device=device)
    quantizer = Quantizer(QuantConfig(bits=6, group_size=128, scale_bits=16))
    chunks = []
    for rows in weight.split(config.chunk_rows):
        rotated = rotation.rotate_weight(rows.to(device=device, dtype=torch.float32))
        chunks.append(quantizer.quantize_weight(rotated))
    return PackedVocabulary(
        chunks,
        config,
        weight.shape,
        weight.dtype,
        tensor_digest(weight),
        projection_mode="dense_equivalent",
    ).to(device)


def _assemble(config, fetch, owner, widths, make_layer, device):
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    model.model.embed_tokens = PackedEmbedding(owner)
    model.lm_head = PackedOutputHead(owner)
    model.model.norm.weight = nn.Parameter(
        fetch(PREFIX + "norm.weight").to(device), requires_grad=False
    )
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config).to(device)
    used = set()
    for idx in range(config.num_hidden_layers):
        prefix = f"{PREFIX}layers.{idx}."
        operators = {}
        for name, bits in widths.items():
            if name.startswith(prefix):
                layer = make_layer(name, bits)
                if layer.qweight.packed.bits != bits:
                    raise ValueError("projection precision changed")
                operators[name[len(prefix) :]] = layer
                used.add(name)
        model.model.layers[idx] = prepare_layer(config, idx, fetch, operators, device)
        if (idx + 1) % 4 == 0:
            print("Packed decoder", idx + 1, "/", config.num_hidden_layers, flush=True)
    if used != set(widths) or any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("incomplete decoder assembly")
    return model.eval()


def _config(path):
    return Qwen3_5TextConfig(**json.loads(path.read_text())["text_config"])


@torch.inference_mode()
def prepare(source, checkpoint, device="cuda"):
    if (source is None) == (checkpoint is None):
        raise ValueError("supply exactly one FP16 source or packed checkpoint")
    if checkpoint is not None:
        with Bank({"w4": checkpoint}, expected={"w4": MANIFEST}) as bank:
            manifest = bank.manifests["w4"]
            widths = verify_recipe(manifest["deployment"]["sources"])
            owner = _vocabulary(bank).to(device)
            owner.projection_mode = manifest["tied_vocabulary"]["projection_mode"]

            def loaded(name, bits):
                weight, signs = bank.matrix("w4", name)
                rotation = RandomizedHadamard(weight.in_features, 128, seed=0)
                rotation.signs = signs
                return QuantLinear(weight, rotation).to(device)

            model = _assemble(
                _config(checkpoint / "config.json"), bank.dense, owner, widths, loaded, device
            )
        identity = {"fit": "retained GPTQ", "manifest": MANIFEST}
    else:
        if (
            digest(source / "config.json") != CONFIG_HASH
            or digest(source / "model.safetensors") != SOURCE_HASH
        ):
            raise ValueError("expected the frozen seed-0 teacher")
        widths = verify_recipe(json.loads(PLAN.read_text())["winner_recipe"])
        quantizers = {
            b: Quantizer(QuantConfig(bits=b, group_size=128, scale_bits=8)) for b in (3, 4, 5)
        }
        with safe_open(source / "model.safetensors", framework="pt") as f:
            fetch = f.get_tensor
            owner = _fresh_vocab(fetch(PREFIX + "embed_tokens.weight"), device)

            def packed(name, bits):
                weight = fetch(name + ".weight").to(device, torch.float32)
                rotation = RandomizedHadamard(weight.shape[1], 128, seed=0, device=device)
                q = quantizers[bits].quantize_weight(rotation.rotate_weight(weight))
                return QuantLinear(q, rotation).to(device)

            model = _assemble(_config(source / "config.json"), fetch, owner, widths, packed, device)
        identity = {"fit": "fresh RMS PTQ, same bit allocation only", "teacher": SOURCE_HASH}
    identity.update(
        recipe=RECIPE,
        counts=dict(Counter(widths.values())),
        head_bits=owner.config.bits,
        head_mode=owner.projection_mode,
        chunk_rows=owner.config.chunk_rows,
        vocabulary_fingerprint=owner.fingerprint,
    )
    return model, identity
