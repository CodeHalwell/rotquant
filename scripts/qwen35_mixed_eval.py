"""Score frozen Qwen3.5 text in bounded memory, with a single decoder layer resident."""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

from rotquant.rotate import RandomizedHadamard


class RotatedLinear(nn.Module):
    """Evaluation-only FP16 cache of one packed operator, in the saved basis."""

    def __init__(self, quantized, signs, device):
        super().__init__()
        self.rotation = RandomizedHadamard(quantized.in_features, block=128, seed=0)
        self.rotation.signs = signs.to(device)
        self.register_buffer('weight', quantized.dequantize().half().to(device))

    def forward(self, x):
        return F.linear(self.rotation.rotate_activation(x), self.weight)


def packed_vocabulary(bank):
    if hasattr(bank, "vocabulary_table"):
        return bank.vocabulary_table()
    spec = bank.manifests['w4']['tied_vocabulary']
    table = torch.empty(spec['shape'], dtype=torch.float16)
    rotation = RandomizedHadamard(table.shape[1], block=spec['config']['block'], seed=0)
    rotation.signs = bank.dense(spec['head'] + '.owner.rotation.signs')
    offset = 0
    for chunk in bank.vocabulary():
        table[offset:offset + chunk.out_features] = rotation.inverse_activation(chunk.dequantize())
        offset += chunk.out_features
    if offset != len(table):
        raise ValueError('vocabulary row count mismatch')
    return table


def prepare_layer(config, index, fetch, operators, device):
    with torch.device('meta'):
        layer = Qwen3_5DecoderLayer(config, index)
    prefix = f'model.language_model.layers.{index}.'
    state = {}
    for key in layer.state_dict():
        if key.removesuffix('.weight') not in operators:
            state[key] = fetch(prefix + key).to(device)
    missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
    if unexpected or set(missing) != {k + '.weight' for k in operators}:
        raise ValueError('packed projection coverage differs from layer topology')
    for key, operator in operators.items():
        parent, attr = key.rsplit('.', 1)
        setattr(layer.get_submodule(parent), attr, operator)
    return layer.eval()


def forward_layer(layer, rotary, hidden, batch):
    # Each row is a full, unpadded document starting at position zero.
    # SDPA uses the model's causal flag. GDN receives no padding mask.
    output = []
    for x in hidden.split(batch):
        positions = torch.arange(x.shape[1], device=x.device).expand(len(x), -1)
        embeddings = rotary(x, positions.unsqueeze(0).expand(3, -1, -1))
        output.append(layer(x, position_ids=positions, position_embeddings=embeddings,
                            attention_mask=None, use_cache=False))
    return torch.cat(output, dim=0)


def nll_per_document(hidden, ids, head, chunk=128):
    """Use every next-token target, including the last one. Do not join documents."""
    if ids.shape != hidden.shape[:2] or ids.shape[1] < 2 or chunk < 1:
        raise ValueError('expected at least two tokens per aligned document')
    x, y = hidden[:, :-1].flatten(0, 1), ids[:, 1:].flatten()
    losses = []
    for offset in range(0, y.numel(), chunk):
        logits = F.linear(x[offset:offset+chunk], head)
        losses.append(F.cross_entropy(logits.float(), y[offset:offset+chunk], reduction='none').cpu())
    scores = torch.cat(losses).double().view(len(ids), -1)
    if not scores.isfinite().all():
        raise ValueError('non-finite per-token NLL')
    return scores.mean(1).tolist()


def summarise(docs, losses):
    if len(docs) != len(losses) or not losses:
        raise ValueError('incomplete evaluation')
    counts = [len(d['input_ids']) - 1 for d in docs]
    if min(counts) < 1 or not all(math.isfinite(x) and x >= 0 for x in losses):
        raise ValueError('invalid evaluation rows')
    nll = math.fsum(n * x for n, x in zip(counts, losses, strict=True)) / sum(counts)
    return {'tokens': sum(counts), 'ppl': math.exp(nll), 'nll': nll, 'document_nll': losses,
            'source_rows': [d['source_row'] for d in docs]}


@torch.inference_mode()
def evaluate(config, parts, *, device, bank=None, recipes=None, source=None, max_batch_tokens=1024):
    """Reuse dequantisation within a layer only. No cached logits or KV reuse across arms."""
    recipes = recipes or {}
    if 'fp16' in recipes or (not recipes and source is None):
        raise ValueError('invalid evaluation arms')
    if config._attn_implementation != 'sdpa':
        raise ValueError('unpadded causal SDPA is required')
    if not config.tie_word_embeddings or not parts or max_batch_tokens < 1:
        raise ValueError('expected tied vocabulary, positive batch size and nonempty splits')
    start = time.monotonic()
    ids = {k: torch.tensor([d['input_ids'] for d in docs]) for k, docs in parts.items()}
    for x in ids.values():
        if (x.dtype != torch.long or x.ndim != 2 or x.shape[1] < 2
                or x.min() < 0 or x.max() >= config.vocab_size):
            raise ValueError('invalid document token IDs')
    hidden = {}
    if source is not None:
        original = source.get_tensor('model.language_model.embed_tokens.weight')
        if original.dtype != torch.float16 or original.shape != (config.vocab_size, config.hidden_size):
            raise ValueError('expected the original FP16 embedding table')
        hidden['fp16'] = {k: original[x].to(device) for k, x in ids.items()}
    if recipes:
        table = packed_vocabulary(bank)
        initial = {k: table[x].to(device) for k, x in ids.items()}
        for name, recipe in recipes.items():
            if set(recipe) != set(bank.specs['w4']):
                raise ValueError('incomplete recipe')
            hidden[name] = dict(initial)
    rotary = Qwen3_5TextRotaryEmbedding(config).to(device)
    for index in range(config.num_hidden_layers):
        cache = {}
        prefix = f'model.language_model.layers.{index}.'
        for label, groups in hidden.items():
            operators = {}
            for key, donor in recipes.get(label, {}).items():
                if not key.startswith(prefix):
                    continue
                if (key, donor) not in cache:
                    if hasattr(bank, "operator"):
                        cache[key, donor] = bank.operator(donor, key, device)
                    else:
                        cache[key, donor] = RotatedLinear(*bank.matrix(donor, key), device)
                operators[key.removeprefix(prefix)] = cache[key, donor]
            fetch = source.get_tensor if label == 'fp16' else bank.dense
            layer = prepare_layer(config, index, fetch, operators, device)
            for part, x in groups.items():
                groups[part] = forward_layer(layer, rotary, x, max(1, max_batch_tokens // x.shape[1]))
            del layer, operators
        del cache
        if (index + 1) % 4 == 0:
            if device == 'mps':
                torch.mps.synchronize()
            print(f"layer {index+1} / {config.num_hidden_layers} ({time.monotonic()-start:.1f}s)", flush=True)
    scores = {}
    for label, groups in hidden.items():
        fetch = source.get_tensor if label == 'fp16' else bank.dense
        norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.weight = nn.Parameter(fetch('model.language_model.norm.weight').to(device), requires_grad=False)
        head = (original if label == 'fp16' else table).to(device)
        scores[label] = {}
        for part, x in groups.items():
            losses = nll_per_document(norm(x), ids[part].to(device), head)
            scores[label][part] = summarise(parts[part], losses)
            print(label, part, scores[label][part]['ppl'], flush=True)
        del head
    return scores
