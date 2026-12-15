"""Run one official Qwen4 MoE decoder block with an external expert callback.

Each call is one unpadded document, with no cache. Only the requested PLE
n-gram rows need to be materialised. The original hash, convolution, indexed
attention and hyper-connections all run in the Transformers implementation.
"""

from __future__ import annotations

import torch
from torch import nn

_PLE = "ple.ple_embedding."


def _config(config, layer_idx):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextConfig

    cfg = Qwen4MoeTextConfig(**config)
    if not 0 <= layer_idx < cfg.num_hidden_layers:
        raise ValueError("Invalid decoder layer index")
    cfg._attn_implementation = "eager"
    return cfg


def _ids(ids, cfg, device):
    ids = torch.as_tensor(ids, device=device)
    if ids.ndim != 1 or not ids.numel() or ids.dtype != torch.long:
        raise ValueError("Expected non-empty one-dimensional int64 token IDs")
    if ids.min() < 0 or ids.max() >= cfg.vocab_size:
        raise ValueError("Token ID outside the vocabulary")
    return ids.unsqueeze(0)


@torch.inference_mode()
def ple_rows(config, layer_idx, state, documents):
    """Return unique sorted global PLE row IDs for separate token sequences.

    Only the three int64 buffers under ple.ple_embedding. are needed here.
    Concatenate the embedding shards in numeric order when addressing rows.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

    cfg = _config(config, layer_idx)
    if layer_idx + 1 not in cfg.ple_layer_ids:
        return torch.empty(0, dtype=torch.long)
    index = cfg.ple_layer_ids.index(layer_idx + 1)
    with torch.device("meta"):
        embedding = Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, layer_idx, index)
    # The original hash forward returns row IDs if the final lookup is identity.
    embedding.ngram_embedding = nn.Identity()
    embedding.ngram_embedding.register_buffer("weight", torch.empty(0), persistent=False)
    buffers = {name: state[_PLE + name] for name in embedding.state_dict()}
    if any(t.dtype != torch.long or t.device.type != "cpu" for t in buffers.values()):
        raise ValueError("Expected CPU int64 PLE buffers")
    embedding.load_state_dict(buffers, strict=True, assign=True)
    rows = [embedding(_ids(ids, cfg, "cpu"), cache=None).flatten() for ids in documents]
    if not rows:
        raise ValueError("No documents for PLE")
    return torch.cat(rows).unique(sorted=True)


class _SparseRows(nn.Module):
    """Compact lookup with explicit rejection of missing global rows."""

    def __init__(self, rows, weights, shape):
        super().__init__()
        if rows.dtype != torch.long or rows.ndim != 1 or not rows.numel():
            raise ValueError("Expected a non-empty vector of PLE row IDs")
        if rows[0] < 0 or rows[-1] >= shape[0] or (rows[1:] <= rows[:-1]).any():
            raise ValueError("PLE rows must be sorted, unique and in range")
        if weights.shape != (rows.numel(), shape[1]) or not weights.is_floating_point():
            raise ValueError("Invalid PLE row weights")
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("weight", weights, persistent=False)

    def forward(self, ids):
        positions = torch.searchsorted(self.rows, ids.contiguous()).clamp_max(len(self.rows) - 1)
        if not torch.equal(self.rows[positions], ids):
            raise ValueError("Missing PLE row for this document")
        return self.weight[positions]


@torch.inference_mode()
def _load_layer(cfg, layer_idx, state, device):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(cfg, layer_idx)
    layer.mlp = nn.Identity()
    if layer.ple is not None and "ple_row_ids" in state:
        state = dict(state)
        embedding = layer.ple.ple_embedding
        embedding.ngram_embedding = _SparseRows(
            state.pop("ple_row_ids"),
            state.pop("ple_row_weights"),
            embedding.ngram_embedding.weight.shape,
        )
    for name, value in layer.named_buffers():
        if value.dtype == torch.long and name in state and state[name].dtype != torch.long:
            raise ValueError(f"Expected int64 buffer {name}")
    layer.load_state_dict(state, strict=True, assign=True)
    return layer.to(device=device, dtype=torch.float32).eval()


def make_layer(config, layer_idx, state, device="cuda"):
    """Create layer(hidden, ids, mlp) using relative, non-mlp checkpoint keys.

    hidden is [tokens, hc_count * hidden_size], starting from repeated input
    embeddings. mlp takes [tokens, hidden_size] FP32 and returns the same shape.
    Supply ple_row_ids and ple_row_weights for a sparse PLE layer.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRotaryEmbedding,
        create_compression_mask,
        create_recurrent_attention_mask,
    )

    cfg = _config(config, layer_idx)
    layer = _load_layer(cfg, layer_idx, state, device)
    rotary = Qwen4MoeTextRotaryEmbedding(cfg).to(device)

    @torch.inference_mode()
    def run(hidden, ids, mlp):
        tokens = _ids(ids, cfg, device)
        if hidden.shape != (tokens.shape[1], cfg.hidden_size * cfg.hc_count):
            raise ValueError("Expected one document with all hyper-connection streams")
        hidden = hidden.to(device=device, dtype=torch.float32)[None]
        positions = torch.arange(tokens.shape[1], device=device).view(1, 1, -1).expand(3, 1, -1)
        masks = {"config": cfg, "inputs_embeds": hidden, "attention_mask": None, "cache": None}

        def apply_mlp(_, args, output):
            result = mlp(output[0])
            if result.shape != output.shape[1:] or result.device != output.device:
                raise ValueError("MLP callback must preserve token shape and device")
            return result.float().unsqueeze(0)

        handle = layer.mlp.register_forward_hook(apply_mlp)
        try:
            return layer(
                hidden,
                position_embeddings=rotary(hidden, positions),
                attention_mask=create_compression_mask(**masks),
                conv_mask=create_recurrent_attention_mask(**masks),
                cache=None,
                ple_input_ids=tokens,
            )[0]
        finally:
            handle.remove()

    return run
