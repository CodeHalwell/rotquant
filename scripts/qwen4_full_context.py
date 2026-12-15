"""Full Qwen4 text-model execution with external routed experts and PLE rows.

The official Transformers body owns token history, recurrent state, compressed
attention groups and KV caching. Only its expert and n-gram modules are swapped.
The supplied modules keep their existing device placement and packed storage.
"""

from __future__ import annotations

import torch
from torch import nn

from scripts.qwen4_layer_context import _config

_MIXER = "hyper_connection_mixer."
_HEAD = "lm_head.weight"


class _NGramLookup(nn.Module):
    """Expose a placement hint to the official hash without expanding the table."""

    def __init__(self, lookup, device, dtype, width):
        super().__init__()
        self.lookup = lookup
        self.dtype = dtype
        self.width = width
        self.register_buffer("placement", torch.empty(0, device=device), persistent=False)

    @property
    def weight(self):
        return getattr(self.lookup, "weight", self.placement)

    def forward(self, ids):
        rows = self.lookup(ids)
        if rows.shape != (*ids.shape, self.width):
            raise ValueError("Unexpected n-gram lookup shape")
        return rows.to(dtype=self.dtype)


class _TextLM(nn.Module):
    def __init__(self, text, head):
        super().__init__()
        self.text = text
        self.lm_head = head

    @torch.inference_mode()
    def forward(self, ids, cache=None, use_cache=False):
        """Return all FP32 logits and the same mutable cache for the next call."""
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.numel() or ids.dtype != torch.long:
            raise ValueError("Expected int64 token IDs of shape [1, sequence]")
        ids = ids.to(self.text.embed_tokens.weight.device)
        # Keep source BF16 embeddings intact. Only expand the few active rows.
        features = self.text.embed_tokens(ids).to(self.lm_head.weight.dtype)
        output = self.text(
            inputs_embeds=features,
            ple_input_ids=ids,
            cache=cache,
            use_cache=use_cache or cache is not None,
            return_dict=True,
        )
        return self.lm_head(output.last_hidden_state).float(), output.cache


def _head(cfg, state, device, dtype):
    with torch.device("meta"):
        head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    head.load_state_dict({"weight": state[_HEAD]}, strict=True, assign=True)
    return head.to(device=device, dtype=dtype).eval()


def _skeleton(cfg, state, device, dtype):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextModel,
        Qwen4MoeTextRotaryEmbedding,
    )

    with torch.device("meta"):
        text = Qwen4MoeTextModel(cfg)
    for layer in text.layers:
        layer.mlp = nn.Identity()
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = nn.Identity()
    # The rotary frequencies are non-persistent. Rebuild them in FP32 after
    # moving the checkpoint so no meta tensors or rounded frequencies survive.
    text.rotary_emb = nn.Identity()
    for key, value in text.named_buffers():
        if value.dtype == torch.long and key in state and state[key].dtype != torch.long:
            raise ValueError(f"Expected int64 buffer {key}")
    body = {key: tensor for key, tensor in state.items() if key != _HEAD}
    text.load_state_dict(body, strict=True, assign=True)
    embedding = text.embed_tokens
    text.embed_tokens = nn.Identity()
    text.to(device=device, dtype=dtype)
    text.embed_tokens = embedding.to(device=device)
    text.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    return text


@torch.inference_mode()
def build(config, state, branches, ngram, device="cuda", dtype=torch.float32):
    """Build a text LM from relative keys plus lm_head.weight.

    Omit all layers.*.mlp.* and split n-gram weights. Supply one module per
    decoder layer, each preserving [1, tokens, hidden_size], and a single
    lookup mapping global row IDs to vectors with one extra trailing dimension.
    """
    cfg = _config(config, 0)
    if len(branches) != cfg.num_hidden_layers or not all(
        isinstance(b, nn.Module) for b in branches
    ):
        raise ValueError("Expected one MLP module per decoder layer")
    if len(cfg.ple_layer_ids) > 1 or (cfg.ple_layer_ids and not callable(ngram)):
        raise ValueError("Expected a single PLE lookup for Qwen4")
    text = _skeleton(cfg, state, device, dtype)
    head = _head(cfg, state, device, dtype)
    for layer, branch in zip(text.layers, branches, strict=True):
        layer.mlp = branch
        if layer.ple is not None:
            embedding = layer.ple.ple_embedding
            width = cfg.ple_embed_dim // embedding.ngram_heads
            embedding.ngram_embedding = _NGramLookup(ngram, device, dtype, width)
    return _TextLM(text, head).eval()


@torch.inference_mode()
def finish(config, state, hidden, device="cuda"):
    """Collapse one final [tokens, hc_count * hidden_size] document to FP32 logits.

    Qwen4's last normalization is the mixer's grouped hc_norm. The output
    projects directly to vocabulary logits, matching Qwen4MoeForCausalLM.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    cfg = _config(config, 0)
    if hidden.ndim != 2 or not hidden.numel() or hidden.shape[1] != cfg.hc_count * cfg.hidden_size:
        raise ValueError("Expected all final hyper-connection streams of one document")
    with torch.device("meta"):
        mixer = Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    weights = {k.removeprefix(_MIXER): v for k, v in state.items() if k.startswith(_MIXER)}
    mixer.load_state_dict(weights, strict=True, assign=True)
    mixer.to(device=device, dtype=torch.float32).eval()
    head = _head(cfg, state, device, torch.float32)
    return head(mixer(hidden.to(device=device, dtype=torch.float32)[None]))[0]
