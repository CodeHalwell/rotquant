"""Replay unpadded Qwen4 documents with one reference MoE dispatch per batch.

Sequence operations keep the document axis. Only the token-wise router and
experts see a flattened matrix. Use one decoder block at a time.
"""

from __future__ import annotations

import torch

from rotquant.moe_cuda import route, shared
from scripts.optimise_qwen4_prefix import Original
from scripts.qwen4_layer_context import _config, _load_layer
from scripts.qwen4_layer_pack import SHARED


def make_layer(config, index, state, device="cuda", *, observe_linear=None, observe_body=None):
    """Build layer(hidden, ids, mlp) for [batch, tokens, hc_count * hidden_size].

    The optional body observer sees each mixer projection input and, at full
    attention layers, the common Q/K/V input at q_proj and gated o_proj input.
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRotaryEmbedding,
        create_compression_mask,
        create_recurrent_attention_mask,
    )

    cfg = _config(config, index)
    layer = _load_layer(cfg, index, state, device)
    rotary = Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    if observe_linear is not None:
        # QKV and Z receive the same tensor. The output projection consumes
        # the gated recurrent states. Hooks are scoped to this layer instance.
        for name in ("in_proj_qkv", "out_proj"):

            def observe(_, args, key=name):
                observe_linear(key, args[0].detach())

            getattr(layer.linear_attn, name).register_forward_pre_hook(observe)

    if observe_body is not None:
        names = [
            f"{stage}_hyper_connection.input_mix_weight_{direction}"
            for stage in ("attn", "mlp")
            for direction in ("down", "up")
        ]
        # Transformers normalizes full_attention to indexed_attention.
        if hasattr(layer, "self_attn"):
            names.extend(("self_attn.q_proj", "self_attn.o_proj"))
        for name in names:

            def observe_projection(_, args, key=name):
                observe_body(key, args[0].detach())

            layer.get_submodule(name).register_forward_pre_hook(observe_projection)

    @torch.inference_mode()
    def run(hidden, ids, mlp):
        tokens = torch.as_tensor(ids, device=device)
        if tokens.ndim != 2 or not tokens.numel() or tokens.dtype != torch.long:
            raise ValueError("Expected a non-empty batch of int64 token IDs")
        if ((tokens < 0) | (tokens >= cfg.vocab_size)).any():
            raise ValueError("Token ID outside the vocabulary")
        batch, length = tokens.shape
        if hidden.shape != (batch, length, cfg.hidden_size * cfg.hc_count):
            raise ValueError("Expected one set of hyper-connection streams per document")
        hidden = hidden.to(device=device, dtype=torch.float32)
        positions = torch.arange(length, device=device).view(1, 1, -1).expand(3, batch, -1)
        masks = {"config": cfg, "inputs_embeds": hidden, "attention_mask": None, "cache": None}

        def apply_mlp(_, args, output):
            x = output.reshape(batch * length, cfg.hidden_size)
            y = mlp(x)
            if not isinstance(y, torch.Tensor) or y.shape != x.shape or y.device != x.device:
                raise ValueError("MLP callback must preserve flattened token shape and device")
            return y.float().reshape_as(output)

        handle = layer.mlp.register_forward_hook(apply_mlp)
        try:
            return layer(
                hidden,
                position_embeddings=rotary(hidden, positions),
                attention_mask=create_compression_mask(**masks),
                conv_mask=create_recurrent_attention_mask(**masks),
                cache=None,
                ple_input_ids=tokens,
            )
        finally:
            handle.remove()

    return run


class _DeviceOriginal(Original):
    """Reuse the exact expert implementation, also on CPU for parity checks."""

    def __init__(self, mlp, device):
        self.gate_up = mlp["experts.gate_up_proj"].to(device, torch.float32)
        self.down = mlp["experts.down_proj"].to(device, torch.float32)


@torch.inference_mode()
def advance(layer, mlp, docs, hidden, batch_size=8, *, return_scores=False):
    """Return FP32 states and [documents, tokens, 8] CPU routes, optionally with scores."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive document batch size")
    if not len(docs) or len(docs) != len(hidden):
        raise ValueError("Expected a non-empty matching document and hidden-state list")
    if any(
        d.ndim != 1 or not d.numel() or d.dtype != torch.long or d.shape != docs[0].shape
        for d in docs
    ):
        raise ValueError("Expected equal-length unpadded int64 documents")
    device = hidden[0].device
    length = len(docs[0])
    if any(h.ndim != 2 or len(h) != length or h.device != device for h in hidden):
        raise ValueError("Expected matching 2D hidden states on one device")
    router = mlp["gate.weight"].to(device, torch.float32)
    fixed = [mlp[k].to(device, torch.float32) for k in SHARED]
    experts = _DeviceOriginal(mlp, device)
    routes, outputs, checks, weights = [], [], [], []

    def callback(x):
        ids, scores = route(x, router)
        routes.append(ids.reshape(-1, length, 8))
        if return_scores:
            weights.append(scores.reshape(-1, length, 8))
        checks.append(torch.isfinite(scores).all())
        return experts(x, ids, scores) + shared(x, fixed)

    for start in range(0, len(docs), batch_size):
        group = slice(start, start + batch_size)
        batch = torch.stack(hidden[group])
        prior = len(routes)
        result = layer(batch, torch.stack(docs[group]), callback)
        if len(routes) != prior + 1 or len(routes[-1]) != len(batch) or result.shape != batch.shape:
            raise RuntimeError("Expected one full router callback and result per batch")
        checks.append(torch.isfinite(result).all())
        outputs.extend(result.unbind(0))
    if not torch.stack(checks).all():
        raise RuntimeError("Non-finite block output")
    result = (outputs, torch.cat(routes).cpu())
    return (*result, torch.cat(weights).cpu()) if return_scores else result
