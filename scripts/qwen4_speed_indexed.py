"""Qwen4 one-token indexed attention under the indexer's token budget.

For a dynamic, unpadded batch of one there is no eviction while all complete
groups fit the budget. Keep the indexer's pooled keys and tail current, so
the very next call can use the regular long-context path. Only the fixed
projections and pooling are graphed. KV append and attention retain the true
length, order and reduction shapes of the original eager implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _pool(index, x, cos, sin, counts, tail):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen

    size = index.index_head_dim
    key = index.index_qk_proj(x)[..., index.index_n_heads * size :]
    states = torch.cat((key, cos, sin), -1)
    groups, rest = qwen.prepare_compression_groups(
        states, counts, group_size=index.compress_ratio, tail=tail
    )
    rope = cos.shape[-1]
    keys, gc, gs = groups.split([size, rope, rope], dim=-1)
    pooled = index.k_layernorm(keys.float().mean(dim=2).to(key.dtype))
    keys = qwen.apply_rotary_pos_emb(
        pooled.unsqueeze(2), cos=gc[:, :, 0], sin=gs[:, :, 0], unsqueeze_dim=2
    )
    return keys.squeeze(2), rest


def _project(attn, x, cos, sin, counts, tail):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen

    shape = (1, 1, -1, attn.head_dim)
    q, gate = attn.q_proj(x).view(1, 1, -1, 2 * attn.head_dim).chunk(2, dim=-1)
    query = attn.q_norm(q).transpose(1, 2)
    key = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
    value = attn.v_proj(x).view(shape).transpose(1, 2)
    query, key = qwen.apply_rotary_pos_emb(query, key, cos, sin)
    pooled, rest = _pool(attn.indexer, x, cos, sin, counts, tail)
    return query, key, value, gate.reshape(1, 1, -1), pooled, rest


@dataclass
class _Projection:
    caller: torch.cuda.Stream
    graph: torch.cuda.CUDAGraph
    inputs: tuple
    outputs: tuple

    def replay(self, args):
        for dst, src in zip(self.inputs, args, strict=True):
            dst.copy_(src)
        self.graph.replay()
        return self.outputs


def _capture_static(operation, args):
    """Capture a stateless projection whose outputs stay on the owning stream."""
    device = args[0].device
    with torch.cuda.device(device):
        owner = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        graph = torch.cuda.CUDAGraph()
        inputs = tuple(t.contiguous().clone() for t in args)
        side.wait_stream(owner)
        with torch.cuda.stream(side):
            operation(*inputs)
            side.synchronize()
            graph.capture_begin()
            try:
                outputs = operation(*inputs)
            finally:
                graph.capture_end()
        owner.wait_stream(side)
        for output in outputs:
            output.record_stream(owner)
        return _Projection(owner, graph, inputs, outputs)


def _capture(attn, args):
    return _capture_static(lambda *values: _project(attn, *values), args)


def _within_budget(attn, x, cache, mask):
    """Only DynamicCache with an existing uncompressed request history."""
    from transformers.cache_utils import DynamicCompressedLayer

    if cache is None or cache.offloading or mask is None or mask.ndim != 2:
        return False
    layer = cache.layers[attn.layer_idx]
    if type(layer) is not DynamicCompressedLayer or not layer.is_initialized or layer.record_past:
        return False
    n = layer.keys.shape[-2] + 1
    index = attn.indexer
    return (
        x.shape[:2] == (1, 1)
        and mask.shape == (1, n + 1)
        and index.index_kv_heads == 1
        and index.token_budget % index.compress_ratio == 0
        and n <= index.token_budget
        and cache.get_compression_tail(attn.layer_idx) is not None
    )


def _attention(attn, result, cache, mask):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen

    q, k, v, gate, pooled, tail = result
    # New K/V rows are copied by DynamicLayer.update. update_compressed_states
    # retains the tail object, so it must not alias the reusable graph output.
    k, v = cache.update(k, v, attn.layer_idx, kwargs={})
    cache.update_compressed_states(
        pooled, attn.layer_idx, mask, 1, group_size=attn.indexer.compress_ratio, tail=tail.clone()
    )
    valid = mask[:, 1:] > mask[:, :-1]
    allowed = (valid & valid[:, -1:])[:, None, None, :]
    additive = torch.where(allowed, q.new_zeros(()), torch.finfo(q.dtype).min)
    y, weights = qwen.eager_attention_forward(attn, q, k, v, additive, scaling=attn.scaling)
    return attn.o_proj(y.reshape_as(gate) * torch.sigmoid(gate)), weights


class _Indexed:
    def __init__(self, attn, counts):
        self.attn = attn
        self.eager = attn.forward
        self.counts = counts
        self.projection = None

    def _eligible(self, x, cache, mask):
        return (
            x.is_cuda
            and not self.attn.training
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled()
            and not torch.cuda.is_current_stream_capturing()
            and self.attn.config._attn_implementation == "eager"
            and _within_budget(self.attn, x, cache, mask)
        )

    def _compatible(self, args):
        proj = self.projection
        return proj is None or (
            proj.caller == torch.cuda.current_stream(args[0].device)
            and all(
                a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                for a, b in zip(proj.inputs, args, strict=True)
            )
        )

    def __call__(
        self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs
    ):
        x = hidden_states
        if x.shape[:2] != (1, 1):
            self.counts["prefill"] += 1
        elif not kwargs and self._eligible(x, cache, attention_mask):
            args = (
                x,
                *position_embeddings,
                attention_mask[:, -2:],
                cache.get_compression_tail(self.attn.layer_idx),
            )
            if self._compatible(args):
                return self._run(args, cache, attention_mask)
            self.counts["fallbacks"] += 1
        else:
            self.counts["fallbacks"] += 1
        return self.eager(
            x, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
        )

    @torch.inference_mode()
    def _run(self, args, cache, mask):
        if self.projection is None:
            self.projection = _capture(self.attn, args)
            self.counts["captures"] += 1
        output = self.projection.replay(args)
        self.counts["replays"] += 1
        return _attention(self.attn, output, cache, mask)


def install(model):
    """Patch the eager unpadded Qwen4 text driver for a frozen inference run."""
    modules = [layer.self_attn for layer in model.text.layers if hasattr(layer, "self_attn")]
    if not modules or any(isinstance(m.forward, _Indexed) for m in modules):
        raise ValueError("Expected unwrapped Qwen4 indexed attention")
    counts = {"installed": len(modules), "captures": 0, "replays": 0, "prefill": 0, "fallbacks": 0}
    for module in modules:
        module.forward = _Indexed(module, counts)
    return counts
