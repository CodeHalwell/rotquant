"""Batched prompt ingestion for the Glimmer mixed Metal path."""

import torch
from torch.nn import functional as F

from scripts import glimmer_study as gl


def expand(gpu, p):
    if hasattr(gpu, "expand"):
        return gpu.expand(p)
    w = torch.empty((p.codes.numel() * 8 // p.width, p.width), dtype=torch.float32, device="mps")
    gpu.lib.gl_expand(p.codes, p.coeff, w, threads=p.codes.numel(), group_size=128)
    return w


def layer(x, i, kv, norm, linear, *, ffn_chunk=None, store=None):
    y = gl.norm(x, norm("attn_norm"))

    def head(role):
        v = linear("attn_" + role, y).unflatten(-1, (-1, 128))
        if role != "v":
            v = gl.norm(v, norm("attn_" + role + "_norm"))
            if i % 4 != 3:
                v = gl.rope(v)
        return v

    q, k, v = map(head, ("q", "k", "v"))
    if store is None:
        kv[: x.shape[1]].copy_(torch.cat([k, v], dim=2)[0])
    else:
        store(i, torch.cat([k, v], dim=2)[0])
    a = (
        F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2).repeat_interleave(16, 1),
            v.transpose(1, 2).repeat_interleave(16, 1),
            is_causal=True,
        )
        .transpose(1, 2)
        .flatten(-2)
    )
    gate = linear("attn_gate", y).sigmoid()
    x = x + gl.norm(linear("attn_output", a * gate), norm("post_attention_norm"), 1e-8)
    y = gl.norm(x, norm("ffn_norm"))

    def ffn(part):
        h = F.silu(linear("ffn_gate", part)) * linear("ffn_up", part)
        return linear("ffn_down", h)

    # Only the feed-forward part is position-independent. Attention keeps
    # the complete causal prefix and the same rotary positions and KV writes.
    if ffn_chunk and y.shape[1] > ffn_chunk:
        z = torch.cat([ffn(part) for part in y.split(ffn_chunk, dim=1)], dim=1)
    else:
        z = ffn(y)
    return x + gl.norm(z, norm("post_ffw_norm"), 1e-8)


def prefill(session, state, ids, *, tiles=None, ffn_chunk=None):
    if not ids or len(ids) > state.kv[0].size(0) or any(not 0 <= t < 202048 for t in ids):
        raise ValueError("Bad prefill positions")
    x = gl.norm(torch.stack([session.embed(t) for t in ids])[None])
    for i, kv in enumerate(state.kv):
        prefix = f"blk.{i}."

        def weight(role, prefix=prefix):
            return session.norms[prefix + role + ".weight"]

        def linear(role, y, prefix=prefix):
            p = session.cache[prefix + role + ".weight", 0]
            if tiles is not None:
                return tiles.linear(p, y)
            return F.linear(y, expand(session.gpu, p))

        x = layer(
            x, i, kv, weight, linear, ffn_chunk=ffn_chunk, store=getattr(state, "store", None)
        )
        # Keep only a bounded queue of transient matrices on the GPU.
        if tiles is not None:
            session.gpu.check()
            if session.monitor:
                session.monitor()
        elif i % 4 == 3:
            torch.mps.synchronize()
