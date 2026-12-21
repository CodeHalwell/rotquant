"""Layer-streamed, teacher-forced forwards for pinned Flint and Inkling GGUFs.

Inputs are independent, unpadded windows [batch, time, hidden]. The driver
owns expert weights and gathers the routed outputs between prepare and finish.
Names follow GGUF, with blk.N. removed and tensor axes reversed by the reader.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _rms(x, weight=None):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    return y if weight is None else y * weight


def _attention(q, k, v, sinks, window=None, rel=None):
    """Grouped-query causal attention with an extra zero-value softmax entry."""
    batch, length, heads, width = q.shape
    groups = heads // k.size(2)
    pos = torch.arange(length, device=q.device)
    distance = pos[:, None] - pos
    masked = distance < 0
    if window is not None:
        masked |= distance >= window
    # Bound temporary logits to ~32 MiB per tensor across models and documents.
    chunk = max(1, (8 << 20) // (length * length * heads))
    out = []
    for start in range(0, batch, chunk):
        s = slice(start, start + chunk)
        keys = k[s].transpose(1, 2).repeat_interleave(groups, dim=1)
        values = v[s].transpose(1, 2).repeat_interleave(groups, dim=1)
        logits = (q[s].transpose(1, 2) @ keys.transpose(-2, -1)) * (width**-0.5)
        if rel is not None:
            coeff, bank = rel
            end = min(length, bank.size(0))
            profiles = F.linear(coeff[s], bank[:end]).transpose(1, 2)
            ix = distance.clamp(0, end - 1).expand_as(logits)
            logits += profiles.gather(-1, ix).masked_fill_(distance >= end, 0)
        logits.masked_fill_(masked, -torch.inf)
        null = sinks.expand(batch, heads, length, 1)[s]
        probs = torch.cat((logits, null), dim=-1).softmax(-1)[..., :-1]
        out.append((probs @ values).transpose(1, 2).flatten(2))
    return torch.cat(out)


def _rope(x):
    """Flint GGUF uses the NeoX split-half layout with default theta 10,000."""
    width = x.size(-1)
    pos = torch.arange(x.size(1), device=x.device, dtype=torch.float32)
    dim = torch.arange(0, width, 2, device=x.device, dtype=torch.float32)
    angles = pos[:, None, None] * (1.0 / (10000.0 ** (dim / width)))
    c, s = angles.cos(), angles.sin()
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


class Flint:
    """RecursiveSI/flint-v1.1, including the two dense leading layers."""

    def __init__(self):
        self.schedule = list(range(49))

    def embed(self, x, g):
        return x

    def prepare(self, state, w, step):
        layer = self.schedule[step]
        window = None if layer in (0, 48) or layer % 4 == 1 else 513
        x = _rms(state, w["attn_norm.weight"])
        width = w["attn_q_norm.weight"].numel()

        def project(name):
            return F.linear(x, w[f"attn_{name}.weight"]).unflatten(-1, (-1, width))

        q = _rms(project("q"), w["attn_q_norm.weight"])
        k = _rms(project("k"), w["attn_k_norm.weight"])
        if window is not None:
            q, k = _rope(q), _rope(k)
        attn = _attention(q, k, project("v"), w["attn_sinks.weight"].view(1, -1, 1, 1), window)
        residual = state + F.linear(attn, w["attn_output.weight"])
        x = _rms(residual, w["ffn_norm.weight"])

        # Dense MLP on layers 0 and 1, unconditional shared MLP elsewhere.
        suffix = "" if layer < 2 else "_shexp"
        gate = F.linear(x, w[f"ffn_gate{suffix}.weight"])
        up = F.linear(x, w[f"ffn_up{suffix}.weight"])
        shared = F.linear(self.activation(gate, up), w[f"ffn_down{suffix}.weight"])
        if layer < 2:
            return (residual, shared), x, None, None
        weights, ids = F.linear(x, w["ffn_gate_inp.weight"]).sigmoid().topk(6, dim=-1)
        return (residual, shared), x, ids, weights / weights.sum(-1, keepdim=True)

    def finish(self, residual_context, expert_output):
        residual, shared = residual_context
        return residual + (shared + expert_output)

    def activation(self, gate, up):
        return F.silu(gate) * up

    def final(self, state, g):
        return _rms(state, g["output_norm.weight"])

    def logits(self, logits):
        return logits


def _conv(x, weight, dynamic=None):
    """Residual causal convolution in the GGUF layout used by llama.cpp.

    Static filters feed ggml_ssm_conv in chronological order. Dynamic K/V
    coefficients are per-head, with index zero for the current token.
    """
    taps = weight.size(1)
    result = x.clone()
    for lag in range(min(taps, x.size(1))):
        history = x[:, : x.size(1) - lag]
        dest = result[:, lag:]
        dest.addcmul_(history, weight[:, taps - 1 - lag])
        if dynamic is not None:
            heads = dynamic.size(2)
            dest.unflatten(-1, (heads, -1)).addcmul_(
                history.unflatten(-1, (heads, -1)), dynamic[:, lag:, :, lag, None]
            )
    return result / math.sqrt((2 if dynamic is not None else 1) * taps + 1)


def _mix(blocks, query):
    """Learned attention over RMS-normalised block outputs at each token."""
    q = query.view(-1, query.size(-1))
    scores = torch.stack([F.linear(x, q) for x in blocks], dim=-1)
    probs = (scores * (q.size(-1) ** -0.5)).softmax(-1)
    # Avoid duplicating all saved hidden states as a large stacked tensor.
    outputs = []
    for p in probs.unbind(-2):
        y = torch.zeros_like(blocks[0])
        for i, x in enumerate(blocks):
            y.addcmul_(x, p[..., i, None])
        outputs.append(y)
    return outputs


def _gate(x, msg, w, name):
    prefix = f"loop_{name}_ctrl_"
    both = torch.cat((_rms(x), _rms(msg)), dim=-1)
    low = F.linear(both, w[prefix + "down.weight"])
    forget = F.linear(low, w[prefix + "forget.weight"]).tanh()
    gain = F.linear(low, w[prefix + "gain.weight"]).tanh()
    return (1 - forget) * x + gain * msg


def _clip(x, limit):
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (limit / (norm + 1e-6)).clamp(max=1.0)


def _inkling_attention(qx, kx, vx, w, full):
    scale = w["attn_q_clip.weight"]
    width = scale.size(-1)
    q = F.linear(qx, w["attn_q.weight"]).unflatten(-1, scale.shape)
    q = _clip(q * scale, math.sqrt(512))
    bias_scale = w["attn_rel_clip.weight"]
    rel = F.linear(qx, w["attn_rel.weight"]).unflatten(-1, bias_scale.shape)
    rel = _clip(rel * bias_scale, 8.0)
    if full and q.size(1) > 8192:
        pos = torch.arange(1, q.size(1) + 1, device=q.device)
        tau = (1 + 0.1 * torch.log((pos / 8192).clamp(min=1)))[:, None, None]
        q, rel = q * tau, rel * tau

    def kv(x, name):
        projected = F.linear(x, w[f"attn_{name}.weight"])
        taps = w[f"attn_{name}_conv.weight"]
        dynamic = None
        if full:
            dyn = F.linear(x, w[f"attn_{name}_conv_proj.weight"])
            dynamic = dyn.unflatten(-1, (-1, taps.size(1)))
        return _conv(projected, taps, dynamic).unflatten(-1, (-1, width))

    k = _clip(kv(kx, "k"), math.sqrt(512))
    v = _rms(kv(vx, "v"))
    sinks = F.linear(qx, w["attn_sink_proj.weight"]).transpose(1, 2).unsqueeze(-1)
    bias = (rel, w["attn_rel_bias.weight"])
    attn = _attention(q, k, v, sinks, None if full else 1024, bias)
    out = F.linear(attn * F.linear(qx, w["attn_gate.weight"]).sigmoid(), w["attn_output.weight"])
    return _conv(out, w["attn_post_conv.weight"])


@dataclass
class _InklingState:
    hidden: torch.Tensor
    blocks: tuple = ()
    anchor: torch.Tensor | None = None
    previous: tuple = ()


class Inkling:
    """Inkling-2-Mini text path, with three passes through layers 6–17."""

    vocab_size = 200058  # Exclude the 966 padding rows in the GGUF output projection.

    def __init__(self):
        self.schedule = [*range(6)] + list(range(6, 18)) * 3 + list(range(18, 24))

    def embed(self, x, g):
        return _InklingState(_rms(x, g["token_embd_norm.weight"]))

    def prepare(self, state, w, step):
        layer = self.schedule[step]
        hidden, blocks = state.hidden, state.blocks
        anchor, previous = state.anchor, state.previous
        if layer == 6:
            if step == 6:
                anchor = hidden
            else:
                # Restart at exactly the pre-loop state. The two six-layer core
                # block outputs are the *only* input from the preceding pass.
                previous = (*blocks[2:], _rms(hidden))
                hidden, blocks = anchor, blocks[:1]
        elif layer == 18:
            previous, anchor = (), None
        messages = _mix(previous, w["loop_msg_query.weight"]) if previous else None

        full = layer % 6 == 5
        inputs = _mix((*blocks, _rms(hidden)), w["attn_res_query.weight"]) if layer else [hidden]
        if not full:
            inputs *= 3
        if messages is not None:
            inputs = [
                _gate(x, messages[i], w, role) for i, (role, x) in enumerate(zip("qkv", inputs))
            ]
        if full:
            inputs = [_rms(x, w[f"attn_{r}_inp_norm.weight"]) for r, x in zip("qkv", inputs)]
        else:
            inputs = [_rms(x, w["attn_norm.weight"]) for x in inputs]
        residual = _inkling_attention(*inputs, w, full)
        if layer % 6 == 0:
            blocks = (*blocks, _rms(hidden))
        else:
            residual = residual + hidden

        x = _mix((*blocks, _rms(residual)), w["ffn_res_query.weight"])[0]
        if messages is not None:
            x = _gate(x, messages[3], w, "ffn")
        x = _rms(x, w["ffn_norm.weight"])
        # The balancing bias affects selection only. Normalise unmodified scores.
        scores = F.linear(x, w["ffn_gate_inp.weight"]).sigmoid()
        ids = (scores + w["exp_probs_b.bias"]).topk(8, dim=-1, sorted=False).indices
        weights = scores.gather(-1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 8.0
        context = (residual, blocks, anchor, previous, w["ffn_post_conv.weight"])
        return context, x, ids, weights

    def finish(self, residual_context, expert_output):
        residual, blocks, anchor, previous, taps = residual_context
        return _InklingState(residual + _conv(expert_output, taps), blocks, anchor, previous)

    def activation(self, gate, up):
        capped = torch.tanh(gate / 4) * 4
        return capped * gate.sigmoid() * (torch.tanh(up / 25) * 25)

    def final(self, state, g):
        x = _mix((*state.blocks, _rms(state.hidden)), g["output_res_query.weight"])[0]
        return _rms(x, g["output_norm.weight"])

    def logits(self, logits):
        return torch.tanh(logits[..., : self.vocab_size] / 30) * 30
