"""Teacher-forced LFM2.5-24B GGUF text path, dense and routed layers."""

import torch
import torch.nn.functional as F


def rms(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w


def rope(x):
    t = torch.arange(x.shape[1], dtype=torch.float32)
    inv = 10000000.0 ** (-torch.arange(0, 64, 2) / 64)
    angles = (t[:, None] * inv)[:, None]
    a, b = x.chunk(2, -1)
    return torch.cat(
        (a * angles.cos() - b * angles.sin(), b * angles.cos() + a * angles.sin()), dim=-1
    )


class Liquid:
    schedule = tuple(range(40))

    @staticmethod
    def embed(x, g):
        return x

    @staticmethod
    def activation(gate, up):
        return F.silu(gate) * up

    def prepare(self, state, w, step):
        def linear(x, name):
            return F.linear(x, w[name + ".weight"])

        x = rms(state, w["attn_norm.weight"])
        if step % 4 == 2:
            q = rope(rms(linear(x, "attn_q").unflatten(-1, (-1, 64)), w["attn_q_norm.weight"]))
            k = rope(rms(linear(x, "attn_k").unflatten(-1, (-1, 64)), w["attn_k_norm.weight"]))
            v = linear(x, "attn_v").unflatten(-1, (-1, 64))
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2).repeat_interleave(4, 1),
                v.transpose(1, 2).repeat_interleave(4, 1),
                is_causal=True,
            )
            mixed = linear(y.transpose(1, 2).flatten(2), "attn_output")
        else:
            b, c, u = linear(x, "shortconv.in_proj").chunk(3, -1)
            conv = w["shortconv.conv.weight"]
            y = F.pad(b * u, (0, 0, 2, 0))
            filtered = sum(y[:, j : j + x.shape[1]] * conv[:, j] for j in range(3))
            mixed = linear(filtered * c, "shortconv.out_proj")
        residual = state + mixed
        x = rms(residual, w["ffn_norm.weight"])
        if step < 2:
            dense = linear(self.activation(linear(x, "ffn_gate"), linear(x, "ffn_up")), "ffn_down")
            return residual + dense, x, None, None
        weights = linear(x, "ffn_gate_inp").sigmoid()
        ids = (weights + w["exp_probs_b.bias"]).topk(4, dim=-1).indices
        scores = weights.gather(-1, ids)
        # Match the minimum positive normal FP16 denominator used by llama.cpp.
        return residual, x, ids, scores / scores.sum(-1, keepdim=True).clamp_min(2**-14)

    @staticmethod
    def finish(context, expert_output):
        return context + expert_output

    @staticmethod
    def final(state, g):
        return rms(state, g["token_embd_norm.weight"])

    @staticmethod
    def logits(x):
        return x
