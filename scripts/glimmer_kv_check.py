"""Exercise all Glimmer KV allocations and compare full-context Metal attention to PyTorch."""

import argparse
import math
from pathlib import Path

import torch

from rotquant.kv_cache import build_kv_rotation, quantize_kv
from scripts import glimmer_kv as kv
from scripts import glimmer_race as race
from scripts import glimmer_study as gl
from scripts.verify_shortlist_experts import require


def reference(rows, bits):
    cfg = kv.config(bits)
    chunks = []
    for value, heads in enumerate(rows.chunk(2, dim=1)):
        rot = build_kv_rotation(128, cfg, value=bool(value))
        packed = quantize_kv(heads, rot, cfg, value=bool(value))
        chunks.append(packed.dequantize(original_basis=True))
    return torch.cat(chunks, dim=1)


def restore(state, layer, count=None):
    buf = state.kv[layer][:count]
    out = torch.empty((len(buf), 4, 128), dtype=torch.float32, device="mps")
    state.lib.rq_restore(buf, out, threads=len(buf) * 128, group_size=128)
    return out.cpu()


def rotate(x, phase):
    c, s = phase.cpu().unbind(-1)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack(
        (a * c[:, None] - b * s[:, None], a * s[:, None] + b * c[:, None]), -1
    ).flatten(-2)


def attention(state, layer, source, local):
    # Verify the final four queries together. Each must ignore future keys,
    # including draft positions that are present in the same Metal dispatch.
    count = 4
    pos = len(source) - count
    angle = pos if local else 0xFFFFFFFF
    lib = torch.mps.compile_shader(
        "#define GL_SPLIT_ATTENTION 1\n"
        + state.source
        + kv.fast.SHADER.with_name("glimmer_step.metal").read_text()
    )
    k, v = source[pos:].chunk(2, dim=1)
    q = torch.randn(count, 32, 128)
    gate = torch.randn_like(q)
    weight = torch.rand(128) + 0.5
    norm = weight.to("mps")
    cache = state.kv[layer]
    lib.gl_kv(
        k.contiguous().to("mps"),
        v.contiguous().to("mps"),
        norm,
        state.phase,
        cache,
        pos,
        angle,
        threads=count * 64,
        group_size=32,
    )
    y = torch.empty_like(q, device="mps")
    lib.gl_attention(
        q.to("mps"),
        gate.to("mps"),
        norm,
        state.phase,
        cache,
        y,
        pos,
        angle,
        threads=count * 32 * 256,
        group_size=256,
    )
    decoded = restore(state, layer)
    query = gl.norm(q, weight)
    key = gl.norm(k, weight)
    if local:
        query = rotate(query, state.phase[pos:])
        key = rotate(key, state.phase[pos:])
    tail = torch.cat((key, v), dim=1)
    delta = (decoded[-count:] - tail).norm() / tail.norm()
    require(delta < (0.13 if state.bits == 4 else 0.02), "bad KV write")
    ref = []
    for i in range(count):
        keys, values = decoded[: pos + i + 1].chunk(2, dim=1)
        logits = torch.einsum("hqd,thd->hqt", query[i].reshape(2, 16, 128), keys) / math.sqrt(128)
        z = torch.einsum("hqt,thd->hqd", logits.softmax(-1), values)
        ref.append(z.reshape(32, 128) * gate[i].sigmoid())
    ref = torch.stack(ref)
    torch.testing.assert_close(y.cpu(), ref, atol=4e-6, rtol=3e-5)
    return {
        "relative_kv_error": float(delta),
        "max_attention_error": float((y.cpu() - ref).abs().max()),
    }


@torch.inference_mode()
def check(bits, capacity=2048, layers=52):
    torch.manual_seed(17)
    source = torch.randn(capacity, 4, 128)
    race.release()
    before = race.memory()
    state = kv.Packed(capacity, bits, layers) if bits else kv.fast.Incremental(capacity, layers)
    x = source.to("mps")
    for layer in range(layers):
        if bits:
            state.store(layer, x[:-4])
        else:
            state.kv[layer].copy_(x)
    result = {
        "bits": bits or 32,
        "capacity": capacity,
        "layers": layers,
        "bytes": sum(t.nbytes for t in state.kv),
        "before": before,
        "allocated": race.memory(),
    }
    if bits:
        # Check the reference with a fixed random sample at the start of the prompt.
        n = min(13, capacity - 4)
        expected = reference(source[:n], bits)
        restored = restore(state, 0, n)
        torch.testing.assert_close(restored, expected, atol=2e-6, rtol=0)
        result["reference_max_error"] = float((restored - expected).abs().max())
        result["local"] = attention(state, 0, source, True)
        result["global"] = attention(state, layers - 1, source, False)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    gl.glimmer_archive.entropy._destination(args.path)
    checks = [check(b) for b in (0, 8, 4)]
    gl.write(args.path, checks)
    print(checks)
