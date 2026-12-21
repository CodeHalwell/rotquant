"""Run a short greedy text decode directly from a verified Glimmer Metal file."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts import glimmer_metal as gm
from scripts import glimmer_metal_eval as ev
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_study as gl


class Packed:
    """Index an authenticated file without making a second model copy."""

    def __init__(self, f, receipt):
        self.f = f
        self.index = gl.hub.load(gl.KEY)
        sha = hashlib.sha256()

        def take(n):
            b = gl.glimmer_archive.entropy._read(f, n)
            sha.update(b)
            return b

        if take(40) != pack.MAGIC + bytes.fromhex(self.index["sha256"]):
            raise ValueError("Wrong model")
        self.header = take(self.index["data_offset"])
        gl.validate(self.header, self.index)
        self.norms = {}
        self.frames = {}
        entries = iter(receipt["frames"])
        for name in ev.order(self.index):
            info = self.index["tensors"][name]
            if info["type"] == "F32":
                self.norms[name] = torch.from_numpy(
                    np.frombuffer(take(info["bytes"]), "<f4").copy()
                )
                continue
            width, rows = info["shape"]
            step = pack.TILE if name in pack.VOCAB else rows
            for row in range(0, rows, step):
                key, first, n, digest = next(entries)
                size = struct.unpack("<I", take(4))[0]
                if (name, row, size) != (key, first, n) or not 0 < size <= 128 << 20:
                    raise ValueError("Unexpected frame")
                pos = f.tell()
                frame = take(size)
                count, _, bits = gm.inspect_packet(frame, width)
                if (
                    count * 256 != width * min(step, rows - row)
                    or bits != pack.metadata(name)
                    or (name not in pack.VOCAB and frame[32])
                    or gl.sf.sha(frame) != digest
                ):
                    raise ValueError("Invalid projection")
                self.frames[name, row] = pos, size, digest
        if (
            next(entries, None)
            or f.tell() != receipt["bytes"]
            or f.read(1)
            or sha.hexdigest() != receipt["sha256"]
        ):
            raise ValueError("Model checksum mismatch")

    def packet(self, name, row=0):
        pos, n, digest = self.frames[name, row]
        self.f.seek(pos)
        data = self.f.read(n)
        if gl.sf.sha(data) != digest:
            raise ValueError("Projection changed on disk")
        return data

    def tokenize(self, prompt):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "header.gguf"
            with model.open("xb") as stream:
                stream.write(self.header)
                stream.truncate(self.index["bytes"])
            return json.loads(
                subprocess.check_output(
                    [str(gl.fetch.TOK), "-m", str(model), "-p", prompt, "--no-escape", "--ids"],
                    stderr=subprocess.PIPE,
                )
            )


def step(x, i, cache, weight, linear):
    """One causal position, using the same normalisation and local RoPE as gl.layer."""
    y = gl.norm(x, weight("attn_norm"))

    def project(role):
        value = linear("attn_" + role, y).reshape(-1, 128)
        return value if role == "v" else gl.norm(value, weight("attn_" + role + "_norm"))

    q, k, v = map(project, ("q", "k", "v"))
    cache.append((k, v))
    keys, values = (torch.stack(seq) for seq in zip(*cache, strict=True))
    if i % 4 != 3:
        keys = gl.rope(keys.unsqueeze(0))[0]
        q = gl.rope(q.expand(1, len(cache), -1, -1))[0, -1]
    att = F.scaled_dot_product_attention(
        q[:, None],
        keys.transpose(0, 1).repeat_interleave(16, 0),
        values.transpose(0, 1).repeat_interleave(16, 0),
    )
    gate = linear("attn_gate", y).sigmoid()
    x = x + gl.norm(
        linear("attn_output", att.flatten() * gate), weight("post_attention_norm"), 1e-8
    )
    y = gl.norm(x, weight("ffn_norm"))
    h = F.silu(linear("ffn_gate", y)) * linear("ffn_up", y)
    return x + gl.norm(linear("ffn_down", h), weight("post_ffw_norm"), 1e-8)


def predict(model, gpu, tokens, generate, check):
    if (
        not tokens
        or generate < 1
        or len(tokens) + generate - 1 > 2048
        or any(type(k) is not int or not 0 <= k < 202048 for k in tokens)
    ):
        raise ValueError("Expected valid token ids within 2048 positions")
    cache = [[] for _ in range(52)]
    predictions = []
    timings = []
    errors = []
    calls = 0

    def dot(name, x, row=0):
        nonlocal calls
        frame = model.packet(name, row)
        out = gpu.run(frame, x.numel(), x).cpu()
        calls += 1
        if check:
            ref = (gpu.run(frame, x.numel()) @ x.to("mps")).cpu()
            err = float((out - ref).norm() / ref.norm().clamp_min(1.0e-12))
            if not math.isfinite(err) or err > 1.0e-4:
                raise ValueError((name, row, err))
            errors.append(err)
        return out

    for pos in range(len(tokens) + generate - 1):
        start = time.monotonic()
        token = tokens[pos] if pos < len(tokens) else predictions[-1]
        row = token // pack.TILE * pack.TILE
        x = gl.norm(gpu.run(model.packet("token_embd.weight", row), 6656)[token - row].cpu())
        for i in range(52):

            def key(role, layer=i):
                return f"blk.{layer}.{role}.weight"

            x = step(
                x,
                i,
                cache[i],
                lambda role, key=key: model.norms[key(role)],
                lambda role, v, key=key: dot(key(role), v),
            )
            if i % 13 == 12:
                print(
                    "position", pos, "layers", i + 1, round(time.monotonic() - start, 2), flush=True
                )
        if pos >= len(tokens) - 1:
            x = gl.norm(x, model.norms["output_norm.weight"])
            logits = gl.Glimmer.logits(
                torch.cat([dot("output.weight", x, row) for row in range(0, 202048, pack.TILE)])
            )
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite logits")
            predictions.append(int(logits.argmax()))
            print("token", predictions[-1], flush=True)
        timings.append(time.monotonic() - start)
    return {
        "generated_ids": predictions,
        "position_seconds": timings,
        "fused_calls": calls,
        "checked_calls": len(errors),
        "max_relative_l2": max(errors, default=None),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--prompt", default="Hello")
    p.add_argument("--tokens", type=int, nargs="+")
    p.add_argument("--generate", type=int, default=1)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    receipt = json.loads(args.receipt.read_bytes())
    with torch.inference_mode(), args.model.open("rb") as f:
        model = Packed(f, receipt)
        ids = args.tokens or model.tokenize(args.prompt)
        print("verified", receipt["sha256"], "positions", len(ids), flush=True)
        result = predict(model, gm.Metal(), ids, args.generate, args.check)
        result.update(sha256=receipt["sha256"], input_tokens=len(ids))
        gl.write(args.report, result)
        print(result)
