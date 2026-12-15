"""Optional Qwen4 W6 vocabulary projection for an already verified text model.

For one token the CUDA kernel multiplies reconstructed BF16 values by FP32
activations without writing out the matrix. Prefill stages one output tile at a
time for FP32 GEMM. The BF16 control stores the same reconstructed vocabulary.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from scripts import qwen4_small_body as body

try:
    import triton
    import triton.language as tl

    from rotquant._triton_kernels import _fwht128
except ImportError:
    triton = None

_TILE = 8192


if triton is not None:

    @triton.jit
    def _w6(X, Bytes, Scale, Signs, Book, Out, WIDTH: tl.constexpr, GEMV: tl.constexpr):
        # One program per vocabulary row. Three byte planes allow three
        # coalesced reads to supply four consecutive six-bit codes.
        row = tl.program_id(0)
        lane = tl.arange(0, WIDTH // 4)
        base = Bytes + row * (3 * (WIDTH // 4)) + lane
        a = tl.load(base).to(tl.int32)
        b = tl.load(base + WIDTH // 4).to(tl.int32)
        c = tl.load(base + 2 * (WIDTH // 4)).to(tl.int32)
        even = tl.join(a & 63, (b >> 4) | ((c & 3) << 4))
        odd = tl.join((a >> 6) | ((b & 15) << 2), c >> 2)
        codes = tl.reshape(tl.join(even, odd), (WIDTH // 128, 128))
        groups = tl.arange(0, WIDTH // 128)
        scales = tl.load(Scale + row * (WIDTH // 128) + groups).to(tl.float32)
        levels = tl.load(Book + codes) * scales[:, None]
        restored = tl.reshape(_fwht128(levels, WIDTH // 128), (WIDTH,))
        cols = tl.arange(0, WIDTH)
        weight = restored * tl.load(Signs + cols).to(tl.float32)
        # Match load_body -> _head. Rounding in the rotated domain, or moving
        # the FWHT to X, changes the actual matrix used by the evaluator.
        weight = weight.to(tl.bfloat16).to(tl.float32)
        if GEMV:
            tl.store(Out + row, tl.sum(weight * tl.load(X + cols), axis=0))
        else:
            tl.store(Out + row * WIDTH + cols, weight)

    @triton.jit
    def _bf16(X, W, Out, WIDTH: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, WIDTH)
        weight = tl.load(W + row * WIDTH + cols).to(tl.float32)
        tl.store(Out + row, tl.sum(weight * tl.load(X + cols), axis=0))


def _planes(words):
    return words.view(torch.uint8).view(len(words), -1, 3).transpose(1, 2).contiguous()


def _unpack(planes):
    a, b, c = planes.to(torch.int32).unbind(1)
    codes = (a & 63, (a >> 6) | ((b & 15) << 2), (b >> 4) | ((c & 3) << 4), c >> 2)
    return torch.stack(codes, dim=-1).flatten().long()


def _read(root, shape):
    meta = json.loads((root / "manifest.json").read_bytes())
    folder = root / "body"
    manifest = folder / "manifest.json"
    if body._sha256(manifest) != meta["body"]["manifest_sha256"]:
        raise ValueError("Wrong body manifest digest")
    data = json.loads(manifest.read_bytes())
    if (
        data["format"] != body.FORMAT
        or data["revision"] != body.prep.REVISION
        or data["source_sha256"] != meta["source_sha256"]
        or data["entries"][body.HEAD] != {"bits": 6, "shape": list(shape), "dtype": "BF16"}
    ):
        raise ValueError("Expected the matching W6 head")
    payload = folder / body.PAYLOAD
    if body._sha256(payload) != data["payload_sha256"]:
        raise ValueError("Wrong body payload digest")
    rows, width = shape
    with safe_open(payload, framework="pt", device="cpu") as f:
        words = body._tensor(f, body.HEAD + ".words", (rows, width // 32 * 6), torch.int32)
        scales = body._tensor(f, body.HEAD + ".scales", (rows, width // 128), torch.float16)
        signs = body._tensor(f, body.HEAD + ".signs", (width,), torch.int8)
        book = body._tensor(f, "book_6", (64,), torch.float32)
    if not (
        (signs.abs() == 1).all()
        and torch.isfinite(scales).all()
        and (scales >= 0).all()
        and torch.isfinite(book).all()
    ):
        raise ValueError("Invalid scales, signs or centroids")
    return words, scales, signs, book


class SpeedHead(nn.Module):
    """Eval-only replacement. weight is the placement hint used by _TextLM."""

    def __init__(self, dense, packed, mode):
        super().__init__()
        self.out_features, self.in_features = dense.shape
        self.mode = mode
        self.register_buffer("weight", dense.new_empty(0), persistent=False)
        if mode == "bf16":
            self.register_buffer("rows", dense.bfloat16().contiguous())
        else:
            words, scales, signs, book = packed
            self.register_buffer("planes", _planes(words).to(dense.device))
            self.register_buffer("scales", scales.to(dense.device))
            self.register_buffer("signs", signs.to(dense.device))
            self.register_buffer("book", book.to(dense.device))

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())

    def _tile(self, start, stop):
        if self.mode == "bf16":
            return self.rows[start:stop].float()
        p, s = self.planes[start:stop], self.scales[start:stop]
        if self.weight.is_cuda and triton is not None:
            result = self.weight.new_empty((stop - start, self.in_features))
            _w6[(len(p),)](
                None,
                p,
                s,
                self.signs,
                self.book,
                result,
                self.in_features,
                False,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return result
        codes = _unpack(p)
        levels = self.book.index_select(0, codes).view(-1, 128) * s.float().view(-1, 1)
        rows = body.fwht(levels).view(-1, self.in_features) * self.signs
        return rows.bfloat16().float()

    @torch.inference_mode()
    def forward(self, x):
        if (
            x.dtype != torch.float32
            or x.device != self.weight.device
            or x.ndim == 0
            or x.shape[-1] != self.in_features
        ):
            raise ValueError("Expected FP32 hidden states on the head device")
        output = x.new_empty((*x.shape[:-1], self.out_features))
        if not x.numel():
            return output
        flat = x.reshape(-1, self.in_features).contiguous()
        if x.is_cuda and len(flat) == 1 and triton is not None:
            grid = (self.out_features,)
            if self.mode == "w6":
                _w6[grid](
                    flat,
                    self.planes,
                    self.scales,
                    self.signs,
                    self.book,
                    output,
                    self.in_features,
                    True,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            else:
                _bf16[grid](flat, self.rows, output, self.in_features, num_warps=4)
            return output
        logits = output.view(len(flat), self.out_features)
        for start in range(0, self.out_features, _TILE):
            stop = min(start + _TILE, self.out_features)
            tile = self._tile(start, stop)
            torch.mm(flat, tile.T, out=logits[:, start:stop])
            del tile
        return output


@torch.inference_mode()
def install(model, root, *, mode="w6"):
    """Replace a loaded FP32 lm_head after checking its W6 checkpoint. Return the new head."""
    if mode not in ("w6", "bf16"):
        raise ValueError("Expected w6 or bf16")
    old = model.lm_head
    if not isinstance(old, nn.Linear) or old.bias is not None or old.weight.dtype != torch.float32:
        raise ValueError("Expected a bias-free FP32 vocabulary head")
    rows, width = old.weight.shape
    if not rows or width < 128 or width > 2048 or width & (width - 1) or rows * width >= 2**31:
        raise ValueError("Unsupported head dimensions")
    packed = _read(Path(root), old.weight.shape)
    head = SpeedHead(old.weight, packed, mode).eval()
    model.lm_head = head
    return head
