"""Dense PTQ1_0 blocks with a separate per-projection randomized Hadamard rotation.

Wire format and trit arithmetic follow PrismML-Eng/llama.cpp (branch prism),
ggml/src/ggml-common.h block_ptq1_0 and ggml/src/ggml-quants.c
quantize_row_ptq1_0_ref / dequantize_row_ptq1_0. The fitted scales come from
RotQuant's ternary initializer. Only the on-wire representation is shared.

MIT License
Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .rotate import RandomizedHadamard
from .ternary import _initial_scales
from .trit_cuda import project_if_enabled

GROUP_SIZE = 128
BLOCK_BYTES = 28
_TILE_ELEMENTS = 1 << 20


def _groups(width):
    if type(width) is not int or width <= 0:
        raise ValueError("width must be a positive integer")
    return (width + GROUP_SIZE - 1) // GROUP_SIZE


def _rows(width):
    return max(1, _TILE_ELEMENTS // (_groups(width) * GROUP_SIZE))


def _check_shape(blocks, width):
    if (
        blocks.dtype != torch.uint8
        or blocks.ndim != 3
        or not blocks.shape[0]
        or blocks.shape[1:] != (_groups(width), BLOCK_BYTES)
    ):
        raise ValueError("expected uint8 PTQ1_0 blocks of shape [out, ceil(width/128), 28]")


def _check_scales(scales, grouped):
    if not torch.isfinite(scales).all() or torch.signbit(scales).any():
        raise ValueError("scales must be finite and nonnegative")
    # Prism's reference amax is zero only for an all-zero group.
    if ((scales == 0) & (grouped != 0).any(-1)).any():
        raise ValueError("a zero scale requires an all-zero group")


def _rescale(values):
    return ((values * 256 + 242) // 243).to(torch.uint8)


def pack_trits(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Encode signed trits and FP16 group scales. Tail symbols encode signed zero."""
    if (
        codes.ndim != 2
        or not codes.shape[0]
        or not (
            codes.is_floating_point()
            or codes.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
        )
    ):
        raise ValueError("expected signed trits shaped [out, width]")
    rows, width = codes.shape
    groups = _groups(width)
    if (
        scales.dtype != torch.float16
        or scales.shape != (rows, groups)
        or scales.device != codes.device
    ):
        raise ValueError("expected FP16 scales shaped [out, ceil(width/128)] on the codes device")
    if not ((codes == -1) | (codes == 0) | (codes == 1)).all():
        raise ValueError("each trit must be -1, 0 or 1")
    signed = F.pad(codes.to(torch.int8), (0, -width % GROUP_SIZE)).view(rows, groups, GROUP_SIZE)
    _check_scales(scales, signed)

    # The reference's 32/16/8 staging leaves 16 then 8 lanes in the
    # 24-byte qs field. The last two qh lanes omit the least significant trit.
    digits = signed.to(torch.int32) + 1
    stages = torch.cat(
        (
            digits[..., :80].reshape(rows, groups, 5, 16),
            digits[..., 80:120].reshape(rows, groups, 5, 8),
            F.pad(digits[..., 120:].reshape(rows, groups, 4, 2), (0, 0, 0, 1)),
        ),
        -1,
    )
    value = stages[..., 0, :]
    for i in range(1, 5):
        value = 3 * value + stages[..., i, :]
    # Explicit significance order makes the FP16 wire bytes little-endian.
    bits = scales.view(torch.int16).to(torch.int32)
    tail = torch.stack((bits, bits >> 8), -1).to(torch.uint8)
    return torch.cat((_rescale(value), tail), -1)


def _decode(blocks, *, validate=False):
    raw = blocks[..., :26].to(torch.int32)
    if validate:
        values = (raw * 243) >> 8
        if not torch.equal(_rescale(values), blocks[..., :26]) or (values[..., 24:] % 3).any():
            raise ValueError("noncanonical PTQ1_0 trit byte")
    # Keep the low byte of q * 3**n before multiplying by three, as in ggml.
    powers = raw.new_tensor([1, 3, 9, 27, 81]).view(5, 1)
    digits = (((raw.unsqueeze(-2) * powers & 255) * 3 >> 8) - 1).to(torch.int8)
    codes = torch.cat(
        (
            digits[..., :16].flatten(-2),
            digits[..., 16:24].flatten(-2),
            digits[..., :4, 24:].flatten(-2),
        ),
        -1,
    )
    bits = blocks[..., 26].to(torch.int32) | (blocks[..., 27].to(torch.int32) << 8)
    scales = bits.to(torch.int16).view(torch.float16)
    if validate:
        _check_scales(scales, codes)
    return codes, scales


def unpack_trits(blocks: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and decode PTQ1_0 into signed int8 symbols and FP16 scales."""
    _check_shape(blocks, width)
    codes, scales = _decode(blocks, validate=True)
    codes = codes.flatten(1)
    if width % GROUP_SIZE and (codes[:, width:] != 0).any():
        raise ValueError("nonzero PTQ1_0 tail padding")
    return codes[:, :width].contiguous(), scales


class TritLinear(nn.Module):
    """Inference projection. The optional dense screening cache is never serialized."""

    def __init__(self, blocks, rotation, bias=None, *, dtype=torch.float16):
        super().__init__()
        if not isinstance(rotation, RandomizedHadamard):
            raise TypeError("TritLinear requires a RandomizedHadamard rotation")
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError("expected floating-point execution dtype")
        _check_shape(blocks, rotation.dim)
        self.in_features = rotation.dim
        self.out_features = blocks.shape[0]
        self.register_buffer("blocks", blocks.detach())
        self.act_rotation = rotation
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self._fallback_dtype = dtype
        self.fallback = False
        self.register_buffer("_fp_cache", None, persistent=False)
        self.validate()

    def _apply(self, fn, recurse=True):
        # Integral buffers retain their storage types. Probe the requested
        # execution dtype even for bias-free vocabulary owners.
        probe = fn(torch.empty(0, device=self.blocks.device, dtype=self._fallback_dtype))
        rebuild = self.fallback and probe.dtype != self._fallback_dtype
        if rebuild:
            # Round from the stored FP16 scales, never from a prior BF16 cache.
            self._fp_cache = None
        super()._apply(fn, recurse)
        self._fallback_dtype = probe.dtype
        if rebuild and not self.blocks.is_meta:
            self.enable_fallback()
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # A non-persistent screening cache may refer to the previous blocks.
        self._fp_cache = None

    def validate(self):
        """Validate concrete block bytes, scales, padding, bias and rotation state."""
        _check_shape(self.blocks, self.in_features)
        if self.blocks.shape[0] != self.out_features:
            raise ValueError("invalid PTQ1_0 row count")
        signs = self.act_rotation.signs
        if (
            signs.dtype != torch.int8
            or signs.shape != (self.in_features,)
            or (not signs.is_meta and not ((signs == -1) | (signs == 1)).all())
        ):
            raise ValueError("invalid PTQ1_0 rotation signs")
        if self.bias is not None and (
            self.bias.shape != (self.out_features,)
            or not self.bias.is_floating_point()
            or (not self.bias.is_meta and not torch.isfinite(self.bias).all())
        ):
            raise ValueError("invalid PTQ1_0 bias")
        if not self.blocks.is_meta:
            for tile in self.blocks.split(_rows(self.in_features)):
                unpack_trits(tile, self.in_features)

    @classmethod
    @torch.no_grad()
    def from_quant_linear(cls, source, *, dtype=None):
        """Repack a completed RotQuant ternary QAT layer without refitting it."""
        from .linear import QuantLinear
        from .pack import PackedTensor, unpack_indices
        from .ternary_latents import validate_ternary_module

        if not isinstance(source, QuantLinear):
            raise TypeError("expected a packed QuantLinear")
        weight = source.qweight
        rows, width = source.out_features, source.in_features
        if weight.group_size != GROUP_SIZE or weight.scale_group_size not in (None, GROUP_SIZE):
            raise ValueError("PTQ1_0 requires scales per 128 weights")
        weight.packed.validate()
        if (
            weight.packed.shape != (rows, width)
            or weight.scales is None
            or weight.scales.shape != (rows, _groups(width))
            or source.act_rotation.dim != width
        ):
            raise ValueError("incompatible packed ternary layout")
        validate_ternary_module(source)
        data = weight.packed.data
        blocks = data.new_empty((rows, _groups(width), BLOCK_BYTES), dtype=torch.uint8)
        # Align tile boundaries to the 16 symbols per int32, even for odd row widths.
        align = 16 // math.gcd(width, 16)
        step = max(1, _rows(width) // align) * align
        for start in range(0, rows, step):
            stop = min(rows, start + step)
            words = data[start * width // 16 : (stop * width + 15) // 16]
            tile = PackedTensor(words, (stop - start, width), 2, (stop - start) * width)
            codes = unpack_indices(tile).to(torch.int8) - 1
            blocks[start:stop] = pack_trits(codes, weight.scales[start:stop])
        rotation = RandomizedHadamard(width, block=source.act_rotation.block, device=data.device)
        rotation.signs = source.act_rotation.signs.to(data.device, copy=True)
        if dtype is None:
            dtype = source._fallback_dtype or (
                source.bias.dtype if source.bias is not None else torch.float16
            )
        return cls(blocks, rotation, source.bias, dtype=dtype)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, source, *, block=1024, seed=0, check_budget=lambda: None):
        if type(block) is not int or block <= 0 or block & (block - 1):
            raise ValueError("block must be a positive power of two")
        if not isinstance(source, nn.Linear) or min(source.weight.shape) <= 0:
            raise ValueError("expected a nonempty nn.Linear")
        rows, width = source.weight.shape
        rotation = RandomizedHadamard(
            width, block=math.gcd(width, block), seed=seed, device=source.weight.device
        )
        blocks = torch.empty(
            (rows, _groups(width), BLOCK_BYTES), device=source.weight.device, dtype=torch.uint8
        )
        step = _rows(width)
        for start in range(0, rows, step):
            check_budget()
            tile = source.weight[start : start + step].float()
            if not torch.isfinite(tile).all():
                raise ValueError("ternary source weights must be finite")
            rotated = rotation.rotate_weight(tile)
            scales = _initial_scales(rotated, GROUP_SIZE).half()
            threshold = scales.float().repeat_interleave(GROUP_SIZE, 1)[:, :width] / 2
            codes = torch.where(rotated.abs() > threshold, rotated.sign(), 0)
            blocks[start : start + step] = pack_trits(codes, scales)
        check_budget()
        return cls(blocks, rotation, source.bias, dtype=source.weight.dtype)

    def _materialize(self, dtype):
        output = torch.empty(
            (self.out_features, self.in_features), dtype=dtype, device=self.blocks.device
        )
        step = _rows(self.in_features)
        for start in range(0, self.out_features, step):
            codes, scales = _decode(self.blocks[start : start + step])
            weight = codes.to(dtype) * scales.to(dtype).unsqueeze(-1)
            output[start : start + step] = weight.flatten(1)[:, : self.in_features]
        return output

    def dequantize(self):
        """Return the rotated weight matrix in FP32."""
        return self._materialize(torch.float32)

    def enable_fallback(self):
        self._fp_cache = self._materialize(self._fallback_dtype)
        self.fallback = True
        return self

    def forward(self, value):
        fused = project_if_enabled(self, value)
        if fused is not None:
            return fused
        rotated = self.act_rotation.cached_rotate_activation(value)
        if self.fallback and self._fp_cache is None:
            self.enable_fallback()
        weight = self._fp_cache if self.fallback else self._materialize(rotated.dtype)
        bias = None if self.bias is None else self.bias.to(rotated.dtype)
        return F.linear(rotated, weight.to(rotated.dtype), bias)
