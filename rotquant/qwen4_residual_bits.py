"""Symmetric sign residuals for whole Qwen4 expert projections on CPU.

Each 128-column group has 16 sign bytes and one FP16 mean absolute
residual. Signs and scales live in separate tensors for 1.125 bits/weight.
The first column is the low bit. A set bit means positive, including ties
at either signed zero. An all-zero group therefore decodes to zero.
"""

from __future__ import annotations

import numpy as np
import torch

_GROUP = 128
_CHUNK_WEIGHTS = 1 << 21  # One gate/up or two down projections per chunk.


def bytes_per_expert(rows: int, width: int) -> int:
    """Exact payload size for one projection, excluding its container header."""
    if type(rows) is not int or type(width) is not int or min(rows, width) <= 0 or width % _GROUP:
        raise ValueError("Expected positive dimensions and a width divisible by 128")
    return rows * (width // 8 + 2 * (width // _GROUP))


def _array(t: torch.Tensor, dtype: torch.dtype) -> np.ndarray:
    if (
        not isinstance(t, torch.Tensor)
        or t.dtype != dtype
        or t.device.type != "cpu"
        or t.layout != torch.strided
        or t.ndim != 3
        or not t.numel()
    ):
        raise ValueError(f"Expected a nonempty CPU {dtype} tensor [experts, rows, columns]")
    return t.detach().resolve_neg().numpy()


def _chunks(experts, rows, width):
    step = max(1, _CHUNK_WEIGHTS // (rows * width))
    for start in range(0, experts, step):
        yield slice(start, start + step)


def encode(diff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack FP32 teacher minus student weights into uint8 signs and FP16 scales."""
    data = _array(diff, torch.float32)
    experts, rows, width = data.shape
    bytes_per_expert(rows, width)
    packed = np.empty((experts, rows, width // 8), dtype=np.uint8)
    scale = np.empty((experts, rows, width // _GROUP), dtype=np.float16)
    with np.errstate(over="ignore", invalid="ignore"):
        for chunk in _chunks(experts, rows, width):
            x = np.ascontiguousarray(data[chunk])
            scale[chunk] = np.abs(x).reshape(len(x), rows, -1, _GROUP).mean(axis=-1)
            # Any NaN, infinity or FP16 overflow propagates through this mean.
            if not np.isfinite(scale[chunk]).all():
                raise ValueError("Expected finite residuals and representable FP16 scales")
            packed[chunk] = np.packbits(x >= 0, axis=-1, bitorder="little")
    return torch.from_numpy(packed), torch.from_numpy(scale)


def decode(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode one or more stored sign residuals to a fresh FP32 CPU tensor."""
    data = _array(packed, torch.uint8)
    scales = _array(scale, torch.float16)
    experts, rows, octets = data.shape
    width = octets * 8
    bytes_per_expert(rows, width)
    if scales.shape != (experts, rows, width // _GROUP):
        raise ValueError("Scale shape does not match the packed projection")
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Expected finite nonnegative FP16 scales")
    out = np.empty((*scales.shape, _GROUP), dtype=np.float32)
    for chunk in _chunks(experts, rows, width):
        # Map {0,1} to {-1,+1} in the unpacked byte buffer. Multiply directly
        # into the result without expanding the block scales to full width.
        signs = np.unpackbits(data[chunk], axis=-1, bitorder="little").view(np.int8)
        signs *= 2
        signs -= 1
        np.multiply(
            signs.reshape(out[chunk].shape),
            scales[chunk, ..., None].astype(np.float32),
            out=out[chunk],
        )
    return torch.from_numpy(out.reshape(experts, rows, width))
