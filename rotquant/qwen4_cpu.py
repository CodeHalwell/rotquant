"""Checked CPU reconstruction of a full direct Qwen4 expert projection.

The C++17 path fuses decoding, inverse Givens and the 128-wide Hadamard
transform. Unsupported group widths and hosts without a compiler use Torch.
Neither path changes the frame format or skips per-expert verification.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from . import qwen4_qat as qat

_EXPERTS = 256


@lru_cache(maxsize=1)
def _native():
    if sys.platform not in ("darwin", "linux") or sys.byteorder != "little":
        return None
    flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "qwen4_cpu.so"
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    "-pthread",
                    "-ffp-contract=off",
                    *flags,
                    str(Path(__file__).with_suffix(".cpp")),
                    "-o",
                    str(target),
                ],
                check=True,
                capture_output=True,
            )
            library = ctypes.CDLL(str(target))
    except (OSError, subprocess.CalledProcessError):
        return None
    function = library.rq_restore_128
    function.argtypes = [ctypes.c_void_p] + [ctypes.c_size_t] * 6 + [ctypes.c_void_p] * 5
    function.restype = ctypes.c_int
    return function


def native_available() -> bool:
    """Compile on first use and report whether the group-128 decoder is available."""
    return _native() is not None


def _parameters(frames, rows, width, group):
    offset = qat._HEADER.size + (rows + 7) // 8
    raw = frames[:, offset : offset + width // 8]
    shifts = torch.arange(8, dtype=torch.uint8, device="cpu")
    signs = ((raw.unsqueeze(-1) >> shifts) & 1).flatten(1).float() * 2 - 1
    offset += width // 8
    # Materialise half words at an aligned offset even for odd frame lengths.
    angles = -frames[:, offset : offset + group].contiguous().view(torch.float16).float()
    offset += group
    end = offset + 2 * rows * (width // group)
    scales = frames[:, offset:end].contiguous().view(torch.float16).float()
    return angles.sin(), angles.cos(), signs, scales


@torch.no_grad()
def restore(frames: torch.Tensor, spec: dict, group: int, *, threads: int = 4) -> torch.Tensor:
    """Restore 256 checked CPU RQQ1 frames into a contiguous float32 tensor.

    The thread count applies to native decoding. Torch retains the process's
    existing thread configuration for validation, trigonometry and fallback.
    """
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Expected 1 to 64 native threads")
    rows, width = spec["shape"]
    count = qat._count(rows, spec["ternary_fraction"])
    size = qat._size(rows, width, group, count)
    if (
        not isinstance(frames, torch.Tensor)
        or frames.device.type != "cpu"
        or frames.dtype != torch.uint8
        or frames.shape != (_EXPERTS, size)
        or spec["frame_bytes"] != size
        or spec["ternary_rows"] != count
    ):
        raise ValueError("Invalid CPU expert frames or plan")
    frames = frames.contiguous()
    for row in frames.numpy():
        if qat._verify(row.tobytes()) != (rows, width, group, count):
            raise ValueError("Unexpected mixed-precision layout")
    output = torch.empty((_EXPERTS, rows, width), dtype=torch.float32, device="cpu")
    decode = _native() if group == 128 else None
    if decode is None:
        for start in range(0, _EXPERTS, 16):
            sl = slice(start, start + 16)
            output[sl].copy_(
                qat.decode_stacked(
                    frames[sl],
                    rows,
                    width,
                    ternary_fraction=spec["ternary_fraction"],
                    group_size=group,
                )
            )
        return output
    parameters = _parameters(frames, rows, width, group)
    status = decode(
        frames.data_ptr(),
        size,
        _EXPERTS,
        rows,
        width,
        count,
        threads,
        *(p.data_ptr() for p in parameters),
        output.data_ptr(),
    )
    if status:
        raise RuntimeError(f"Native RQQ1 reconstruction failed with status {status}")
    return output
