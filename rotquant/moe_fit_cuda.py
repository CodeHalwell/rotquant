"""Fused signed FWHT, low-bit Lloyd fitting, packing and reconstruction."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .trit_cuda import _nvcc

_SOURCE = Path(__file__).with_name("moe_fit_kernel.cu")
PAYLOAD = {1: 26, 2: 32, 3: 48, 4: 64}


@cache
def _compile(compiler, capability):
    arch = f"sm_{capability[0]}{capability[1]}"
    with TemporaryDirectory(prefix="rotquant-moe-fit-") as folder:
        library = Path(folder, "libmoefit.so")
        command = [
            compiler,
            "-std=c++17",
            "-O3",
            "--shared",
            "-Xcompiler=-fPIC",
            f"-arch={arch}",
            str(_SOURCE),
            "-o",
            str(library),
        ]
        try:
            subprocess.run(command, cwd=folder, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"MoE fitting CUDA build failed for {arch}: {exc.stderr}") from exc
        lib = ctypes.CDLL(str(library))
    lib.rq_moe_fit.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    lib.rq_moe_fit.restype = ctypes.c_char_p
    return lib


def _validate_weights(w):
    if w.ndim != 3 or w.dtype != torch.float32 or not w.numel() or not w.is_contiguous():
        raise ValueError("Expected nonempty contiguous FP32 weights [batch, rows, width]")
    batch, _, width = w.shape
    if width % 128 or width >= 2**31 or w.numel() // 128 >= 2**31:
        raise ValueError("Expected complete groups of 128 in int32 range")
    return batch, width


def _validate(w, signs, bits, book):
    if type(bits) is not int or bits not in PAYLOAD:
        raise ValueError("Expected 1 (ternary), 2, 3 or 4 bits")
    for value in (w, signs, book):
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("Expected strided tensors")
    batch, width = _validate_weights(w)
    if signs.shape != (batch, width) or signs.dtype != torch.int8:
        raise ValueError("Expected int8 signs [batch, width]")
    levels = 3 if bits == 1 else 1 << bits
    if book.shape != (levels,) or book.dtype != torch.float32:
        raise ValueError(f"Expected {levels} FP32 centroids")
    if not w.is_cuda or signs.device != w.device or book.device != w.device:
        raise ValueError("All inputs must use one CUDA device")


@torch.no_grad()
def fit(w, signs, bits, book):
    """Return (packed uint8 matrices, reconstructed FP32 weights in original basis).

    w is contiguous [batch, rows, width]. Each matrix starts with one little-endian
    FP16 scale per 128 columns per row, followed by all payloads in that order.
    Mode 1 stores [-1, 0, 1] as five LSB-first trits per byte, zero-padding the
    last two trits of each group. W2–4 use ordinary LSB-first fixed-width codes.
    """
    _validate(w, signs, bits, book)
    if not sys.platform.startswith("linux") or not torch.version.cuda:
        raise RuntimeError("MoE fitting requires Linux with NVIDIA CUDA")
    compiler = _nvcc()
    capability = torch.cuda.get_device_capability(w.device)
    if not compiler or capability < (7, 5):
        raise RuntimeError("MoE fitting requires SM75 or newer and nvcc")
    runtime = _compile(compiler, capability)
    batch, rows, width = w.shape
    groups = rows * (width // 128)
    with torch.cuda.device(w.device):
        stream = torch.cuda.current_stream(w.device)
        packed = w.new_empty((batch, groups * (2 + PAYLOAD[bits])), dtype=torch.uint8)
        restored = torch.empty_like(w)
        invalid = w.new_zeros((), dtype=torch.int32)
        inputs = [t.resolve_neg().contiguous() for t in (w, signs, book)]
        for t in inputs:
            t.record_stream(stream)
        error = runtime.rq_moe_fit(
            *(t.data_ptr() for t in (*inputs, packed, restored, invalid)),
            bits,
            width,
            groups,
            batch * groups,
            stream.cuda_stream,
        )
        if error:
            raise RuntimeError(f"MoE fitting launch failed: {error.decode('utf-8', 'replace')}")
        if invalid.item():
            raise ValueError(
                "Invalid signs, unsorted centroids, nonfinite weights or FP16 overflow"
            )
    return packed, restored
