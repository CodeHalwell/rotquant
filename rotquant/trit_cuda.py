"""Opt-in fused CUDA inference for PTQ1_0 projections and vocabulary heads.

The CUDA compiler is discovered only on explicit opt-in. A temporary, process-
private shared library keeps both torch extensions and persistent dense weights
out of the inference path.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .rotate import RandomizedHadamard

_MODE: ContextVar[bool | None] = ContextVar("rotquant_fused_trits", default=None)
_SOURCE = Path(__file__).with_name("trit_kernel.cu")


@contextmanager
def fused_trits(*, strict: bool = False):
    """Fuse compatible PTQ1_0 projections within this context.

    Incompatible inputs retain the PyTorch path unless strict=True. Compiler
    errors on eligible kernels, launch failures and invalid layouts always raise.
    """
    if type(strict) is not bool:
        raise TypeError("strict must be a bool")
    token = _MODE.set(strict)
    try:
        yield
    finally:
        _MODE.reset(token)


@cache
def _nvcc():
    for key in ("CUDA_HOME", "CUDA_PATH"):
        if (root := os.environ.get(key)) and (
            compiler := shutil.which(str(Path(root) / "bin" / "nvcc"))
        ):
            return compiler
    return shutil.which("nvcc")


@cache
def _compile(compiler: str, capability: tuple[int, int]):
    arch = f"sm_{capability[0]}{capability[1]}"
    with TemporaryDirectory(prefix="rotquant-trits-") as folder:
        library = Path(folder, "libtrits.so")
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
            raise RuntimeError(f"PTQ1_0 CUDA build failed for {arch}: {exc.stderr}") from exc
        runtime = ctypes.CDLL(str(library))
        # Linux retains the mapping after the temporary file is unlinked.
    runtime.rq_trit_project.argtypes = (
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    )
    runtime.rq_trit_project.restype = ctypes.c_char_p
    return runtime


def _layout(layer, value):
    width, rows = layer.in_features, layer.out_features
    rotation = layer.act_rotation
    block = rotation.block
    if (
        type(width) is not int
        or type(rows) is not int
        or not 0 < width <= 2**31 - 1025
        or not 0 < rows <= 2**31 - 33
        or type(block) is not int
        or block < 1
        or block & (block - 1)
        or width % block
        or rotation.dim != width
        or not value.ndim
        or value.shape[-1] != width
        or layer.blocks.dtype != torch.uint8
        or layer.blocks.shape != (rows, (width + 127) // 128, 28)
        or rotation.signs.dtype != torch.int8
        or rotation.signs.shape != (width,)
        or (
            layer.bias is not None
            and (layer.bias.shape != (rows,) or not layer.bias.is_floating_point())
        )
    ):
        raise ValueError("invalid fused PTQ1_0 projection layout")
    return value.numel() // width, width, rows, block


def _unsupported(layer, value):
    if layer.fallback:
        return "dense screening cache requested"
    if torch.is_grad_enabled():
        return "requires no_grad or inference_mode"
    if not value.is_cuda or not torch.version.cuda or not sys.platform.startswith("linux"):
        return "requires Linux with NVIDIA CUDA"
    if value.dtype not in (torch.float16, torch.float32) or torch.is_autocast_enabled("cuda"):
        return "requires FP16 or FP32 with autocast disabled"
    if type(layer.act_rotation) is not RandomizedHadamard:
        return "requires a signed Hadamard rotation"
    tokens, _, _, block = _layout(layer, value)
    if tokens < 1 or tokens > 65535 * 4 or block > 1024:
        return "requires 1–262140 tokens and rotations of at most 1024"
    for tensor in (value, layer.blocks, layer.act_rotation.signs, layer.bias):
        if tensor is None:
            continue
        if (
            tensor.device != value.device
            or tensor.layout != torch.strided
            or tensor.is_neg()
            or tensor.is_conj()
            or (tensor is not value and not tensor.is_contiguous())
        ):
            return "requires colocated dense tensors and contiguous parameter buffers"
    if torch.cuda.get_device_capability(value.device) < (7, 5):
        return "requires SM75 or newer"
    if not _nvcc():
        return "requires nvcc in CUDA_HOME, CUDA_PATH or PATH"
    return None


def project_if_enabled(layer, value):
    """Return None for the portable path. Never mask a build or execution error."""
    strict = _MODE.get()
    if strict is None:
        return None
    reason = _unsupported(layer, value)
    if reason:
        if strict:
            raise RuntimeError(f"fused PTQ1_0 disabled: {reason}")
        return None
    with torch.cuda.device(value.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("fused PTQ1_0 does not support CUDA graph capture")
        runtime = _compile(_nvcc(), torch.cuda.get_device_capability(value.device))
        stream = torch.cuda.current_stream(value.device)
        x = value.contiguous()
        bias = layer.bias.to(x.dtype) if layer.bias is not None else None
        output = x.new_empty((*x.shape[:-1], layer.out_features))
        args = (x, layer.blocks, layer.act_rotation.signs, bias, output)
        for tensor in args:
            if tensor is not None:
                tensor.record_stream(stream)
        error = runtime.rq_trit_project(
            *(t.data_ptr() if t is not None else None for t in args),
            x.numel() // layer.in_features,
            layer.in_features,
            layer.out_features,
            layer.act_rotation.block,
            int(x.dtype == torch.float16),
            value.device.index,
            stream.cuda_stream,
        )
        if error:
            raise RuntimeError(f"PTQ1_0 launch failed: {error.decode('utf-8', 'replace')}")
        return output
