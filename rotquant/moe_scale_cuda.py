"""Opt-in CUDA search for Gaussian W3/W4 MSE scales on complete groups of 128."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .trit_cuda import _nvcc

_SOURCE = Path(__file__).with_name("moe_scale_kernel.cu")


@cache
def _compile(compiler, capability):
    arch = f"sm_{capability[0]}{capability[1]}"
    with TemporaryDirectory(prefix="rotquant-moe-scale-") as folder:
        library = Path(folder, "libmoescale.so")
        command = [
            compiler,
            "-std=c++17",
            "-O3",
            "--fmad=false",
            "--prec-div=true",
            "--ftz=false",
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
            raise RuntimeError(f"MoE scale CUDA build failed for {arch}: {exc.stderr}") from exc
        lib = ctypes.CDLL(str(library))
    lib.rq_moe_scale.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.rq_moe_scale.restype = ctypes.c_char_p
    return lib


def _validate(wg, rms, cand, centroids):
    if any(
        not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.layout != torch.strided
        for t in (wg, rms, cand, centroids)
    ):
        raise ValueError("Expected strided FP32 tensors")
    if wg.ndim != 2 or wg.size(1) != 128 or not wg.is_contiguous():
        raise ValueError("Expected contiguous [groups,128] weights")
    if wg.size(0) >= 2**31 or rms.numel() != wg.size(0):
        raise ValueError("Expected one RMS per group and fewer than 2^31 groups")
    if cand.shape != (41,) or centroids.shape not in ((8,), (16,)):
        raise ValueError("Expected 41 MSE candidates and 8 or 16 centroids")
    if not wg.is_cuda or any(t.device != wg.device for t in (rms, cand, centroids)):
        raise ValueError("Expected tensors on the same CUDA device")


@torch.no_grad()
def search(wg, rms, cand, centroids):
    """Return the lowest-error scales in the shape of rms, keeping the first tie.

    Pass contiguous [N,128] groups, one RMS per group, a 41-element grid and
    8 or 16 sorted centroids. All tensors must be FP32 on one CUDA device.
    Callers supply the reference quantizer's RMS and grid before FP16 rounding.
    """
    _validate(wg, rms, cand, centroids)
    if not sys.platform.startswith("linux") or not torch.version.cuda:
        raise RuntimeError("MoE scale search requires Linux with NVIDIA CUDA")
    out = rms.new_empty(rms.shape)
    if not out.numel():
        return out
    compiler = _nvcc()
    capability = torch.cuda.get_device_capability(wg.device)
    if not compiler or capability < (7, 5):
        raise RuntimeError("MoE scale search requires SM75 or newer and nvcc")
    lib = _compile(compiler, capability)
    with torch.cuda.device(wg.device):
        stream = torch.cuda.current_stream(wg.device)
        wg = wg.resolve_neg()
        # Contiguous views can start at a nonzero, non-float4-aligned offset.
        if wg.data_ptr() % 16:
            wg = wg.clone()
        args = [wg, *(t.resolve_neg().contiguous() for t in (rms, cand, centroids))]
        for value in args:
            value.record_stream(stream)
        error = lib.rq_moe_scale(
            *(t.data_ptr() for t in args),
            out.data_ptr(),
            out.numel(),
            centroids.numel(),
            stream.cuda_stream,
        )
        if error:
            raise RuntimeError(f"MoE scale CUDA launch failed: {error.decode('utf-8', 'replace')}")
    return out
