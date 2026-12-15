"""Opt-in direct W3/W4 routed inference for Qwen4-35B-A3B packed experts."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .linear import QuantLinear
from .rotate import RandomizedHadamard
from .scalar_cuda import _layout
from .trit_cuda import _nvcc

_SOURCE = Path(__file__).with_name("moe_kernel.cu")
_WIDTH, _INNER, _TOP_K = 2048, 512, 8
# Keep scratch bounded even for longer prompts. Each slot uses 3072 FP32 values.
_TILE = 256


def route(x, router):
    """Apply the Qwen4 router and renormalize its eight selected probabilities."""
    probs = F.linear(x, router).softmax(-1)
    scores, ids = probs.topk(_TOP_K, dim=-1)
    return ids, scores / scores.sum(-1, keepdim=True)


def shared(x, fixed):
    """Apply the protected shared expert and its sigmoid gate."""
    down, gate, up, switch = fixed
    z = F.silu(F.linear(x, gate)) * F.linear(x, up)
    return F.linear(x, switch).sigmoid() * F.linear(z, down)


@cache
def _compile(compiler, capability):
    arch = f"sm_{capability[0]}{capability[1]}"
    with TemporaryDirectory(prefix="rotquant-moe-") as folder:
        library = Path(folder, "libmoe.so")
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
            raise RuntimeError(f"MoE CUDA build failed for {arch}: {exc.stderr}") from exc
        lib = ctypes.CDLL(str(library))
    lib.rq_moe.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.rq_moe.restype = ctypes.c_char_p
    lib.rq_moe_split.argtypes = lib.rq_moe.argtypes
    lib.rq_moe_split.restype = ctypes.c_char_p
    return lib


def _projection(layer, rows, width):
    if (
        not isinstance(layer, QuantLinear)
        or layer.bias is not None
        or layer.fallback
        or layer.activation_bits is not None
        or layer.lora_A is not None
        or layer._log_scale_multiplier is not None
        or type(layer.act_rotation) is not RandomizedHadamard
        or layer.act_rotation.block != 128
        or layer.act_rotation.dim != width
        or layer.in_features != width
        or layer.out_features != rows
    ):
        raise ValueError("expected bias-free packed Qwen4 projections with signed FWHT128")
    q = layer.qweight
    signs = layer.act_rotation.signs
    if (
        _layout(q, width)
        or q.out_features != rows
        or q.packed.bits not in (3, 4)
        or signs.dtype != torch.int8
        or signs.shape != (width,)
        or signs.device.type != "cpu"
        or not ((signs == 1) | (signs == -1)).all()
    ):
        raise ValueError("invalid W3/W4 expert layout")
    return q, signs


def _pack(experts):
    """Validate host tensors and retain their original packed bytes, including affine scales."""
    if not 8 <= len(experts) <= 256:
        raise ValueError("expected 8–256 routed experts")
    chunks, descriptors = [], []
    size = 0

    def append(t):
        nonlocal size
        if t is None:
            return 0
        if t.device.type != "cpu" or t.layout != torch.strided or size % t.element_size():
            raise ValueError("expected aligned CPU expert tensors")
        start = size
        chunks.append(t.detach().resolve_neg().contiguous().view(torch.uint8).reshape(-1))
        size += t.nbytes
        return start

    for expert in experts:
        if len(expert) != 2:
            raise ValueError("each expert needs gate_up and down projections")
        for layer, (rows, width) in zip(
            expert, ((2 * _INNER, _WIDTH), (_WIDTH, _INNER)), strict=True
        ):
            q, signs = _projection(layer, rows, width)
            # Both affine arrays have the same number of half elements, so
            # the next codebook stays 4-byte aligned even for odd block counts.
            descriptors.append(
                [
                    append(q.packed.data),
                    append(q.scales),
                    append(q.scale_offsets),
                    append(q.scale_steps),
                    append(q.codebook.centroids),
                    append(signs),
                    q.packed.bits,
                    q.scale_quant_group_size if q.scale_bits_main == 8 else 0,
                ]
            )
    return torch.cat(chunks), torch.tensor(descriptors, dtype=torch.int32, device="cpu")


def _check_inputs(x, ids, scores, device):
    if (
        x.dtype != torch.float32
        or x.ndim != 2
        or x.shape[1] != _WIDTH
        or not len(x)
        or ids.dtype != torch.int64
        or ids.shape != (len(x), _TOP_K)
        or scores.dtype != torch.float32
        or scores.shape != ids.shape
    ):
        raise ValueError("expected FP32 [tokens,2048], int64 IDs and FP32 scores [tokens,8]")
    if any(t.device != device or t.layout != torch.strided for t in (x, ids, scores)):
        raise ValueError("routed inputs must be strided tensors on the expert device")


class FusedExperts:
    """Immutable device copy of a CPU PackedMoE's expert pairs, without its router or shared MLP.

    Call with FP32 hidden rows, top-8 int64 IDs and their normalized FP32 scores.
    Returns the routed FP32 output only. Invalid device IDs produce a NaN row.
    No device-to-host routing or dense weight reconstruction is performed.
    """

    def __init__(self, packed_moe, device="cuda"):
        device = torch.device(device)
        if device.type != "cuda" or not sys.platform.startswith("linux") or not torch.version.cuda:
            raise RuntimeError("FusedExperts requires Linux with NVIDIA CUDA")
        compiler = _nvcc()
        capability = torch.cuda.get_device_capability(device)
        if not compiler or capability < (7, 5):
            raise RuntimeError("FusedExperts requires SM75 or newer and nvcc")
        data, descriptors = _pack(packed_moe.experts)
        self._lib = _compile(compiler, capability)
        self._data = data.to(device)
        self._descriptors = descriptors.to(device)
        self.device = self._data.device

    @property
    def nbytes(self):
        """Packed tensor bytes and on-device projection descriptors, excluding scratch."""
        return self._data.nbytes + self._descriptors.nbytes

    @torch.no_grad()
    def __call__(self, x, ids, scores):
        _check_inputs(x, ids, scores, self.device)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            x, ids, scores = (t.resolve_neg().contiguous() for t in (x, ids, scores))
            result = torch.empty_like(x)
            scratch = x.new_empty((min(len(x), _TILE), _TOP_K, _WIDTH + 2 * _INNER))
            for tensor in (self._data, self._descriptors, x, ids, scores):
                tensor.record_stream(stream)
            split = getattr(self, "split_projections", False)
            launch = self._lib.rq_moe_split if split else self._lib.rq_moe
            for start in range(0, len(x), _TILE):
                error = launch(
                    self._data.data_ptr(),
                    self._descriptors.data_ptr(),
                    x[start:].data_ptr(),
                    ids[start:].data_ptr(),
                    scores[start:].data_ptr(),
                    scratch.data_ptr(),
                    result[start:].data_ptr(),
                    len(self._descriptors) // (3 if split else 2),
                    min(_TILE, len(x) - start),
                    stream.cuda_stream,
                )
                if error:
                    raise RuntimeError(
                        f"MoE CUDA launch failed: {error.decode('utf-8', 'replace')}"
                    )
            return result


class FusedMoE:
    """Standalone Qwen4 MLP with packed routed experts and an FP32 router and shared path."""

    def __init__(self, packed_moe, device="cuda"):
        router, fixed = packed_moe.router, packed_moe.shared
        size = _WIDTH * _INNER
        if (
            router.shape != (len(packed_moe.experts), _WIDTH)
            or fixed.shape != (3 * size + _WIDTH,)
            or any(
                t.device.type != "cpu"
                or t.dtype not in (torch.bfloat16, torch.float32)
                or t.layout != torch.strided
                or not torch.isfinite(t).all()
                for t in (router, fixed)
            )
        ):
            raise ValueError("expected finite CPU Qwen4 router and shared expert tensors")
        self.experts = FusedExperts(packed_moe, device=device)
        self.device = self.experts.device
        self.router = router.detach().to(self.device, torch.float32).contiguous()
        weights = fixed.detach().to(self.device, torch.float32).contiguous()
        down, gate, up, switch = weights.split([size, size, size, _WIDTH])
        self.fixed = (
            down.view(_WIDTH, _INNER),
            gate.view(_INNER, _WIDTH),
            up.view(_INNER, _WIDTH),
            switch.view(1, _WIDTH),
        )

    @property
    def nbytes(self):
        """Total persistent device tensor bytes, including the packed expert descriptors."""
        return self.experts.nbytes + self.router.nbytes + sum(t.nbytes for t in self.fixed)

    @torch.no_grad()
    def __call__(self, x):
        if (
            x.device != self.device
            or x.layout != torch.strided
            or x.dtype != torch.float32
            or x.shape[-1:] != (_WIDTH,)
            or not x.numel()
        ):
            raise ValueError("expected nonempty FP32 [...,2048] input on the expert device")
        with torch.autocast("cuda", enabled=False):
            rows = x.reshape(-1, _WIDTH)
            ids, scores = route(rows, self.router)
            return (self.experts(rows, ids, scores) + shared(rows, self.fixed)).reshape_as(x)
