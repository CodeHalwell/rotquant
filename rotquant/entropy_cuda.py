"""Native CUDA dispatch for pagewise Huffman expansion and fused decode."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from .entropy_pages import geometry
from .rotate import RandomizedHadamard, _fast_hadamard_disabled, _fht_cuda
from .trit_cuda import _nvcc

# IDs match Decoder in entropy_cuda.cu and never enter checkpoint metadata.
COMPACT = {"mask256x2": 6, "pair64x2": 7}
LONG = {"long13_128x2": 8, "long13_256x2": 9}
VARIANTS = {
    "auto": -1,
    "previous": -2,
    "baseline": 0,
    "words_col": 1,
    "packed256": 3,
    "ahead64": 4,
    "warp64": 5,
    **COMPACT,
    **LONG,
}
_VARIANT = ContextVar("rotquant_entropy_cuda_variant", default=VARIANTS["auto"])
_GRAPH_WARMUPS = ContextVar("rotquant_entropy_graph_warmups", default=None)
_GRAPH_PAIRS = ContextVar("rotquant_entropy_graph_pairs", default=None)


@contextmanager
def graph_capture(*, precompute_pairs=False):
    """Allow capture of fused projections warmed eagerly in this context.

    Warm each shape before capture. Keep model state and graph inputs alive
    at their original addresses until the last replay. If precomputing, keep
    the yielded table dictionary alive too and freeze the Huffman tables.
    """
    pairs = {}
    token = _GRAPH_WARMUPS.set({})
    pair_token = _GRAPH_PAIRS.set(pairs if precompute_pairs else None)
    try:
        yield pairs
    finally:
        _GRAPH_PAIRS.reset(pair_token)
        _GRAPH_WARMUPS.reset(token)


def pair_table_bytes(pairs):
    """Additional device bytes retained by an opt-in graph session."""
    return sum(t.nbytes for t in pairs.values())


def _prepared_pairs(layer, decoder, runtime, capturing):
    tables = _GRAPH_PAIRS.get()
    if tables is None or not _fast_eligible(layer):
        return None
    if decoder == COMPACT["pair64x2"] and layer.table.numel() == 256:
        width = 12
    elif decoder in LONG.values():
        width = 13
    else:
        return None
    table = layer.table
    key = (table.device, table.data_ptr(), table.numel(), width)
    if key not in tables:
        if capturing:
            raise RuntimeError("pair table requires eager warm-up before capture")
        out = table.new_empty((1 << width,))
        stream = torch.cuda.current_stream(table.device)
        table.record_stream(stream)
        error = runtime.rq_prepare_pairs(
            table.data_ptr(), table.numel(), out.data_ptr(), width, stream.cuda_stream
        )
        if error:
            raise RuntimeError(
                f"Huffman pair preparation failed: {error.decode('utf-8', 'replace')}"
            )
        tables[key] = out
    return tables[key]


def _graph_key(layer, value, decoder):
    tensors = (*layer.buffers(), *layer.parameters())
    addresses = tuple((t.data_ptr(), t.dtype, t.shape, t.stride()) for t in tensors)
    return layer, value.device, value.dtype, value.shape, value.stride(), decoder, addresses


def _fast_eligible(layer):
    """Four complete groups per page and aligned word loads."""
    return (
        layer.kind == "scalar"
        and layer.bits <= 6
        and layer.in_features % 512 == 0
        and layer.out_features % 32 == 0
        and layer.in_features // 512 * layer.out_features < 1 << 30
        and layer.payload.data_ptr() % 4 == 0
    )


def _compact_eligible(layer):
    return _fast_eligible(layer) and layer.table.numel() == 256


def _previous_variant(layer, dtype, capability, fused):
    """SM75 selection from the Qwen gate, recurrent and down projection sweeps."""
    if capability != (7, 5) or dtype != torch.float16:
        return "baseline"
    if layer.in_features % 128 or layer.out_features % 32:
        return "baseline"
    if layer.bits > 6:
        return "baseline"
    if not fused:
        return "warp64"
    if layer.kind == "ptq1_0":
        pages = layer.out_features * ((layer.in_features + 1023) // 1024)
        return "words_col" if pages >= 16384 else "baseline"
    # The gate and down projections have 46,080 independent pages each.
    # Fewer resident CTAs favoured larger blocks on the 20,480-page layer.
    pages = layer.out_features * ((layer.in_features + 511) // 512)
    return "ahead64" if pages >= 32768 else "packed256"


def _tuned_variant(layer, dtype, capability, fused):
    previous = _previous_variant(layer, dtype, capability, fused)
    if previous in ("ahead64", "packed256") and _fast_eligible(layer):
        if layer.table.numel() == 256:
            return "pair64x2" if previous == "ahead64" else "mask256x2"
        return "long13_128x2" if previous == "ahead64" else "long13_256x2"
    return previous


@contextmanager
def variant(name):
    """Override the decoder for a bounded parity or timing comparison."""
    if name not in VARIANTS:
        raise ValueError(f"unknown entropy kernel {name!r}")
    token = _VARIANT.set(VARIANTS[name])
    try:
        yield
    finally:
        _VARIANT.reset(token)


@cache
def _compile(compiler, capability):
    arch = f"sm_{capability[0]}{capability[1]}"
    with TemporaryDirectory(prefix="rotquant-huffman-") as folder:
        path = Path(folder, "huffman.so")
        command = [
            compiler,
            "-std=c++17",
            "-O3",
            "--shared",
            "-Xcompiler=-fPIC",
            f"-arch={arch}",
            str(Path(__file__).with_suffix(".cu")),
            "-o",
            str(path),
        ]
        try:
            subprocess.run(command, cwd=folder, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Huffman CUDA build failed for {arch}: {exc.stderr}") from exc
        runtime = ctypes.CDLL(str(path))
    runtime.rq_entropy_linear.argtypes = (
        [ctypes.c_void_p] * 13 + [ctypes.c_int] * 10 + [ctypes.c_void_p]
    )
    runtime.rq_entropy_linear.restype = ctypes.c_char_p
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    runtime.rq_prepare_pairs.argtypes = [ptr, integer, ptr, integer, ptr]
    runtime.rq_prepare_pairs.restype = ctypes.c_char_p
    return runtime


def supported(x):
    return (
        x.is_cuda
        and torch.version.cuda
        and sys.platform.startswith("linux")
        and x.dtype in (torch.float16, torch.float32)
        and not torch.is_autocast_enabled("cuda")
        and not torch.is_grad_enabled()
        and torch.cuda.get_device_capability(x.device) >= (7, 5)
        and _nvcc() is not None
    )


def _rotate_inputs(layer, value, width):
    rotation = layer.act_rotation
    raw = signs = None
    if (
        type(rotation) is RandomizedHadamard
        and rotation.block == 128
        and width % 128 == 0
        and 0 < value.numel() // 128 < 2**31 - 4
        and (_fht_cuda is None or _fast_hadamard_disabled())
    ):
        raw = value.resolve_neg().contiguous()
        rotated = torch.empty_like(raw)
        signs = rotation.signs
    else:
        rotated = rotation.cached_rotate_activation(value)
    return rotated, raw, signs


def _launch(layer, tensors, width, rows, raw, rotated, decoder, runtime):
    stream = torch.cuda.current_stream(rotated.device)
    for t in tensors:
        if t is not None:
            t.record_stream(stream)
    error = runtime.rq_entropy_linear(
        *(t.data_ptr() if t is not None else None for t in tensors),
        width,
        rows,
        layer.scale_quant_group_size,
        layer.payload.numel(),
        layer.table.numel(),
        layer.centroids.numel() if layer.centroids is not None else 0,
        int(rotated.dtype == torch.float16),
        rotated.device.index,
        raw.numel() // 128 if raw is not None else 0,
        decoder,
        stream.cuda_stream,
    )
    if error:
        raise RuntimeError(f"Huffman kernel launch failed: {error.decode('utf-8', 'replace')}")


def _finish(layer, rotated, dst, fused, pages, rows):
    bias = None if layer.bias is None else layer.bias.to(rotated.dtype)
    if not fused:
        return F.linear(rotated, dst, bias)
    y = dst[:, 0] if pages == 1 else dst.sum(-1)
    if bias is not None:
        y += bias.float()
    return y.to(rotated.dtype).reshape(*rotated.shape[:-1], rows)


def project(layer, value, fused):
    """Fuse entropy decoding directly into GEMV, or decode once for prefill GEMM."""
    with torch.cuda.device(value.device):
        capturing = torch.cuda.is_current_stream_capturing()
        warmups = _GRAPH_WARMUPS.get() if fused else None
        if capturing and warmups is None:
            raise RuntimeError("Huffman kernels require eager execution")
        rows, width = layer.out_features, layer.in_features
        layer._check_layout(value.device)
        capability = torch.cuda.get_device_capability(value.device)
        decoder = _VARIANT.get()
        if decoder == VARIANTS["auto"]:
            decoder = VARIANTS[_tuned_variant(layer, value.dtype, capability, fused)]
        elif decoder == VARIANTS["previous"]:
            decoder = VARIANTS[_previous_variant(layer, value.dtype, capability, fused)]
        key = _graph_key(layer, value, decoder) if warmups is not None else None
        if capturing and key not in warmups:
            raise RuntimeError("Huffman projection requires matching eager warm-up before capture")
        runtime = warmups[key] if capturing else _compile(_nvcc(), capability)
        rotated, raw, signs = _rotate_inputs(layer, value, width)
        _, pages, _ = geometry(rows, (width + 127) // 128, layer.kind == "ptq1_0")
        x = rotated.resolve_neg().contiguous() if fused else None
        dst = (
            rotated.new_empty((rows, pages), dtype=torch.float32)
            if fused
            else rotated.new_empty((rows, width))
        )
        tensors = (
            layer.payload,
            layer.offsets,
            layer.table,
            layer.scales,
            layer.scale_offsets,
            layer.scale_steps,
            layer.centroids,
            x,
            dst,
            raw,
            rotated if raw is not None else None,
            signs,
            _prepared_pairs(layer, decoder, runtime, capturing),
        )
        _launch(layer, tensors, width, rows, raw, rotated, decoder, runtime)
        result = _finish(layer, rotated, dst, fused, pages, rows)
        if warmups is not None and not capturing:
            warmups[key] = runtime
        return result
