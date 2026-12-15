"""Opt-in packed attention for one-token Qwen decode on CUDA.

A descriptor identifies the original tensors of each page. Full pages are
immutable in a RotatedKVLayer. Keep their host descriptor bytes until reset
or stream change, refreshing only the partial page and exact tiers on append.
"""

from __future__ import annotations

import ctypes
import struct
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ._internal import storage_scales
from .kv_adaptive import AdaptiveKVConfig
from .pack import PackedTensor
from .quantize import QuantizedWeight
from .trit_cuda import _nvcc

_SOURCE = Path(__file__).with_name("kv_kernel.cu")
_MODE = ContextVar("rotquant_fused_kv", default=None)
_ROW = struct.Struct("=10q")


@contextmanager
def fused_kv(*, strict=False, backend="auto", fuse_writes=True, replay=False):
    """Use fused decode on supported inputs and count dispatches by backend.

    The default is native CUDA on SM75 and newer. Request Triton explicitly
    on SM75+. Compilation and launch failures always propagate. Unsupported
    inputs take the reference path unless strict mode is requested.
    Native CUDA also fuses code assignment with packing on cache writes.
    Set fuse_writes=False to retain the reference writer for diagnostics.
    Set replay=True to unpack one page at a time on CUDA and use the exact
    PyTorch attention reductions. CUDA counts then cover rotation and unpacking.
    """
    if type(strict) is not bool:
        raise TypeError("strict must be a bool")
    if type(fuse_writes) is not bool:
        raise TypeError("fuse_writes must be a bool")
    if type(replay) is not bool:
        raise TypeError("replay must be a bool")
    if replay and backend == "triton":
        raise ValueError("KV replay requires native CUDA")
    if backend not in ("auto", "cuda", "triton"):
        raise ValueError("backend must be auto, cuda or triton")
    stats = {"cuda": 0, "triton": 0, "fallback": 0}
    token = _MODE.set((backend, strict, stats, fuse_writes, replay))
    try:
        yield stats
    finally:
        _MODE.reset(token)


@cache
def _compile(compiler, capability):
    arch = f"sm_{capability[0]}{capability[1]}"
    with TemporaryDirectory(prefix="rotquant-kv-") as folder:
        library = Path(folder, "libkv.so")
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
            raise RuntimeError(f"KV CUDA build failed for {arch}: {exc.stderr}") from exc
        runtime = ctypes.CDLL(str(library))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    runtime.rq_kv_rotate.argtypes = [ptr] * 3 + [integer] * 4 + [ptr]
    runtime.rq_kv_pack.argtypes = [ptr] * 4 + [integer] * 3 + [ptr]
    runtime.rq_kv_unpack.argtypes = [ptr, ptr, integer, integer, ptr]
    runtime.rq_kv_unpack.restype = ctypes.c_char_p
    runtime.rq_kv_decode.argtypes = [ptr] * 5 + [integer] * 6 + [ctypes.c_float, ptr]
    runtime.rq_kv_rotate.restype = runtime.rq_kv_pack.restype = runtime.rq_kv_decode.restype = (
        ctypes.c_char_p
    )
    return runtime


def _unsupported(layer, query, mask, backend):
    if not query.is_cuda or not torch.version.cuda or not sys.platform.startswith("linux"):
        return "requires Linux with NVIDIA CUDA"
    if not layer.is_initialized or layer.pending_middle or not layer.length:
        return "requires a populated cache"
    if (
        query.device != layer.device
        or query.dtype not in (torch.float16, torch.float32)
        or layer.dtype not in (torch.float16, torch.float32)
        or query.is_neg()
        or query.layout != torch.strided
        or mask is not None
        and mask.device != query.device
    ):
        return "requires colocated FP16/FP32 states, query and optional mask"
    if (
        layer.dim not in (64, 128, 256)
        or layer.config.group_size not in (32, 64, 128)
        or layer.dim % layer.config.group_size
        or not 1 <= layer.page_size <= 256
        or not 1 <= query.shape[0] * query.shape[1] <= 65535
        or layer.length >= 2**31
    ):
        return "requires head dim 64/128/256, aligned groups 32/64/128 and pages up to 256"
    if not isinstance(layer.config, AdaptiveKVConfig) and any(
        layer.config.bits_for(value=v) not in (2, 3, 4) for v in (True, False)
    ):
        return "requires 2/3/4-bit K and V"
    if backend == "triton":
        from .kv_triton import is_available

        if not is_available(query.device):
            return "requires Triton on SM75 or newer"
    elif torch.cuda.get_device_capability(query.device) < (7, 5) or not _nvcc():
        return "requires SM75 or newer and nvcc"
    return None


def _check(value, device, dtype, shape):
    if (
        value.device != device
        or value.dtype != dtype
        or value.shape != shape
        or not value.is_contiguous()
        or value.is_neg()
        or value.is_conj()
    ):
        raise ValueError("invalid CUDA KV tensor storage")


def _launch(fn, tensors, stream, *dimensions):
    for tensor in tensors:
        if tensor is not None:
            tensor.record_stream(stream)
    error = fn(
        *(t.data_ptr() if t is not None else None for t in tensors),
        *dimensions,
        stream.cuda_stream,
    )
    if error:
        raise RuntimeError(f"KV CUDA launch failed: {error.decode('utf-8', 'replace')}")


def pack_rows(quantizer, rotation, rows):
    """Rotate and pack a Gaussian page with the reference RMS and stored scales."""
    mode = _MODE.get()
    count, width = rows.shape
    bits, group = quantizer.cfg.bits, quantizer.cfg.group_size
    if (
        mode is None
        or mode[0] == "triton"
        or not mode[3]
        or not rows.is_cuda
        or not torch.version.cuda
        or not sys.platform.startswith("linux")
        or width not in (64, 128, 256)
        or rows.numel() >= 2**31 - 128
        or bits not in (2, 3, 4)
        or group not in (32, 64, 128)
        or width % group
        or torch.cuda.get_device_capability(rows.device) < (7, 5)
        or not _nvcc()
    ):
        return quantizer.quantize_weight(rotation.rotate_activation(rows.float()))
    device = rows.device
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("fused KV writes do not support CUDA graph capture")
        runtime = _compile(_nvcc(), torch.cuda.get_device_capability(device))
        stream = torch.cuda.current_stream(device)
        rows = _rotate(runtime, stream, rotation, rows)
        _check(rows, device, torch.float32, (count, width))
        # Non-finite rows and overflows produce non-finite RMS scales and are
        # rejected by storage_scales before any packed bytes are published.
        scales = storage_scales(quantizer.select_scales(rows), 16)
        bounds = quantizer.codebook._bounds
        _check(scales, device, torch.float16, (count, width // group))
        _check(bounds, device, torch.float32, ((1 << bits) - 1,))
        data = torch.empty(rows.numel() * bits // 32, device=device, dtype=torch.int32)
        _launch(
            runtime.rq_kv_pack,
            (rows, scales, bounds, data),
            stream,
            bits,
            group.bit_length() - 1,
            rows.numel(),
        )
        return QuantizedWeight(
            packed=PackedTensor(data, (rows.numel(),), bits, rows.numel()),
            scales=scales,
            codebook=quantizer.codebook,
            group_size=group,
            out_features=count,
            in_features=width,
            scale_bits_main=16.0,
        )


def _rotate(runtime, stream, rotation, value, inverse=False):
    value = value.float().contiguous()
    if runtime is None:
        fn = rotation.inverse_activation if inverse else rotation.rotate_activation
        return fn(value).contiguous()
    dim = value.shape[-1]
    _check(rotation.signs, value.device, torch.int8, (dim,))
    block = rotation.block
    if block < 1 or block & (block - 1) or dim % block:
        raise ValueError("invalid CUDA KV rotation")
    output = torch.empty_like(value)
    _launch(
        runtime.rq_kv_rotate,
        (value, rotation.signs, output),
        stream,
        value.numel() // dim,
        dim,
        block,
        int(inverse),
    )
    return output


def _packed_row(layer, pair, tokens, start, stream):
    rows = tokens * layer.batch * layer.heads
    width, group = layer.dim, layer.config.group_size
    columns = []
    for weight in pair:
        bits = weight.packed.bits
        if (
            bits not in (2, 3, 4)
            or weight.in_features != width
            or weight.out_features != rows
            or weight.group_size != group
            or weight.scale_group_size not in (None, group)
            or weight.residual_packed is not None
        ):
            raise ValueError("invalid CUDA KV page")
        codes, scales, book = weight.packed.data, weight.scales, weight.codebook.centroids
        _check(codes, layer.device, torch.int32, (rows * width * bits // 32,))
        _check(scales, layer.device, torch.float16, (rows, width // group))
        _check(book, layer.device, torch.float32, (1 << bits,))
        if stream is not None:
            for tensor in (codes, scales, book):
                tensor.record_stream(stream)
        columns.append((bits, codes.data_ptr(), scales.data_ptr(), book.data_ptr()))
    # Interleave key/value fields. The final two columns bind the mask offset.
    return _ROW.pack(*(x for pair in zip(*columns) for x in pair), tokens, start)


def _packed_rows(layer, sinks, middle, stream):
    page_size = layer.page_size
    full, partial = divmod(middle, page_size)
    if middle < 0 or full + bool(partial) != len(layer.pages):
        raise ValueError("invalid CUDA KV page count")
    identity = (id(layer), id(layer.pages), stream.cuda_stream if stream is not None else None)
    cache = layer._cuda_descriptors
    if cache is None or cache[0] != identity:
        cache = layer._cuda_descriptors = (identity, bytearray())
    rows = cache[1]
    for i in range(len(rows) // _ROW.size, full):
        start = sinks + page_size * i
        rows.extend(_packed_row(layer, layer.pages[i], page_size, start, stream))
    if partial:
        tail = _packed_row(layer, layer.pages[-1], partial, sinks + full * page_size, stream)
        return rows + tail
    return rows


def _table(layer, stream, runtime):
    """Return descriptors and keep rotated, bounded exact rows live through launch."""
    raw = bytearray()
    keep = []

    def exact(pair, start):
        if pair is None:
            return 0
        count = pair[0].shape[2]
        for t in range(0, count, layer.page_size):
            size = min(count - t, layer.page_size)
            for rotation, x in zip(layer.rotations, pair):
                part = x[:, :, t : t + size].movedim(2, 0)
                keep.append(_rotate(runtime, stream, rotation, part))
            raw.extend(
                _ROW.pack(
                    0, 0, keep[-2].data_ptr(), keep[-1].data_ptr(), 0, 0, 0, 0, size, start + t
                )
            )
        return count

    sinks = exact(layer.sinks, 0)
    recent = layer.recent[0].shape[2] if layer.recent is not None else 0
    raw.extend(_packed_rows(layer, sinks, layer.length - sinks - recent, stream))
    exact(layer.recent, layer.length - recent)
    table = torch.frombuffer(raw, dtype=torch.int64).view(-1, 10)
    if layer.device.type == "cuda":
        table = table.pin_memory().to(layer.device, non_blocking=True)
    return table, keep


def _mask(mask, q, length):
    if mask is None:
        return None
    if mask.dtype == torch.bool:
        bias = torch.zeros_like(mask, dtype=torch.float32).masked_fill_(~mask, -torch.inf)
    else:
        bias = mask.float().masked_fill(mask == torch.finfo(mask.dtype).min, -torch.inf)
    b, h, g, _ = q.shape
    return bias.expand(b, h * g, 1, length).contiguous().view(b, h, g, length)


def _replay(layer, query, scaling, mask, runtime, stream):
    sinks = 0 if layer.sinks is None else layer.sinks[0].shape[2]
    recent = 0 if layer.recent is None else layer.recent[0].shape[2]
    raw = _packed_rows(layer, sinks, layer.length - sinks - recent, stream)
    if raw:
        table = torch.frombuffer(raw, dtype=torch.int64).view(-1, 10)
        table = table.pin_memory().to(query.device, non_blocking=True)

    def rotate(rotation, x, inverse=False):
        return _rotate(runtime, stream, rotation, x, inverse)

    def unpack(index, page):
        rows = page[0].out_features
        if rows * layer.dim >= 2**31:
            raise ValueError("KV replay page exceeds 32-bit indexing")
        pair = torch.empty((2, rows, layer.dim), device=query.device, dtype=torch.float32)
        _launch(
            runtime.rq_kv_unpack,
            (table[index], pair),
            stream,
            layer.config.group_size.bit_length() - 1,
            rows * layer.dim,
        )
        return pair.view(2, -1, layer.batch, layer.heads, layer.dim).movedim(1, 3).unbind(0)

    return layer._reduce(query, scaling, mask, unpack=unpack, rotate=rotate)


def _run(layer, query, scaling, mask, backend, replay):
    device = query.device
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("fused KV cannot capture dynamic page descriptors in a CUDA graph")
    stream = torch.cuda.current_stream(device)
    runtime = (
        None if backend == "triton" else _compile(_nvcc(), torch.cuda.get_device_capability(device))
    )
    if replay:
        return _replay(layer, query, scaling, mask, runtime, stream)
    q = _rotate(runtime, stream, layer.rotations[0], query).view(
        layer.batch, layer.heads, -1, layer.dim
    )
    bias = _mask(mask, q, layer.length)
    table, keep = _table(layer, stream, runtime)
    if runtime is None:
        from .kv_triton import attend

        out = attend(q, table, float(scaling), layer.config.group_size, layer.page_size, bias)
    else:
        pages = table.size(0)
        partials = q.new_empty((layer.batch * query.shape[1], pages, layer.dim + 2))
        out = torch.empty_like(q)
        _launch(
            runtime.rq_kv_decode,
            (q, table, bias, partials, out),
            stream,
            layer.batch * layer.heads,
            q.shape[2],
            pages,
            layer.dim,
            layer.config.group_size.bit_length() - 1,
            layer.length,
            float(scaling),
        )
    del keep
    return _rotate(runtime, stream, layer.rotations[1], out, True).reshape_as(query).to(query.dtype)


def attend_if_enabled(layer, query, scaling, mask):
    mode = _MODE.get()
    if mode is None:
        return None
    backend, strict, stats, _, replay = mode
    reason = _unsupported(layer, query, mask, backend)
    if reason:
        if strict:
            raise RuntimeError(f"fused KV disabled: {reason}")
        stats["fallback"] += 1
        return None
    with torch.cuda.device(query.device):
        value = _run(layer, query, scaling, mask, backend, replay)
    stats["triton" if backend == "triton" else "cuda"] += 1
    return value
