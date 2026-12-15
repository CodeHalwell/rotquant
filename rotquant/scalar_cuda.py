"""Opt-in packed scalar projections. The portable path is the correctness oracle."""

from __future__ import annotations

import copy
import ctypes
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .codebooks import ScalarCodebook
from .rotate import RandomizedHadamard, _fast_hadamard_disabled, _fht_cuda
from .trit_cuda import _nvcc

_SOURCE = Path(__file__).with_name("scalar_kernel.cu")
_MODE = ContextVar("rotquant_fused_scalar", default=None)
_HEAD_CACHE = ContextVar("rotquant_cached_head", default=None)
_HEAD = ContextVar("rotquant_scalar_head_variant", default="baseline")


@contextmanager
def head_variant(name):
    """Select the W6 head experiment within an existing fused inference session.

    Only single-token FP16 dense-equivalent CUDA projections are eligible.
    The table of chunk pointers is shared with the baseline. Warm the table
    on the capture stream before recording a graph. "w6" also trusts generated
    single-token IDs after the first head call. Out-of-bounds device IDs
    produce NaNs without reading a row. Use "w6-head" for checked input IDs.
    """
    if name not in ("baseline", "w6", "w6-head"):
        raise ValueError("head variant must be baseline, w6 or w6-head")
    token = _HEAD.set(name)
    try:
        yield
    finally:
        _HEAD.reset(token)


@contextmanager
def fused_scalar(*, strict=False, backend="auto", replay=False):
    """Select packed scalar kernels and count linear/head calls.

    Auto uses native CUDA (including SM75). Explicit Triton requires its
    optional package on SM75+. In strict mode an unsupported call raises.
    Replay uses CUDA to reconstruct one temporary FP16 layer or head chunk
    at a time, then uses the portable path's exact F.linear call. It targets
    the pure Torch FWHT. Compiler and launch failures always propagate.
    """
    if type(strict) is not bool:
        raise TypeError("strict must be a bool")
    if backend not in ("auto", "cuda", "triton"):
        raise ValueError("backend must be auto, cuda or triton")
    if type(replay) is not bool:
        raise TypeError("replay must be a bool")
    if replay and backend == "triton":
        raise ValueError("replay requires the native CUDA backend")
    stats = {"linear": 0, "head": 0, "cuda": 0, "triton": 0, "fallback": 0}
    token = _MODE.set((strict, backend, stats, {}, replay))
    try:
        yield stats
    finally:
        _MODE.reset(token)


def move_book(book, device):
    """Keep the FP32 lookup table resident without moving other owners' tables."""
    if not isinstance(book, ScalarCodebook) or book.centroids.device == device:
        return book
    result = copy.copy(book)
    result.centroids = book.centroids.to(device)
    return result


@cache
def _compile(compiler, capability):
    arch = f"sm_{capability[0]}{capability[1]}"
    with TemporaryDirectory(prefix="rotquant-scalar-") as folder:
        library = Path(folder, "libscalar.so")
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
            raise RuntimeError(f"scalar CUDA build failed for {arch}: {exc.stderr}") from exc
        runtime = ctypes.CDLL(str(library))
    runtime.rq_scalar.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 11 + [ctypes.c_void_p]
    runtime.rq_scalar.restype = ctypes.c_char_p
    runtime.rq_lookup_w6.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    runtime.rq_lookup_w6.restype = ctypes.c_char_p
    runtime.rq_cached_head.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    runtime.rq_cached_head.restype = ctypes.c_char_p
    return runtime


def _layout(q, width):
    """Validate every allocation addressed by the raw CUDA or Triton kernel."""
    p, rows = q.packed, q.out_features
    if (
        not isinstance(q.codebook, ScalarCodebook)
        or p.bits not in (2, 3, 4, 5, 6, 8)
        or q.group_size != 128
        or q.scale_group_size not in (None, 128)
        or q.scale_bits_main not in (8, 16)
        or q.scales is None
        or q.sketch is not None
        or q.residual_packed is not None
    ):
        return "requires g128 scalar codes with FP16 or affine u8 scales and no residual"
    p.validate()
    if (
        type(rows) is not int
        or not 0 < rows < 2**31 - 32
        or q.in_features != width
        or width % 128
        or not 0 < width < 2**31
        or p.numel != rows * width
        or q.scales.shape != (rows, width // 128)
        or q.codebook.centroids.dtype != torch.float32
        or q.codebook.centroids.shape != (1 << p.bits,)
        or type(q.scale_quant_group_size) is not int
        or not 0 < q.scale_quant_group_size < 2**31
    ):
        raise ValueError("invalid packed scalar layout")
    if q.scale_bits_main == 8:
        expected = (q.scales.numel() + q.scale_quant_group_size - 1) // q.scale_quant_group_size
        if q.scales.dtype != torch.uint8 or any(
            t is None or t.dtype != torch.float16 or t.shape != (expected,)
            for t in (q.scale_offsets, q.scale_steps)
        ):
            raise ValueError("invalid affine scalar scale layout")
    elif (
        q.scales.dtype != torch.float16 or q.scale_offsets is not None or q.scale_steps is not None
    ):
        raise ValueError("invalid FP16 scalar scale layout")
    return None


def _unsupported(module, x, head, backend, replay=False):
    if not head and (
        module.fallback
        or module.activation_bits is not None
        or module.lora_A is not None
        or module._log_scale_multiplier is not None
    ):
        return "dense fallback, activation quantization, adapters and scale training are excluded"
    if torch.is_grad_enabled():
        return "requires no_grad or inference_mode"
    if not x.is_cuda or not torch.version.cuda or not sys.platform.startswith("linux"):
        return "requires Linux with NVIDIA CUDA"
    if x.dtype not in (torch.float16, torch.float32) or torch.is_autocast_enabled("cuda"):
        return "requires FP16 or FP32 with autocast disabled"
    if replay and x.dtype != torch.float16:
        return "replay requires FP16"
    if replay and _fht_cuda is not None and not _fast_hadamard_disabled():
        return "replay requires the portable FWHT (set ROTQUANT_DISABLE_FAST_HADAMARD=1)"
    rotation = module.rotation if head else module.act_rotation
    width = module.hidden_size if head else module.in_features
    rows = module.vocab_size if head else module.out_features
    if type(rotation) is not RandomizedHadamard or rotation.block != 128:
        return "requires signed Hadamard blocks of 128"
    if (
        type(width) is not int
        or type(rows) is not int
        or not 0 < rows < 2**31 - 32
        or not 0 < width < 2**31
        or width % 128
        or rotation.dim != width
        or rotation.signs.shape != (width,)
        or rotation.signs.dtype != torch.int8
        or not x.ndim
        or x.shape[-1] != width
    ):
        raise ValueError("invalid fused scalar projection dimensions")
    if not 0 < x.numel() // width <= 65535 * 4:
        return "requires 1–262140 tokens"
    if not head and module.bias is not None:
        if module.bias.shape != (rows,) or not module.bias.is_floating_point():
            raise ValueError("invalid fused scalar bias")
        if module.bias.device != x.device or module.bias.dtype != x.dtype:
            return "requires same-device, same-dtype bias"
    if head and module.projection_mode == "dense_equivalent" and module.execution_dtype != x.dtype:
        return "dense-equivalent projection requires matching vocabulary execution dtype"
    weights = module.chunks if head else (module.qweight,)
    if not weights or sum(q.out_features for q in weights) != rows:
        raise ValueError("invalid packed row coverage")
    if head and (
        any(q.out_features != weights[0].out_features for q in weights[:-1])
        or weights[-1].out_features > weights[0].out_features
    ):
        return "requires uniformly sized vocabulary chunks except the final tail"
    if not _valid_tensor(x, x.device, contiguous=False) or not _valid_tensor(
        rotation.signs, x.device
    ):
        return "requires colocated dense input and contiguous signs"
    for q in weights:
        if reason := _layout(q, width):
            return reason
        if head and (q.codebook is not weights[0].codebook or q.scale_bits_main != 16):
            return "requires shared vocabulary codebook and FP16 scales"
        for t in (q.packed.data, q.scales, q.scale_offsets, q.scale_steps, q.codebook.centroids):
            if t is not None and not _valid_tensor(t, x.device):
                return "requires contiguous packed tensors on the input device"
    if backend == "triton":
        from .scalar_triton import is_available

        if not is_available(x.device):
            return "requires Triton on SM75 or newer"
    elif torch.cuda.get_device_capability(x.device) < (7, 5) or not _nvcc():
        return "requires SM75 or newer and nvcc"
    return None


def _valid_tensor(t, device, contiguous=True):
    return (
        t.device == device
        and t.layout == torch.strided
        and not t.is_neg()
        and not t.is_conj()
        and (not contiguous or t.is_contiguous())
    )


def _chunk_table(chunks, tables, stream):
    # Rebuild when any chunk changes storage or stream. The table contains
    # addresses only, never a second copy of the packed vocabulary.
    ptrs = []
    for q in chunks:
        for t in (q.packed.data, q.scales):
            t.record_stream(stream)
            ptrs.append(t.data_ptr())
    key = (id(chunks), stream.device, stream.cuda_stream)
    entry = tables.get(key)
    if entry is None or entry[0] != ptrs:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm up the packed vocabulary before CUDA graph capture")
        entry = (ptrs, torch.tensor(ptrs, device=stream.device, dtype=torch.int64))
        tables[key] = entry
    return entry[1]


def lookup_if_enabled(owner, ids):
    """Reuse the table validated and warmed by a W6 head on this stream."""
    mode = _MODE.get()
    if (
        mode is None
        or _HEAD.get() != "w6"
        or mode[1] != "cuda"
        or mode[4]
        or not ids.is_cuda
        or ids.dtype not in (torch.int32, torch.int64)
        or ids.numel() != 1
        or torch.is_grad_enabled()
        or owner.execution_dtype != torch.float16
        or owner.projection_mode != "dense_equivalent"
        or not _valid_tensor(ids, ids.device)
    ):
        return None
    stats, tables = mode[2:4]
    stream = torch.cuda.current_stream(ids.device)
    key = (id(owner.chunks), stream.device, stream.cuda_stream)
    entry = tables.get(key)
    if entry is None or len(entry) != 3:
        return None
    ptrs, table, layout = entry
    width, rows, chunk_rows, book, signs = layout
    if (
        owner.hidden_size != width
        or owner.vocab_size != rows
        or len(owner.chunks) * 2 != len(ptrs)
        or owner.rotation.signs is not signs
        or signs.dtype != torch.int8
        or book.dtype != torch.float32
        or not _valid_tensor(signs, ids.device)
        or not _valid_tensor(book, ids.device)
        or signs.numel() != width
        or book.numel() != 64
        or owner.chunks[0].codebook.centroids is not book
    ):
        return None
    for i, q in enumerate(owner.chunks):
        groups = min(chunk_rows, rows - i * chunk_rows) * (width // 128)
        if (
            q.packed.data.data_ptr() != ptrs[2 * i]
            or q.scales.data_ptr() != ptrs[2 * i + 1]
            or q.packed.data.nbytes != groups * 96
            or q.scales.nbytes != groups * 2
        ):
            return None
    runtime = _compile(_nvcc(), torch.cuda.get_device_capability(ids.device))
    with torch.cuda.device(ids.device):
        out = torch.empty((*ids.shape, width), dtype=torch.float16, device=ids.device)
        ids.record_stream(stream)
        error = runtime.rq_lookup_w6(
            ids.data_ptr(),
            table.data_ptr(),
            book.data_ptr(),
            signs.data_ptr(),
            out.data_ptr(),
            int(ids.dtype == torch.int64),
            width,
            rows,
            chunk_rows,
            stream.cuda_stream,
        )
    if error:
        raise RuntimeError(f"W6 lookup failed: {error.decode()}")
    stats["lookup_w6"] = stats.get("lookup_w6", 0) + 1
    return out


def _native(
    x, weights, rotation, bias, rows, inverse, tables, *, replay=False, rotated=None, head_w6=False
):
    runtime = _compile(_nvcc(), torch.cuda.get_device_capability(x.device))
    stream = torch.cuda.current_stream(x.device)
    q = weights[0]
    table = _chunk_table(weights, tables, stream) if len(weights) > 1 else None
    if head_w6 and table is not None:
        key = (id(weights), stream.device, stream.cuda_stream)
        layout = (q.in_features, rows, q.out_features, q.codebook.centroids, rotation.signs)
        tables[key] = (tables[key][0], table, layout)
    output = x.new_empty((rows, q.in_features) if replay else (*x.shape[:-1], rows))
    buffers = (
        x,
        q.packed.data,
        q.scales,
        q.scale_offsets,
        q.scale_steps,
        q.codebook.centroids,
        rotation.signs,
        bias,
        output,
        table,
        rotated,
    )
    for t in buffers:
        if t is not None:
            t.record_stream(stream)
    error = runtime.rq_scalar(
        *(t.data_ptr() if t is not None else None for t in buffers),
        x.numel() // q.in_features,
        q.in_features,
        rows,
        q.packed.bits,
        q.scale_quant_group_size,
        q.out_features,
        int(inverse),
        int(x.dtype == torch.float16),
        int(replay),
        int(head_w6),
        x.device.index,
        stream.cuda_stream,
    )
    if error:
        raise RuntimeError(f"scalar CUDA launch failed: {error.decode('utf-8', 'replace')}")
    return output


def _replay(x, weights, rotation, bias, rows, inverse):
    # Keep the original activation strides for dense-equivalent F.linear.
    # The other projections share a single contiguous rotated activation.
    act = x if inverse else torch.empty_like(x)
    out = x.new_empty((*x.shape[:-1], rows)) if len(weights) > 1 else None
    start = 0
    for q in weights:
        dense = _native(
            x,
            (q,),
            rotation,
            None,
            q.out_features,
            inverse,
            None,
            replay=True,
            rotated=act if not inverse and start == 0 else None,
        )
        part = torch.nn.functional.linear(act, dense, bias)
        del dense
        if out is None:
            return part
        out[..., start : start + q.out_features] = part
        start += q.out_features
    return out


class CachedW6Head:
    """Optional FP16 snapshot of an immutable W6 vocabulary, for batch-one decode."""

    def __init__(self, owner):
        device = owner.rotation.signs.device
        x = torch.empty((1, owner.hidden_size), dtype=torch.float16, device=device)
        if reason := _unsupported(owner, x, True, "cuda"):
            raise ValueError(reason)
        if owner.projection_mode != "dense_equivalent" or any(
            q.packed.bits != 6 for q in owner.chunks
        ):
            raise ValueError("cached head requires dense-equivalent W6")
        self.owner = owner
        self._weight = x.new_empty((owner.vocab_size, owner.hidden_size))
        with torch.cuda.device(device):
            start = 0
            for q in owner.chunks:
                end = start + q.out_features
                self._weight[start:end].copy_(
                    _native(x, (q,), owner.rotation, None, q.out_features, True, None, replay=True)
                )
                start = end
            self._runtime = _compile(_nvcc(), torch.cuda.get_device_capability(device))

    @property
    def nbytes(self):
        return self._weight.nbytes

    @contextmanager
    def active(self):
        token = _HEAD_CACHE.set(self)
        try:
            yield
        finally:
            _HEAD_CACHE.reset(token)

    def _project(self, value):
        rows, width = self._weight.shape
        if (
            torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or value.dtype != torch.float16
            or not value.ndim
            or value.shape[-1] != width
            or value.numel() != width
            or not _valid_tensor(value, self._weight.device, contiguous=False)
        ):
            return None
        with torch.cuda.device(value.device):
            x = value.contiguous()
            out = x.new_empty((*x.shape[:-1], rows))
            stream = torch.cuda.current_stream(value.device)
            for t in (x, self._weight, out):
                t.record_stream(stream)
            error = self._runtime.rq_cached_head(
                x.data_ptr(),
                self._weight.data_ptr(),
                out.data_ptr(),
                rows,
                width,
                stream.cuda_stream,
            )
            if error:
                raise RuntimeError(f"cached W6 launch failed: {error.decode('utf-8', 'replace')}")
            return out


def project_if_enabled(module, value, *, head=False):
    mode = _MODE.get()
    if mode is None:
        return None
    strict, backend, stats, tables, replay = mode
    # The first W6 call in each session warms the packed embedding pointer table.
    cached = _HEAD_CACHE.get() if head and not replay and backend != "triton" else None
    if (
        cached is not None
        and cached.owner is module
        and stats.get("head_w6")
        and _HEAD.get() == "w6"
        and module.projection_mode == "dense_equivalent"
    ):
        output = cached._project(value)
        if output is not None:
            stats["head"] += 1
            stats["cuda"] += 1
            stats["cached_head"] = stats.get("cached_head", 0) + 1
            return output
    if reason := _unsupported(module, value, head, backend, replay):
        if strict:
            raise RuntimeError(f"fused scalar disabled: {reason}")
        stats["fallback"] += 1
        return None
    weights = module.chunks if head else (module.qweight,)
    rotation = module.rotation if head else module.act_rotation
    inverse = head and module.projection_mode == "dense_equivalent"
    bias = None if head else module.bias
    if bias is not None and not replay:
        bias = bias.resolve_neg().contiguous()
    with torch.cuda.device(value.device):
        x = value if replay and inverse else value.contiguous()
        rows = module.vocab_size if head else module.out_features
        if replay:
            output = _replay(x, weights, rotation, bias, rows, inverse)
        elif backend == "triton":
            from .scalar_triton import project

            parts = [project(x, q, rotation, bias, dense_equivalent=inverse) for q in weights]
            output = parts[0] if len(parts) == 1 else torch.cat(parts, -1)
        else:
            head_w6 = (
                inverse
                and _HEAD.get() in ("w6", "w6-head")
                and x.dtype == torch.float16
                and x.numel() == module.hidden_size
                and weights[0].packed.bits == 6
            )
            output = _native(x, weights, rotation, bias, rows, inverse, tables, head_w6=head_w6)
            if head_w6:
                stats["head_w6"] = stats.get("head_w6", 0) + 1
    stats["head" if head else "linear"] += 1
    stats["triton" if backend == "triton" else "cuda"] += 1
    return output
