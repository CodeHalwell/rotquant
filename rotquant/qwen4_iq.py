"""CPU importance quantisation directly from source tensors with pinned llama.cpp.

The result is raw GGML block data in row-major order, without a GGUF header.
No checkpoint, intermediate quantisation, or calibration default is implicit.
"""

from __future__ import annotations

import ctypes as ct
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import torch

REVISION = "17252c769a63c1cb650ce98ae309cf4de0da7778"
_BIN = Path(__file__).resolve().parents[1] / "third_party/llama.cpp/build-rotquant/bin"
_TYPES = {"IQ1_S": 19, "IQ1_M": 29, "IQ2_XXS": 16, "IQ2_XS": 17}
BLOCK_BYTES = MappingProxyType({"IQ1_S": 50, "IQ1_M": 56, "IQ2_XXS": 66, "IQ2_XS": 74})
_BLOCK = 256
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def _bind(lib: ct.CDLL) -> None:
    ptr, count, size = ct.c_void_p, ct.c_int64, ct.c_size_t

    def bind(name, result, *args):
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = result

    bind("ggml_commit", ct.c_char_p)
    commit = (lib.ggml_commit() or b"").decode("ascii").removesuffix("-dirty")
    if len(commit) < 7 or not REVISION.startswith(commit):
        raise RuntimeError(f"Expected llama.cpp {REVISION}, found {commit!r}")
    bind("ggml_type_name", ct.c_char_p, ct.c_int)
    bind("ggml_blck_size", count, ct.c_int)
    bind("ggml_type_size", size, ct.c_int)
    bind("ggml_quantize_chunk", size, ct.c_int, ptr, ptr, count, count, count, ptr)
    bind("ggml_validate_row_data", ct.c_bool, ct.c_int, ptr, size)
    for kind, code in _TYPES.items():
        if (
            lib.ggml_type_name(code) != kind.lower().encode()
            or lib.ggml_blck_size(code) != _BLOCK
            or lib.ggml_type_size(code) != BLOCK_BYTES[kind]
        ):
            raise RuntimeError(f"GGML layout mismatch for {kind}")
        bind("dequantize_row_" + kind.lower(), None, ptr, ptr, count)


@lru_cache(maxsize=1)
def _library() -> ct.CDLL:
    path = _BIN / ("libggml-base.dylib" if sys.platform == "darwin" else "libggml-base.so")
    try:
        lib = ct.CDLL(str(path))
        _bind(lib)
    except (OSError, AttributeError, UnicodeError) as exc:
        raise RuntimeError(
            f"Build the pinned GGML library with scripts/build_rotquant_llama_cpp.sh ({path})"
        ) from exc
    return lib


def available() -> bool:
    """Return whether the matching shared library and all four codecs are present."""
    try:
        _library()
    except RuntimeError:
        return False
    return True


def _check(matrix: torch.Tensor, kind: str, threads: int, *, packed: bool) -> None:
    if not isinstance(kind, str) or kind not in _TYPES:
        raise ValueError(f"Expected one of {', '.join(_TYPES)}")
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("threads must be an integer in [1, 64]")
    if (
        not isinstance(matrix, torch.Tensor)
        or matrix.device.type != "cpu"
        or matrix.layout != torch.strided
        or matrix.ndim not in (2, 3)
        or not matrix.numel()
    ):
        raise ValueError("Expected a nonempty CPU matrix or expert stack")
    if packed and matrix.dtype != torch.uint8:
        raise ValueError("Packed data must be uint8")
    if not packed and matrix.dtype not in _FLOAT_DTYPES:
        raise ValueError("Weights must be floating point")
    size = BLOCK_BYTES[kind] if packed else _BLOCK
    if matrix.shape[-1] % size:
        raise ValueError(f"Last dimension must be a multiple of {size} for {kind}")


def _importance(weights: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
    width = weights.shape[-1]
    if (
        not isinstance(importance, torch.Tensor)
        or importance.device.type != "cpu"
        or importance.layout != torch.strided
        or importance.dtype not in _FLOAT_DTYPES
        or not (
            importance.shape == (width,)
            or (weights.ndim == 3 and importance.shape == (weights.shape[0], width))
        )
    ):
        raise ValueError("Expected CPU floating importance [width] or [experts, width]")
    imp = importance.float().resolve_neg().contiguous().view(-1, width)
    if not (torch.isfinite(imp).all() and imp.min() >= 0 and (imp.amax(dim=1) > 0).all()):
        raise ValueError("Importance must be finite, nonnegative and nonzero for every expert")
    return imp


def _parallel(fn, tasks: int, threads: int) -> None:
    if threads == 1 or tasks == 1:
        for i in range(tasks):
            fn(i)
    else:
        # CDLL releases the GIL. Disjoint whole rows write directly to the output.
        with ThreadPoolExecutor(max_workers=min(tasks, threads)) as pool:
            for _ in pool.map(fn, range(tasks)):
                pass


def _validate(lib: ct.CDLL, kind: str, data: torch.Tensor) -> None:
    if not lib.ggml_validate_row_data(_TYPES[kind], data.data_ptr(), data.numel()):
        raise ValueError(f"Invalid {kind} block data")


@torch.no_grad()
def quantize(
    weights: torch.Tensor, kind: str, importance: torch.Tensor, *, threads: int = 4
) -> torch.Tensor:
    """Encode [rows, width] or [experts, rows, width] with explicit column importance.

    The last axis packs every 256 values into BLOCK_BYTES[kind] bytes. Importance
    is shared [width] or per-expert [experts, width], always passed as float32.
    """
    _check(weights, kind, threads, packed=False)
    imp = _importance(weights, importance)
    lo, hi = torch.aminmax(weights)
    peak = max(abs(float(lo)), abs(float(hi)))
    if not peak <= torch.finfo(torch.float16).max:
        raise ValueError("Weights must be finite and within FP16 scale range")
    # The C kernels compare squared weighted sums in float32. Reject overflow
    # before entering native code rather than silently normalising importance.
    if (peak**2 * float(imp.max()) * _BLOCK * 10) ** 2 > torch.finfo(torch.float32).max:
        raise ValueError("Importance too large for float32 GGML scale search")
    lib = _library()
    src = weights.detach() if weights.ndim == 3 else weights.detach().unsqueeze(0)
    experts, rows, width = src.shape
    out = torch.empty(
        (experts, rows, width // _BLOCK * BLOCK_BYTES[kind]), dtype=torch.uint8, device="cpu"
    )
    splits = min(rows, (threads + experts - 1) // experts)

    def encode(index):
        expert, part = divmod(index, splits)
        span = slice(part * rows // splits, (part + 1) * rows // splits)
        # Convert only the active slices, never the whole BF16 expert stack.
        x = src[expert, span].float().resolve_neg().contiguous()
        dest = out[expert, span]
        scores = imp[expert if len(imp) > 1 else 0]
        written = lib.ggml_quantize_chunk(
            _TYPES[kind],
            x.data_ptr(),
            dest.data_ptr(),
            0,
            x.shape[0],
            width,
            scores.data_ptr(),
        )
        if written != dest.numel():
            raise RuntimeError(f"GGML wrote {written} bytes, expected {dest.numel()}")

    _parallel(encode, experts * splits, threads)
    _validate(lib, kind, out)
    return out if weights.ndim == 3 else out[0]


@torch.no_grad()
def dequantize(packed: torch.Tensor, kind: str, *, threads: int = 4) -> torch.Tensor:
    """Decode raw packed rows into a float32 CPU matrix or expert stack."""
    _check(packed, kind, threads, packed=True)
    lib = _library()
    data = packed.contiguous()
    if data.data_ptr() % 2:  # byte slices may be misaligned for native uint16_t fields
        data = data.clone()
    _validate(lib, kind, data)
    block_bytes = BLOCK_BYTES[kind]
    width = data.shape[-1] // block_bytes * _BLOCK
    out = torch.empty((*data.shape[:-1], width), dtype=torch.float32, device="cpu")
    decoder = getattr(lib, "dequantize_row_" + kind.lower())
    blocks = data.numel() // block_bytes
    splits = min(threads, blocks)

    def decode(part):
        start, end = part * blocks // splits, (part + 1) * blocks // splits
        decoder(
            data.data_ptr() + start * block_bytes,
            out.data_ptr() + start * _BLOCK * out.element_size(),
            (end - start) * _BLOCK,
        )

    _parallel(decode, splits, threads)
    return out


def roundtrip(
    weights: torch.Tensor, kind: str, importance: torch.Tensor, *, threads: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (raw packed bytes, GGML reconstruction)."""
    packed = quantize(weights, kind, importance, threads=threads)
    return packed, dequantize(packed, kind, threads=threads)
