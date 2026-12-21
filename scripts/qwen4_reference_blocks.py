"""Direct BF16 body projections to row-major GGML blocks, with no GGUF dependency."""

import ctypes as ct
from types import MappingProxyType

import torch

from rotquant import qwen4_iq as iq

# GGML enum, exact native type name, elements per block, bytes per block.
_FORMATS = MappingProxyType(
    {
        "Q4_K": (12, "q4_K", 256, 144),
        "Q5_K": (13, "q5_K", 256, 176),
        "Q6_K": (14, "q6_K", 256, 210),
        "Q8_0": (8, "q8_0", 32, 34),
        "IQ4_XS": (23, "iq4_xs", 256, 136),
        "IQ4_NL": (20, "iq4_nl", 32, 18),
    }
)
KINDS = tuple(_FORMATS)
_SCRATCH = 16 << 20


def _layout(kind):
    if not isinstance(kind, str) or kind not in _FORMATS:
        raise ValueError(f"Expected one of {', '.join(KINDS)}")
    return _FORMATS[kind]


def stride(width, kind):
    """Return the exact packed byte count for one full row."""
    _, _, block, size = _layout(kind)
    if type(width) is not int or width <= 0 or width % block:
        raise ValueError(f"Expected positive width divisible by {block} for {kind}")
    return width // block * size


def _bind(lib, kind):
    code, name, block, size = _layout(kind)
    if (
        lib.ggml_type_name(code) != name.encode()
        or lib.ggml_blck_size(code) != block
        or lib.ggml_type_size(code) != size
    ):
        raise RuntimeError(f"GGML layout mismatch for {kind}")
    decode_row = getattr(lib, "dequantize_row_" + name)
    decode_row.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int64)
    decode_row.restype = None
    return decode_row


def _check(x, threads, dtype):
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("threads must be an integer in [1, 64]")
    if (
        not isinstance(x, torch.Tensor)
        or x.layout != torch.strided
        or x.device.type != "cpu"
        or x.dtype != dtype
        or x.ndim != 2
        or not x.numel()
    ):
        raise ValueError(f"Expected a nonempty 2D CPU {dtype} tensor")


def _tiles(rows, width, output_bytes, threads):
    # Bound simultaneous FP32 conversions and alignment copies across all workers.
    # Large vocabulary tensors can be passed as independent contiguous row ranges.
    if output_bytes + _SCRATCH > 1 << 30 or width * 8 > _SCRATCH:
        raise ValueError("GGML matrix exceeds the allocation limit, split into smaller matrices")
    workers = min(threads, rows, _SCRATCH // (width * 8))
    return workers, min((rows + workers - 1) // workers, _SCRATCH // (workers * width * 8))


def _validate(lib, code, data):
    if not lib.ggml_validate_row_data(code, data.data_ptr(), data.nbytes):
        raise ValueError("Invalid packed GGML data")


@torch.no_grad()
def encode(weight, kind, threads=4, importance=None):
    """Encode BF16 rows with optional column second moments and a uniform default.

    GGML's Q8_0 always uses the maximum absolute value and ignores importance.
    """
    _check(weight, threads, torch.bfloat16)
    rows, width = weight.shape
    row_bytes = stride(width, kind)
    workers, chunk = _tiles(rows, width, rows * row_bytes, threads)
    code, _, block, _ = _layout(kind)
    if importance is None:
        importance = torch.ones(width, dtype=torch.float32, device="cpu")
    imp = iq._importance(weight, importance)
    lo, hi = torch.aminmax(weight)
    peak = max(abs(float(lo)), abs(float(hi)))
    if not peak <= torch.finfo(torch.float16).max:
        raise ValueError("Expected finite source weights within FP16 scale range")
    if (peak**2 * float(imp.max()) * block * 10) ** 2 > torch.finfo(torch.float32).max:
        raise ValueError("Importance too large for GGML scale search")
    lib = iq._library()
    _bind(lib, kind)
    out = torch.empty((rows, row_bytes), dtype=torch.uint8, device="cpu")

    @torch.inference_mode()
    def worker(i):
        for start in range(i * chunk, rows, workers * chunk):
            span = slice(start, start + chunk)
            x = weight[span].to(dtype=torch.float32, memory_format=torch.contiguous_format)
            dst = out[span]
            written = lib.ggml_quantize_chunk(
                code, x.data_ptr(), dst.data_ptr(), 0, len(x), width, imp.data_ptr()
            )
            if written != dst.nbytes:
                raise RuntimeError(f"GGML wrote {written} bytes, expected {dst.nbytes}")
            del x

    iq._parallel(worker, workers, threads)
    _validate(lib, code, out)
    return out


@torch.no_grad()
def decode(packed, kind, threads=4):
    """Decode whole blocks in native FP32 and round each tile once to BF16."""
    _check(packed, threads, torch.uint8)
    code, _, block, size = _layout(kind)
    rows, row_bytes = packed.shape
    if row_bytes % size:
        raise ValueError(f"Expected packed row size divisible by {size} for {kind}")
    width = row_bytes // size * block
    workers, chunk = _tiles(rows, width, rows * width * 2, threads)
    lib = iq._library()
    decode_row = _bind(lib, kind)
    out = torch.empty((rows, width), dtype=torch.bfloat16, device="cpu")

    # Inference mode is thread-local. The destination may be an inference tensor.
    @torch.inference_mode()
    def worker(i):
        for start in range(i * chunk, rows, workers * chunk):
            span = slice(start, start + chunk)
            data = packed[span].contiguous()
            if data.data_ptr() % 4:
                data = data.clone()
            _validate(lib, code, data)
            tmp = torch.empty((len(data), width), dtype=torch.float32, device="cpu")
            decode_row(data.data_ptr(), tmp.data_ptr(), tmp.numel())
            out[span].copy_(tmp)
            del tmp, data

    iq._parallel(worker, workers, threads)
    return out
