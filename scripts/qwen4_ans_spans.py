"""Physical byte spans for lossless entropy coding of direct Qwen4 packages.

Kinds are 0 literal, 1 BF16, 2 byte symbols, 3 W5, 4 FP16 high bytes and
5 PLE magnitudes. Lengths always refer to original bytes, including lanes
left literal by the FP16 and PLE codecs. Chunking belongs to the writer.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path

from safetensors import SafetensorError, safe_open

from rotquant import dfloat11 as df
from rotquant import qwen4_qat as qat
from scripts.audit_qwen4_moe import _unique
from scripts.qwen4_small_body import GROUP


def _header(path, src, size):
    n = int.from_bytes(src.read(8), "little")
    if not 0 < n <= min(size - 8, df.MAX_BYTES):
        raise ValueError("Invalid safetensors header length")
    header = json.loads(src.read(n), object_pairs_hook=_unique)
    if type(header) is not dict:
        raise ValueError("Invalid safetensors header")
    header.pop("__metadata__", None)
    # The reader checks dtype-dependent lengths, offsets and complete coverage
    # without materialising tensors. Preserve physical order even for unsorted JSON.
    try:
        with safe_open(path, framework="pt", device="cpu") as tensors:
            if set(tensors.keys()) != set(header):
                raise ValueError("Inconsistent safetensors inventory")
            cursor = 0
            ordered = sorted(header, key=lambda name: header[name]["data_offsets"])
            for name in ordered:
                item = header[name]
                view = tensors.get_slice(name)
                start, stop = item["data_offsets"]
                if (
                    view.get_dtype() != item["dtype"]
                    or view.get_shape() != item["shape"]
                    or not cursor == start <= stop <= size - 8 - n
                ):
                    raise ValueError("Invalid safetensors range")
                cursor = stop
            if cursor != size - 8 - n:
                raise ValueError("Incomplete tensor coverage")
    except SafetensorError as exc:
        raise ValueError("Invalid safetensors inventory") from exc
    return 8 + n, {name: header[name] for name in ordered}


def _expert(frame):
    # Verify the stored digest, masks, parameters, padding and trit values
    # before interpreting a single frame's layout.
    rows, width, group, count = qat._verify(frame)
    prefix = qat._HEADER.size + (rows + 7) // 8 + (width + 7) // 8
    half = group + 2 * rows * (width // group)  # Givens angles, then group scales
    binary = ((rows - count) * width + 7) // 8
    ternary = (count * width + 4) // 5
    if prefix + half + binary + ternary + qat._DIGEST != len(frame):
        raise ValueError("Inconsistent expert segment lengths")
    yield 0, prefix
    yield 4, half
    if binary:
        yield 0, binary
    if ternary:
        yield 2, ternary
    yield 0, qat._DIGEST


def _w5(header, name):
    # W4 and W6 can also have a multiple of five packed columns. Use the
    # stored input width and group scales to prove the bit width.
    base = name.removesuffix(".words")
    signs, scales = header.get(base + ".signs"), header.get(base + ".scales")
    shape = header[name]["shape"]
    if not signs or not scales or len(shape) != 2 or len(signs["shape"]) != 1:
        return False
    rows, cols = shape
    width = signs["shape"][0]
    return (
        signs["dtype"] == "I8"
        and scales["dtype"] == "F16"
        and width % GROUP == 0
        and scales["shape"] == [rows, width // GROUP]
        and cols * 32 == width * 5
    )


def spans(path: Path, size: int) -> Iterator[tuple[int, int]]:
    """Yield positive (kind, original byte length) pairs for one complete file."""
    if path.is_symlink() or not path.is_file() or size <= 0 or path.stat().st_size != size:
        raise ValueError("Invalid file or size")
    if path.suffix != ".safetensors":
        yield (2 if path.suffix == ".json" else 0), size
        return
    with path.open("rb") as src:
        base, header = _header(path, src, size)
        yield 0, base
        for name, item in header.items():
            start, stop = item["data_offsets"]
            length = stop - start
            if not length:
                continue
            dtype, shape = item["dtype"], item["shape"]
            if dtype in ("BF16", "F16"):
                if length != 2 * math.prod(shape):
                    raise ValueError("Invalid floating-point tensor length")
                yield (1 if dtype == "BF16" else 4), length
            elif dtype == "U8" and name in ("down", "gate_up"):
                if len(shape) != 2 or not 0 < shape[1] <= df.MAX_BYTES:
                    raise ValueError("Invalid expert bank shape")
                src.seek(base + start)
                for _ in range(shape[0]):
                    frame = src.read(shape[1])
                    if len(frame) != shape[1]:
                        raise ValueError("Truncated expert frame")
                    yield from _expert(frame)
            elif dtype == "I32" and name.endswith(".words") and _w5(header, name):
                yield 3, length
            elif (
                dtype == "U8"
                and name.split(".")[-1] == "rows"
                and len(shape) == 2
                and shape[1] == 17
            ):
                yield 5, length
            else:
                yield 0, length
