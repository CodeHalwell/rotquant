"""Independent IQ role tensors using the adaptive entropy audit's exact framing.

Each tensor is a sequence of BLOCK(width, length) + pack_iq(...) records.
Layer layout fixes the number and size of the chunks. The enclosing pinned
layer digest authenticates the literal lanes as well as the rANS payloads.
"""

import math
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from rotquant import entropy, qwen4_ans
from scripts import qwen4_adaptive_entropy as audit
from scripts import qwen4_matched as mixed
from scripts import qwen4_source_df11 as archive


@lru_cache(maxsize=1)
def _library():
    # Keep the loaded CDLL for every layer. The build directory can be removed.
    with entropy._compiled() as lib:
        return lib


def _layout(i):
    kinds = mixed.kinds(i)
    for key, shape in mixed.shapes(i).items():
        width = mixed.iq.BLOCK_BYTES[kinds[key]]
        if width not in audit.LANES or math.prod(shape) <= 0 or shape[-1] % width:
            raise ValueError("Invalid IQ role layout")
        yield key, shape, width


def _validate(payload, width, count, groups):
    """Check nested expansion lengths before the first native rANS allocation."""
    if audit.LANE.unpack_from(payload) != (width, count):
        raise ValueError("Noncanonical IQ kind or block count")
    pos = audit.LANE.size
    for part in groups:
        expected = count * len(part)
        if pos + archive.BLOCK.size > len(payload):
            raise ValueError("Truncated IQ lane")
        tag, size = archive.BLOCK.unpack_from(payload, pos)
        pos += archive.BLOCK.size
        if pos + size > len(payload):
            raise ValueError("Truncated IQ lane data")
        if tag == 2:
            if not qwen4_ans._HEADER.size < size < expected or qwen4_ans._HEADER.unpack_from(
                payload, pos
            )[:2] != (expected, 2):
                raise ValueError("Unexpected IQ rANS lane size or kind")
        elif tag != 0 or size != expected:
            raise ValueError("Invalid IQ literal lane")
        pos += size
    if pos != len(payload):
        raise ValueError("Trailing IQ lane data")


def _decode(tensor, shape, width):
    size = math.prod(shape)
    step = audit.CHUNK * width
    groups = audit.groups(width)
    overhead = audit.LANE.size + len(groups) * archive.BLOCK.size
    chunks = (size + step - 1) // step
    minimum = chunks * (archive.BLOCK.size + overhead)
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device.type != "cpu"
        or tensor.dtype != torch.uint8
        or tensor.ndim != 1
        or not tensor.is_contiguous()
        or not minimum < tensor.numel() <= size + minimum
    ):
        raise ValueError("Invalid IQ tensor or encoded byte count")
    src = memoryview(tensor.numpy())
    result = torch.empty(shape, dtype=torch.uint8)
    dst = memoryview(result.numpy()).cast("B")
    pos = 0
    for start in range(0, size, step):
        expected = min(step, size - start)
        if pos + archive.BLOCK.size > len(src):
            raise ValueError("Truncated IQ chunk")
        tag, n = archive.BLOCK.unpack_from(src, pos)
        pos += archive.BLOCK.size
        if tag != width or not overhead < n <= expected + overhead or pos + n > len(src):
            raise ValueError("Invalid IQ chunk kind or length")
        payload = bytes(src[pos : pos + n])
        _validate(payload, width, expected // width, groups)
        raw = audit.unpack_iq(payload, _library())
        if len(raw) != expected:
            raise ValueError("Unexpected decoded IQ byte count")
        dst[start : start + expected] = raw
        pos += n
    if pos != len(src):
        raise ValueError("Trailing IQ chunks")
    return result


def decompress(data, i) -> dict[str, torch.Tensor]:
    """Return fresh gate_up/down tensors without changing the layer dictionary."""
    result = {}
    for key, shape, width in _layout(i):
        name = key + "_ans"
        if name not in data or key in data:
            raise ValueError("Missing or ambiguous IQ role")
        result[key] = _decode(data[name], shape, width)
    return result


def compress(src_path, i, *, down=None) -> dict[str, torch.Tensor]:
    """Encode both projections and verify the full layer round trip before returning."""
    src_path = Path(src_path)
    if src_path.is_symlink() or not src_path.is_file():
        raise ValueError("Expected a local IQ layer")
    data = {}
    originals = {}
    with safe_open(src_path, framework="pt", device="cpu") as reader:
        names = set(reader.keys())
        for key, shape, width in _layout(i):
            if key not in names:
                raise ValueError("Missing IQ source role")
            spec = reader.get_slice(key)
            if spec.get_dtype() != "U8" or tuple(spec.get_shape()) != shape:
                raise ValueError("Invalid IQ source shape or dtype")
            tensor = down if key == "down" and down is not None else reader.get_tensor(key)
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.dtype != torch.uint8
                or tensor.device.type != "cpu"
                or tuple(tensor.shape) != shape
                or not tensor.is_contiguous()
            ):
                raise ValueError("Invalid replacement IQ role")
            originals[key] = tensor
            src = memoryview(tensor.numpy()).cast("B")
            step = audit.CHUNK * width
            buf = bytearray()
            for start in range(0, len(src), step):
                payload = audit.pack_iq(src[start : start + step], width, _library())
                buf.extend(archive.BLOCK.pack(width, len(payload)))
                buf.extend(payload)
            data[key + "_ans"] = torch.frombuffer(buf, dtype=torch.uint8)
        restored = decompress(data, i)
        if any(not torch.equal(value, originals[k]) for k, value in restored.items()):
            raise ValueError("IQ layer round trip failed")
    return data
