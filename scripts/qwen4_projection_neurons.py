"""RQN1 frames inside the original IQ layer's protected BF16 byte budget.

Pass the header and packed BF16 bytes from qwen4_projection.raw_header. For
each role, store contiguous arrays of U32 neuron addresses, sign bytes and
FP16 scales. Down addresses select columns, gate and up addresses select rows.
"""

import hashlib
import math
import struct

import torch
from safetensors.torch import load_file

from rotquant import qwen4_residual_bits as bits
from scripts import qwen4_matched as mixed
from scripts import qwen4_projection as proj

MAGIC = b"RQN1"
PREFIX = struct.Struct("<4sBIHHH")
DIGEST = 32
COST = 4 + bits.bytes_per_expert(1, 2048)


def capacity(packed: bytes, *, size=proj.AUX) -> int:
    if type(packed) is not bytes or not 0 < len(packed) <= proj.AUX - PREFIX.size - DIGEST:
        raise ValueError("Invalid protected neuron payload length")
    if type(size) is not int or not proj.AUX <= size <= 64 << 20:
        raise ValueError("Invalid neuron budget")
    return (size - PREFIX.size - DIGEST - len(packed)) // COST


def _validate(changes):
    if not isinstance(changes, dict) or changes.keys() - set(proj.ROLES):
        raise ValueError("Invalid neuron projection")
    for row in changes.values():
        if (
            not isinstance(row, tuple)
            or len(row) != 3
            or any(
                not isinstance(t, torch.Tensor)
                or t.device.type != "cpu"
                or t.layout != torch.strided
                for t in row
            )
        ):
            raise ValueError("Expected three CPU tensors per projection")
        ids, signs, scales = row
        if (
            ids.dtype != torch.long
            or ids.ndim != 1
            or (ids < 0).any()
            or (ids >= 256 * 512).any()
            or len(ids.unique()) != len(ids)
            or signs.dtype != torch.uint8
            or signs.shape != (1, len(ids), 256)
            or scales.dtype != torch.float16
            or scales.shape != (1, len(ids), 16)
            or not torch.isfinite(scales).all()
            or (scales < 0).any()
        ):
            raise ValueError("Invalid neuron IDs, signs or scales")


def encode(i, packed, changes, *, size=proj.AUX):
    mixed.kinds(i)
    _validate(changes)
    counts = [len(changes[k][0]) if k in changes else 0 for k in proj.ROLES]
    if max(counts) > 65535 or sum(counts) > capacity(packed, size=size):
        raise ValueError("Neuron corrections exceed layer budget")
    buf = bytearray(PREFIX.pack(MAGIC, i, len(packed), *counts))
    buf.extend(packed)
    for k in proj.ROLES:
        if k in changes:
            ids, signs, scales = changes[k]
            buf.extend(ids.numpy().astype("<u4").tobytes())
            buf.extend(signs.numpy().tobytes())
            buf.extend(scales.detach().numpy().astype("<f2", copy=False).tobytes())
    buf.extend(hashlib.sha256(buf).digest())
    return buf.ljust(size, b"\0")


def decode(aux, i, *, frame_size=proj.AUX):
    mixed.kinds(i)
    if (
        not proj.AUX <= frame_size <= 64 << 20
        or aux.shape != (frame_size,)
        or aux.dtype != torch.uint8
        or aux.device.type != "cpu"
    ):
        raise ValueError("Invalid neuron frame")
    buf = memoryview(bytearray(aux.numpy().tobytes()))
    magic, layer, size, *counts = PREFIX.unpack_from(buf)
    pos = PREFIX.size + size
    end = pos + sum(counts) * COST
    if (
        magic != MAGIC
        or layer != i
        or end + DIGEST > frame_size
        or hashlib.sha256(buf[:end]).digest() != buf[end : end + DIGEST]
        or any(buf[end + DIGEST :])
    ):
        raise ValueError("Invalid neuron framing or digest")
    raw = bytearray(proj.df.unpack(bytes(buf[PREFIX.size : pos])))
    if len(raw) != proj.AUX:
        raise ValueError("Invalid BF16 length")
    values = torch.frombuffer(raw, dtype=torch.bfloat16)
    tensors = values.split([math.prod(s) for s in mixed.PROTECTED.values()])
    bank = {k: t.view(mixed.PROTECTED[k]) for k, t in zip(mixed.PROTECTED, tensors, strict=True)}
    changes = {}
    for k, n in zip(proj.ROLES, counts, strict=True):
        if n:
            block = buf[pos : pos + n * COST]
            ids = torch.frombuffer(block[: n * 4], dtype=torch.int32).long()
            signs = torch.frombuffer(block[n * 4 : n * 260], dtype=torch.uint8).view(1, n, 256)
            scales = torch.frombuffer(block[n * 260 :], dtype=torch.float16).view(1, n, 16)
            changes[k] = ids, signs, scales
            pos += n * COST
    _validate(changes)
    return bank, changes


def apply(bank, changes):
    _validate(changes)
    for key, (ids, signs, scales) in changes.items():
        if not len(ids):
            continue
        target = (
            bank[mixed.rec.DOWN].transpose(1, 2)
            if key == "down"
            else bank[mixed.rec.GATE].chunk(2, 1)[int(key == "up")]
        )
        expert, neuron = ids // 512, ids % 512
        target[expert, neuron] += bits.decode(signs, scales)[0]


def write_layer(src, dst, i, header, packed, changes):
    frame = encode(i, packed, changes)
    with proj.trace.publish(dst) as tmp:
        proj.runtime._clone_file(src, tmp)
        with tmp.open("r+b") as f:
            if int.from_bytes(f.read(8), "little") != len(header):
                raise ValueError("Invalid replacement header length")
            f.write(header)
            f.write(frame)
        data, old = load_file(tmp), load_file(src)
        bank, readback = decode(data["aux"], i)
        if (
            tmp.stat().st_size != src.stat().st_size
            or set(data) != {"aux", *proj.tr.ROLES}
            or set(old) != {*bank, *proj.tr.ROLES}
            or any(not torch.equal(data[k], old[k]) for k in proj.tr.ROLES)
            or any(
                not torch.equal(t.view(torch.uint8), old[k].view(torch.uint8))
                for k, t in bank.items()
            )
            or encode(i, packed, readback) != frame
        ):
            raise ValueError("Neuron layer replay mismatch")
    return {
        "index": i,
        "bytes": dst.stat().st_size,
        "sha256": proj.tr.sha(dst),
        "corrections": sum(len(row[0]) for row in changes.values()),
    }
