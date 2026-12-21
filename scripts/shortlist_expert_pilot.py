"""Bounded GGUF expert pilots. Fit to the Q4 release only and evaluate against two decodes.

Each frame contains one contiguous matrix. The source GGUF directory identifies
its expert, original shape and type. A lossless frame stores the original block
bytes in separate scale and code streams. A lossy frame stores a RotQuant
native-v3 matrix with an optional signed Hadamard transform. No model is loaded.
"""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch

from rotquant import entropy, trits
from rotquant.native_v3 import (
    NATIVE_V3_HEADER,
    NativeV3Matrix,
    decode_native_v3_rows,
    encode_native_v3,
)
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard
from scripts import shortlist_gguf as hub

# (physical layer, first expert, consecutive count). Include the unusual Q5/K
# upgrade layers and the repeated and non-repeated Inkling regions.
SAMPLES = {
    "lfm": ((2, 0, 2), (7, 21, 1), (21, 42, 2), (39, 63, 1)),
    "inkling": ((0, 0, 1), (6, 41, 2), (17, 83, 2), (23, 127, 1)),
    "flint": ((2, 0, 2), (14, 85, 1), (25, 170, 2), (48, 255, 1)),
}
# GGML superblock bytes, first byte of scales, scale bytes, code bits.
_LAYOUT = {
    "IQ4_NL": (18, 0, 2, 4),
    "NVFP4": (36, 0, 4, 4),
    "Q4_K": (144, 0, 16, 4),
    "Q5_K": (176, 0, 16, 5),
    "Q6_K": (210, 192, 18, 6),
    "Q8_0": (34, 0, 2, 8),
}
_HEADER = struct.Struct(
    "<4sBBIII32s"
)  # magic, bits, code tag, signs, raw codes, stored codes, hash
_TRIT_HEADER = struct.Struct("<4sII32s")  # magic, rows, width, hash of signs and PTQ1_0 blocks
_LIMIT = 4 << 20
POLICIES = ("lossless", "plain3", "rot3", "rot4", "rot3_down4", "rot3_down_exact")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _reorder(data, kind, *, inverse=False):
    """Reversibly align K-quant high and low bit planes for symbol coding."""
    if kind not in ("Q5_K", "Q6_K"):
        return data
    # Each Q5_K block has 32 high bytes followed by 128 nibble bytes.
    # Q6_K uses two groups, each with 64 low bytes and 32 high bytes.
    step = 1 if kind == "Q5_K" else 2
    bits = 4 + step
    block = np.frombuffer(data, np.uint8).reshape(-1, 32 * bits)
    shifts = np.arange(0, 8, step, dtype=np.uint8)[None, :, None]
    if inverse:
        planes = np.unpackbits(block, axis=1, bitorder="little").reshape(-1, bits)
        symbols = np.packbits(planes, axis=1, bitorder="little").reshape(-1, 8 // step, 32)
        high = np.bitwise_or.reduce((symbols >> 4) << shifts, axis=1).reshape(len(block), -1)
        low = (symbols & 15).reshape(-1, 2, 32 * step)
        low = (low[:, 0] | low[:, 1] << 4).reshape(len(block), -1)
        return np.hstack((high, low) if step == 1 else (low, high)).tobytes()
    if step == 1:
        high, low = block[:, :32], block[:, 32:]
    else:
        low, high = block[:, :128], block[:, 128:]
    high = (high.reshape(-1, 1, 32) >> shifts) & ((1 << step) - 1)
    low = low.reshape(-1, 1, 32 * step)
    symbols = np.concatenate((low & 15, low >> 4), axis=1).reshape(high.shape) | (high << 4)
    planes = np.unpackbits(symbols.reshape(-1, 1), axis=1, bitorder="little")[:, :bits]
    return np.packbits(planes, bitorder="little").tobytes()


def _split(raw, kind):
    size, offset, n, bits = _LAYOUT[kind]
    blocks = np.frombuffer(raw, np.uint8).reshape(-1, size)
    scales = blocks[:, offset : offset + n].tobytes()
    codes = blocks[:, :offset] if offset else blocks[:, n:]
    return scales, _reorder(codes.tobytes(), kind), bits


def _join(scales, codes, kind):
    size, offset, n, _ = _LAYOUT[kind]
    a = np.frombuffer(scales, np.uint8).reshape(-1, n)
    b = np.frombuffer(_reorder(codes, kind, inverse=True), np.uint8).reshape(-1, size - n)
    return np.hstack((b, a) if offset else (a, b)).tobytes()


def _frame(aux, codes, bits, signs, lib):
    if not 0 < len(codes) <= _LIMIT or len(codes) % bits:
        raise ValueError("Expected one aligned rANS chunk per expert projection")
    tag, payload = entropy._encode(codes, bits, lib)
    body = signs + aux + payload
    return (
        _HEADER.pack(
            b"RQE1", bits, tag, len(signs), len(codes), len(payload), hashlib.sha256(body).digest()
        )
        + body
    )


def _open(frame, lib):
    if len(frame) < _HEADER.size:
        raise ValueError("Truncated expert frame")
    magic, bits, tag, ns, n, k, digest = _HEADER.unpack_from(frame)
    body = frame[_HEADER.size :]
    if (
        magic != b"RQE1"
        or bits not in (1, 2, 3, 4, 5, 6, 8)
        or not 0 < k <= n <= _LIMIT
        or n % bits
        or ns + k >= len(body)
        or tag not in (entropy._RAW, entropy._ANS + bits)
        or hashlib.sha256(body).digest() != digest
    ):
        raise ValueError("Invalid expert frame")
    return body[ns:-k], entropy._decode(tag, body[-k:], n, lib), body[:ns]


def pack_exact(raw, kind, scale_bytes, lib):
    scales, codes, bits = _split(raw, kind)
    if len(scale_bytes) != (4 if kind == "NVFP4" else 0):
        raise ValueError("Missing or unexpected expert scale")
    return _frame(scale_bytes + scales, codes, bits, b"", lib)


def unpack_exact(frame, kind, lib):
    aux, codes, signs = _open(frame, lib)
    n = 4 if kind == "NVFP4" else 0
    size, _, scale_size, bits = _LAYOUT[kind]
    if (
        signs
        or _HEADER.unpack_from(frame)[1] != bits
        or len(codes) % (size - scale_size)
        or len(aux) != n + len(codes) // (size - scale_size) * scale_size
    ):
        raise ValueError("Unexpected lossless frame format")
    return _join(aux[n:], codes, kind), aux[:n]


def pack_rotquant(weight, bits, rotate, seed, lib):
    if weight.ndim != 2 or weight.shape[1] % 128 or bits not in (1, 2, 3, 4):
        raise ValueError("Unsupported expert shape or bit depth")
    signs = b""
    if rotate:
        rot = RandomizedHadamard(weight.shape[1], block=128, seed=seed)
        signs = np.packbits(rot.signs.numpy() > 0, bitorder="little").tobytes()
        weight = rot.rotate_weight(weight)
    q = Quantizer(
        QuantConfig(bits=bits, scale="mse_search", mse_search_grid=9, group_size=128, scale_bits=8)
    ).quantize_weight(weight)
    matrix = encode_native_v3(q)
    raw = matrix.to_bytes()
    start = NATIVE_V3_HEADER.size
    stop = start + matrix.words.nbytes
    frame = _frame(raw[:start] + raw[stop:], raw[start:stop], bits, signs, lib)
    # Verify every code, scale, centroid and sign survived the entropy layer.
    aux, codes, restored = _open(frame, lib)
    if aux[:start] + codes + aux[start:] != raw or signs != restored:
        raise ValueError("Native-v3 round trip failed")
    return frame


def unpack_rotquant(frame, lib):
    aux, codes, signs = _open(frame, lib)
    start = NATIVE_V3_HEADER.size
    matrix = NativeV3Matrix.from_bytes(aux[:start] + codes + aux[start:])
    if _HEADER.unpack_from(frame)[1] != matrix.layout.bits or len(codes) != matrix.words.nbytes:
        raise ValueError("Unexpected RotQuant code length")
    restored = torch.from_numpy(decode_native_v3_rows(matrix))
    if signs:
        restored = _inverse(restored, signs)
    return restored


def _inverse(restored, signs):
    if len(signs) * 8 != restored.shape[1]:
        raise ValueError("Wrong rotation width")
    rot = RandomizedHadamard(restored.shape[1], block=128, seed=0)
    mask = np.unpackbits(np.frombuffer(signs, np.uint8), bitorder="little")
    rot.signs.copy_(torch.from_numpy(mask).to(torch.int8) * 2 - 1)
    return rot.inverse_activation(restored)


def ternary_size(rows, width):
    if rows < 1 or width < 1 or width % trits.GROUP_SIZE:
        raise ValueError("Invalid ternary dimensions")
    blocks = rows * (width // trits.GROUP_SIZE)
    return _TRIT_HEADER.size + width // 8 + blocks * trits.BLOCK_BYTES


def pack_ternary(weight, seed):
    """Use the existing signed trit initializer and its canonical 28-byte blocks."""
    rows, width = weight.shape
    expected = ternary_size(rows, width)
    module = torch.nn.Linear(width, rows, bias=False, device="meta")
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    packed = trits.TritLinear.from_linear(module, block=128, seed=seed)
    signs = np.packbits(packed.act_rotation.signs.numpy() > 0, bitorder="little").tobytes()
    body = signs + packed.blocks.numpy().tobytes()
    frame = _TRIT_HEADER.pack(b"RQT1", rows, width, hashlib.sha256(body).digest()) + body
    if len(frame) != expected:
        raise ValueError("Unexpected ternary length")
    return frame


def unpack_ternary(frame, rows, width):
    if len(frame) != ternary_size(rows, width):
        raise ValueError("Wrong ternary length")
    magic, h, w, digest = _TRIT_HEADER.unpack_from(frame)
    body = frame[_TRIT_HEADER.size :]
    if (magic, h, w) != (b"RQT1", rows, width) or hashlib.sha256(body).digest() != digest:
        raise ValueError("Invalid ternary frame")
    blocks = np.frombuffer(body, dtype=np.uint8, offset=w // 8).reshape(h, -1, trits.BLOCK_BYTES)
    codes, scales = trits.unpack_trits(torch.from_numpy(blocks.copy()), w)
    matrix = codes.view(h, -1, trits.GROUP_SIZE) * scales.float().unsqueeze(-1)
    return _inverse(matrix.flatten(1), body[: w // 8])


def _decode(raw, meta, scale_bytes):
    width, rows, _ = meta["shape"]
    gguf = hub.gguf()
    kind = gguf.GGMLQuantizationType[meta["type"]]
    matrix = gguf.dequantize(np.frombuffer(raw, np.uint8).reshape(rows, -1), kind)
    weight = torch.from_numpy(np.array(matrix, dtype=np.float32, copy=True))
    if scale_bytes:
        (scale,) = struct.unpack("<f", scale_bytes)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid external scale")
        weight.mul_(scale)
    if weight.shape != (rows, width) or not torch.isfinite(weight).all() or not weight.any():
        raise ValueError("Wrong shape or invalid expert")
    return weight


def _ranges(index, name, first, count):
    meta = index["tensors"][name]
    width, _, experts = meta["shape"]
    if width % 128 or first < 0 or count < 1 or first + count > experts:
        raise ValueError("Invalid expert range")
    one, extra = divmod(meta["bytes"], experts)
    if extra:
        raise ValueError("Unaligned expert bank")
    parts = [(meta["offset"] + first * one, count * one)]
    scale = index["tensors"].get(name.removesuffix(".weight") + ".scale")
    if meta["type"] == "NVFP4":
        if not scale or scale["type"] != "F32" or scale["shape"] != [experts]:
            raise ValueError("Wrong external scale inventory")
        parts.append((scale["offset"] + 4 * first, 4 * count))
    elif scale is not None:
        raise ValueError("Unsupported scale")
    return parts


def _plan(key, source, control):
    names = ("gate_up", "down") if key == "inkling" else ("gate", "up", "down")
    if source["architecture"] != control["architecture"]:
        raise ValueError("Mismatched model architectures")
    for layer, first, count in SAMPLES[key]:
        for role in names:
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            a, b = (idx["tensors"][name] for idx in (source, control))
            if a["shape"] != b["shape"] or a["type"] not in _LAYOUT:
                raise ValueError("Incompatible projection layouts")
            ranges = [_ranges(idx, name, first, count) for idx in (source, control)]
            yield name, first, count, ranges


def _statistics(candidate, source, control):
    def discrepancy(reference):
        energy = reference.double().square().sum().item()
        return {"error2": (candidate.double() - reference).square().sum().item(), "energy": energy}

    return {"vs_input": discrepancy(source), "vs_control": discrepancy(control)}


def _compare(item, src, ctrl, raw, scale, lib):
    name = item["name"]
    seed = int.from_bytes(
        hashlib.sha256(f"{name}/{item['expert']}".encode()).digest()[:8], "little"
    )
    kind = item["input_type"]
    exact = pack_exact(raw, kind, scale, lib)
    if unpack_exact(exact, kind, lib) != (raw, scale):
        raise ValueError("Original GGUF blocks failed the round trip")
    entry = {"input": dict(bytes=len(raw) + len(scale), **_statistics(src, src, ctrl))}
    entry["lossless"] = dict(bytes=len(exact), sha256=_sha(exact), **_statistics(src, src, ctrl))
    for tag, bits, rotate in (("plain3", 3, False), ("rot3", 3, True), ("rot4", 4, True)):
        encoded = pack_rotquant(src, bits, rotate, seed, lib)
        rec = unpack_rotquant(encoded, lib)
        entry[tag] = dict(bytes=len(encoded), sha256=_sha(encoded), **_statistics(rec, src, ctrl))
    return entry


def _summary(records, policy):
    def pick(row):
        if policy.startswith("rot3_down"):
            if ".ffn_down_exps." in row["name"]:
                return "lossless" if policy == "rot3_down_exact" else "rot4"
            return "rot3"
        return policy

    n = sum(row["weights"] for row in records)
    reference_bytes = sum(row["trials"]["input"]["bytes"] for row in records)
    chosen = [row["trials"][pick(row)] for row in records]
    size = sum(m["bytes"] for m in chosen)

    def nmse(k):
        return math.fsum(m[k]["error2"] for m in chosen) / math.fsum(m[k]["energy"] for m in chosen)

    return {
        "bytes": size,
        "bits_per_weight": 8 * size / n,
        "saved_percent": 100 * (1 - size / reference_bytes),
        "nmse_vs_input": nmse("vs_input"),
        "nmse_vs_control": nmse("vs_control"),
    }


def _read(index, spans):
    chunks = [hub.read(index, offset, size) for offset, size in spans]
    if any(len(b) != size for b, (_, size) in zip(chunks, spans, strict=True)):
        raise ValueError("Truncated expert slice")
    return chunks[0], chunks[1] if len(chunks) == 2 else b""


@torch.inference_mode()
def run(key, lib):
    source, control = (hub.load(key, control=c) for c in (False, True))
    plan = list(_plan(key, source, control))
    totals = [sum(size for *_, spans in plan for _, size in spans[i]) for i in range(2)]
    if max(totals) > 60 << 20:
        raise ValueError("Sample exceeds the per-file range budget")
    records = []
    for name, first, count, spans in plan:
        print(key, name, first, count, flush=True)
        a, b = [idx["tensors"][name] for idx in (source, control)]
        chunks = [_read(idx, ranges) for idx, ranges in zip((source, control), spans, strict=True)]
        for j in range(count):
            data = []
            item = {
                "name": name,
                "expert": first + j,
                "shape": a["shape"][:2],
                "input_type": a["type"],
                "control_type": b["type"],
                "weights": math.prod(a["shape"][:2]),
            }
            for idx, (raw, scales), meta, ranges in zip(
                ("input", "control"), chunks, (a, b), spans, strict=True
            ):
                stride = len(raw) // count
                part = raw[j * stride : (j + 1) * stride]
                scale = scales[4 * j : 4 * j + 4]
                item[idx] = {
                    "offset": ranges[0][0] + j * stride,
                    "size": stride,
                    "sha256": _sha(part),
                }
                if scale:
                    item[idx].update(scale_offset=ranges[1][0] + 4 * j, scale_hex=scale.hex())
                data.append((part, scale, _decode(part, meta, scale)))
            raw, scale, src = data[0]
            item["trials"] = _compare(item, src, data[1][2], raw, scale, lib)
            records.append(item)

    def identity(d):
        return {
            k: d[k]
            for k in ("gguf", "file", "revision", "sha256", "header_sha256", "tier", "architecture")
        }

    return {
        "input": identity(source),
        "control": identity(control),
        "read_bytes": totals,
        "physical_experts": sum(c for _, _, c in SAMPLES[key]),
        "weights": sum(r["weights"] for r in records),
        "profiles": {p: _summary(records, p) for p in ("input", *POLICIES)},
        "records": records,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--models", nargs="+", choices=tuple(SAMPLES), default=list(SAMPLES))
    args = cli.parse_args()
    if args.output.exists() or len(set(args.models)) != len(args.models):
        cli.error("use a new output file and distinct model keys")
    torch.set_num_threads(2)
    result = {
        "format": "shortlist-expert-pilot-v1",
        "qualified": False,
        "full_model": False,
        "perplexity": None,
        "routing": None,
        "source": "GGUF byte ranges",
        "metric": "sum squared weight error / sum reference weight energy",
        "storage": "one frame per projection, excluding the parent GGUF directory",
        "group": 128,
        "scale_bits": 8,
        "mse_grid": 9,
        "models": {},
    }
    with entropy._compiled() as lib:
        for key in args.models:
            result["models"][key] = run(key, lib)
            print(key, result["models"][key]["profiles"], flush=True)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
