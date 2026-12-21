"""Direct BF16 block allocation for Qwen4 attention and hyper-connections.

The reference is the independent 'fine' export. The learned sparse expert
repairs are unchanged. Only the selected body tensors come from the source
cache. Count exactly the same byte stream for an in-memory test and export.
"""

import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from scripts import qwen4_reference_blocks as blocks
from scripts import qwen4_small_body as body

FORMAT = "rotquant-qwen4-mixed-body-v2"
ENTRIES = "a37c59c31c2e717649236b2bd3084bb75bfdfa5018d19f2060c236e433bae56f"
SOURCE = "5754d54108838c66e904365697f25be902e804ec4d08b5725efd4df336cfe4cc"
PARENT = "6b7db9f351b01dcc2ee0d70da711432d41b13e8d79b8a393d98982055cfd7533"
COUNTS = {"attention": 130, "joint": 293, "mixers": 160, "protected": 161, "balanced": 252}
MODES = tuple(COUNTS)
TYPES = {
    torch.long: "I64",
    torch.float32: "F32",
    torch.int32: "I32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int8: "I8",
    torch.uint8: "U8",
}


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def mapping(entries, mode):
    """Generate an explicit map against the pinned source layout, including protected tensors."""
    if mode not in MODES or hashlib.sha256(canonical(entries)).hexdigest() != ENTRIES:
        raise ValueError("Unknown Qwen4 body plan or tensor layout")
    out = {}
    for name, spec in entries.items():
        if (
            mode in ("attention", "joint", "balanced")
            and ".linear_attn." in name
            and spec["bits"] == 4
        ):
            out[name] = "Q4_K"
        if mode in ("attention", "joint") and ".self_attn." in name and spec["bits"] == 5:
            out[name] = "Q5_K"
        if mode != "attention" and "_hyper_connection." in name:
            if name.endswith(".input_mix_weight_down.weight"):
                out[name] = "Q8_0" if mode in ("joint", "protected") else "Q6_K"
            if name.endswith(".input_mix_weight_up.weight"):
                out[name] = "Q4_K"
    if mode in ("joint", "protected", "balanced"):
        out["layers.1.ple.key_proj.weight"] = "Q6_K"
    if mode in ("joint", "balanced"):
        out["layers.1.ple.value_proj.weight"] = "Q8_0"
    if mode == "joint":
        out["lm_head.weight"] = "IQ4_XS"
    if len(out) != COUNTS[mode]:
        raise ValueError("Incomplete Qwen4 block map")
    return out


def emit(tensors, stream=None):
    """Stream dense CPU tensors in safetensors layout. A dry run hashes every emitted byte."""
    fields = {}
    pos = 0
    for name, v in sorted(tensors.items(), key=lambda kv: (-kv[1].element_size(), kv[0])):
        if (
            name == "__metadata__"
            or v.dtype not in TYPES
            or v.device.type != "cpu"
            or not v.is_contiguous()
            or not v.numel()
        ):
            raise ValueError("Expected nonempty contiguous CPU tensors")
        fields[name] = {
            "dtype": TYPES[v.dtype],
            "shape": list(v.shape),
            "data_offsets": [pos, pos + v.nbytes],
        }
        pos += v.nbytes
    raw = canonical(fields)
    raw += b" " * (-len(raw) % 8)
    if not fields or len(raw) > 100_000_000:
        raise ValueError("Unexpected safetensors header")
    digest = hashlib.sha256()

    def consume(buf):
        digest.update(buf)
        if stream is not None and stream.write(buf) != len(buf):
            raise OSError("Short write")

    consume(struct.pack("<Q", len(raw)) + raw)
    for name in fields:
        consume(memoryview(tensors[name].reshape(-1).view(torch.uint8).numpy()).cast("B"))
    return digest.hexdigest(), 8 + len(raw) + pos, pos


def _meta(folder):
    path = folder / "manifest.json"
    if path.is_symlink() or body._sha256(path) != PARENT:
        raise ValueError("Wrong fine body")
    meta = json.loads(path.read_bytes())
    src = folder / body.PAYLOAD
    if src.is_symlink() or body._sha256(src) != meta["payload_sha256"]:
        raise ValueError("Wrong fine body payload")
    return meta, load_file(src)


@torch.inference_mode()
def encode(folder, cache, mode, threads, *, attention=None, importance=None):
    meta, frames = _meta(folder)
    inventory, pin = body._inventory(cache)
    if pin != SOURCE:
        raise ValueError("Wrong source")
    entries = meta["entries"]
    quant = mapping(entries, mode)
    for j, (k, kind) in enumerate(sorted(quant.items())):
        spec = entries[k]
        if spec["bits"] == 16:
            del frames[k]
        else:
            for part in ("words", "signs", "scales"):
                del frames[k + "." + part]
        if attention is not None and k in attention[0]["ggml"]:
            if attention[0]["ggml"][k] != kind:
                raise ValueError("Wrong reusable format")
            frames[k + ".ggml"] = attention[1][k + ".ggml"]
        else:
            weight = body.prep.tensor(cache, inventory[k])
            if list(weight.shape) != spec["shape"] or weight.dtype != torch.bfloat16:
                raise ValueError("Unexpected original body weight")
            column = None
            if importance is not None and kind != "Q8_0" and ".ple." not in k:
                column = importance[k]
            frames[k + ".ggml"] = blocks.encode(weight, kind, threads=threads, importance=column)
            del weight
        if (j + 1) % 40 == 0:
            print("Packed", j + 1, "of", len(quant), flush=True)
    meta.update(format=FORMAT, allocation=mode, ggml=quant)
    return meta, frames


def receipt(meta, frames, folder=None):
    if folder is not None:
        folder.mkdir()
        with (folder / body.PAYLOAD).open("xb") as f:
            pin, n, raw = emit(frames, f)
    else:
        pin, n, raw = emit(frames)
    meta["payload_sha256"] = pin
    packed = canonical(meta) + b"\n"
    if folder is not None:
        with (folder / "manifest.json").open("xb") as f:
            f.write(packed)
    return {
        "source_sha256": SOURCE,
        "source_bytes": body.SOURCE_BYTES,
        "tensor_bytes": raw,
        "artifact_bytes": n + len(packed),
        "manifest_sha256": hashlib.sha256(packed).hexdigest(),
        "format": FORMAT,
        "allocation": meta["allocation"],
        "counts": dict(Counter(meta["ggml"].values())),
    }


def decode(meta, handle, device="cpu", threads=4, *, names=None):
    if (
        meta["format"] != FORMAT
        or meta["revision"] != body.prep.REVISION
        or meta["source_sha256"] != SOURCE
    ):
        raise ValueError("Unexpected mixed body")
    entries = meta["entries"]
    quant = mapping(entries, meta["allocation"])
    if quant != meta["ggml"]:
        raise ValueError("Changed block map")
    state, books = {}, {}
    for name, spec in entries.items():
        if names is not None and name not in names:
            continue
        bits = spec["bits"]
        if name in quant:
            rows, width = spec["shape"]
            kind = quant[name]
            frame = body._tensor(
                handle, name + ".ggml", (rows, blocks.stride(width, kind)), torch.uint8
            )
            state[name] = blocks.decode(frame, kind, threads=threads)
        elif bits == 16:
            state[name] = body._tensor(handle, name, spec["shape"], body.DTYPES[spec["dtype"]])
        else:
            if bits not in books:
                book = body._tensor(handle, f"book_{bits}", (1 << bits,), torch.float32)
                if not torch.isfinite(book).all():
                    raise ValueError("Invalid book")
                books[bits] = book.to(device)
            state[name] = body._decode(handle, name, spec, books[bits], device)
    return state


def load(folder, manifest_sha256, device):
    root = Path(folder)
    path = root / "manifest.json"
    if path.is_symlink() or body._sha256(path) != manifest_sha256:
        raise ValueError("Wrong mixed body pin")
    meta = json.loads(path.read_bytes())
    payload = root / body.PAYLOAD
    if payload.is_symlink() or body._sha256(payload) != meta["payload_sha256"]:
        raise ValueError("Wrong mixed body payload")
    with safe_open(payload, framework="pt", device="cpu") as handle:
        return decode(meta, handle, device)
