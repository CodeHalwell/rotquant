"""Compact Qwen4 text body excluding the MoEs and the separately packed PLE table.

Input embeddings and the untied LM head are independent projections. Dense
matrices use signed FWHT128, Gaussian codes and one FP16 scale per group.
Reload expands bounded chunks to CPU BF16 for the existing text-model builder.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rotquant.auto_calibration import _seed
from rotquant.checkpoint import _sha256
from rotquant.pack import _unpack_words
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard, fwht
from scripts import prepare_qwen4_prefix as prep
from scripts.prepare_qwen4_full import HEAD, TEXT

FORMAT = "rotquant-qwen4-body-v1"
PAYLOAD = "body.safetensors"
VOCAB = ("embed_tokens.weight", HEAD)
SOURCE_BYTES = 5_356_939_800
COUNT = 694
GROUP = 128
CHUNK = 1 << 23
DTYPES = {"BF16": torch.bfloat16, "I64": torch.long}


def _bits(value, *, protect=False):
    if type(value) is not int or not (value in (4, 5, 6) or (protect and value == 16)):
        raise ValueError("Expected W4, W5 or W6, or 16 for a protected override")
    return value


def _precision(name, shape, bits, vocab_bits, overrides, used):
    matches = [k for k in overrides if name == k or name.endswith("." + k)]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous precision for {name}")
    if matches:
        used.add(matches[0])
        return _bits(overrides[matches[0]], protect=True)
    if name in VOCAB:
        return vocab_bits
    # Preserve small recurrent control gates, residual injection, norms,
    # convolutions and all integer hash buffers without rounding.
    if len(shape) == 2 and shape[0] >= 128 and shape[1] % GROUP == 0:
        return bits
    return 16


def _inventory(cache):
    path = cache / "sources.json"
    data = json.loads(path.read_bytes())
    if data["revision"] != prep.REVISION or data["audit_sha256"] != prep.DIGEST:
        raise ValueError("Unexpected Qwen4 source revision")
    inventory = {
        k.removeprefix(TEXT): spec
        for k, spec in data["inventory"].items()
        if (k.startswith(TEXT) or k == HEAD) and ".mlp." not in k and prep.TABLE not in k
    }
    if any(Path(v["shard"]).name != v["shard"] for v in inventory.values()):
        raise ValueError("Invalid source shard")
    return inventory, _sha256(path)


def _layout(entries):
    if len(entries) != COUNT or not set(VOCAB).issubset(entries):
        raise ValueError("Incomplete Qwen4 body")
    size = 0
    for spec in entries.values():
        shape, dtype = spec["shape"], spec["dtype"]
        if not shape or any(type(n) is not int or n <= 0 for n in shape) or dtype not in DTYPES:
            raise ValueError("Invalid source tensor")
        if _bits(spec["bits"], protect=True) != 16 and (
            dtype != "BF16" or len(shape) != 2 or shape[1] % GROUP
        ):
            raise ValueError("Expected group-aligned BF16 matrix")
        size += math.prod(shape) * DTYPES[dtype].itemsize
    if size != SOURCE_BYTES:
        raise ValueError("Wrong Qwen4 body size")
    return size


def _plan(inventory, bits, vocab_bits, overrides):
    used = set()
    entries = {}
    for name, desc in inventory.items():
        shape = desc["shape"]
        entries[name] = {
            "shape": shape,
            "dtype": desc["dtype"],
            "bits": _precision(name, shape, bits, vocab_bits, overrides, used),
        }
    if used != set(overrides):
        raise ValueError("Unknown body precision override")
    _layout(entries)
    return entries


def _words(codes, bits):
    # Eight codes occupy exactly 'bits' bytes. Pack them into the low
    # 32/40/48 bits of an int64 lane and emit consecutive little-endian bytes.
    shifts = torch.arange(8, device=codes.device) * bits
    lanes = (codes.view(-1, 8).long() << shifts).sum(-1)
    shifts = torch.arange(bits, device=codes.device) * 8
    return (lanes[:, None] >> shifts).byte().flatten().view(torch.int32)


def _quantizer(bits, device):
    q = Quantizer(
        QuantConfig(
            bits=bits,
            group_size=GROUP,
            scale="mse_search",
            mse_search_grid=17,
            mse_search_lo=0.68,
            mse_search_hi=1.32,
        )
    )
    q.codebook = q.codebook.to(device)
    return q


def _fit(x, q):
    # Refine the winning RMS multiplier by least squares for its assigned
    # symbols, then assign once more against the actual stored scale.
    groups = x.reshape(-1, GROUP)
    selected = q.select_scales(groups)
    levels, _ = q.codebook.quantize(groups / selected)
    scale = (groups * levels).sum(1) / levels.square().sum(1)
    stored = scale.half()
    # A zero source group reconstructs exactly even with an even-sized codebook.
    codes = q.codebook.encode(groups / stored.float().clamp_min(2**-24)[:, None])
    return _words(codes, q.cfg.bits), stored


def _slices(shape):
    rows, width = shape
    stride = max(1, CHUNK // width)
    for start in range(0, rows, stride):
        yield slice(start, min(rows, start + stride))


def _encode(name, source, q, device):
    rows, width = source.shape
    rotation = RandomizedHadamard(width, GROUP, seed=_seed(name, 0, 0), device=device)
    words = torch.empty((rows, width // 32 * q.cfg.bits), dtype=torch.int32)
    scales = torch.empty((rows, width // GROUP), dtype=torch.float16)
    for part in _slices(source.shape):
        values = source[part].to(device=device, dtype=torch.float32)
        packed, stored = _fit(rotation.rotate_weight(values), q)
        words[part].copy_(packed.view_as(words[part]))
        scales[part].copy_(stored.view_as(scales[part]))
    if not torch.isfinite(scales).all() or (scales < 0).any():
        raise ValueError(f"Invalid scale for {name}")
    return {"words": words, "scales": scales, "signs": rotation.signs.cpu()}


def _pack(cache, inventory, entries, device):
    quantizers = {}
    tensors = {}
    for name, spec in entries.items():
        x = prep.tensor(cache, inventory[name])
        bits = spec["bits"]
        if bits == 16:
            tensors[name] = x
            continue
        if bits not in quantizers:
            quantizers[bits] = q = _quantizer(bits, device)
            tensors[f"book_{bits}"] = q.codebook.centroids.cpu()
        parts = _encode(name, x, quantizers[bits], device)
        tensors.update({f"{name}.{k}": v for k, v in parts.items()})
    return tensors


@torch.inference_mode()
def compress(cache, output, *, bits=5, vocab_bits=5, device="cuda", overrides=None):
    """Pack a fresh body. Optional key/suffix overrides accept 4, 5, 6, or 16 for BF16."""
    cache, output = Path(cache), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    inventory, source = _inventory(cache)
    entries = _plan(inventory, _bits(bits), _bits(vocab_bits), overrides or {})
    tensors = _pack(cache, inventory, entries, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        payload = Path(folder) / PAYLOAD
        save_file(tensors, payload)
        meta = {
            "format": FORMAT,
            "revision": prep.REVISION,
            "source_sha256": source,
            "payload_sha256": _sha256(payload),
            "entries": entries,
        }
        manifest = Path(folder) / "manifest.json"
        manifest.write_text(json.dumps(meta, sort_keys=True, separators=(",", ":")) + "\n")
        receipt = {
            "source_sha256": source,
            "source_bytes": SOURCE_BYTES,
            "manifest_sha256": _sha256(manifest),
            "artifact_bytes": manifest.stat().st_size + payload.stat().st_size,
            "tensor_bytes": sum(t.nbytes for t in tensors.values()),
            "bits": bits,
            "vocab_bits": vocab_bits,
            "overrides": overrides or {},
            "quantized": sum(spec["bits"] != 16 for spec in entries.values()),
        }
        output.mkdir()
        payload.rename(output / PAYLOAD)
        manifest.rename(output / "manifest.json")
    return receipt


def _tensor(handle, name, shape, dtype):
    value = handle.get_tensor(name)
    if value.dtype != dtype or tuple(value.shape) != tuple(shape):
        raise ValueError(f"Invalid packed body tensor {name}")
    return value


def _decode(handle, name, spec, book, device):
    rows, width = spec["shape"]
    bits = spec["bits"]
    words = _tensor(handle, name + ".words", (rows, width // 32 * bits), torch.int32)
    scales = _tensor(handle, name + ".scales", (rows, width // GROUP), torch.float16)
    signs = _tensor(handle, name + ".signs", (width,), torch.int8)
    if not (signs.abs() == 1).all() or not torch.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid rotation or scales")
    signs = signs.to(device)
    result = torch.empty((rows, width), dtype=torch.bfloat16)
    for part in _slices(spec["shape"]):
        idx = _unpack_words(words[part].flatten().to(device), bits)
        groups = book.index_select(0, idx).view(-1, GROUP)
        groups *= scales[part].to(device=device, dtype=torch.float32).reshape(-1, 1)
        restored = fwht(groups).view(-1, width) * signs
        result[part].copy_(restored.bfloat16())
    return result


@torch.inference_mode()
def load_body(output, manifest_sha256, device="cuda"):
    """Verify both digests and return independent vocabulary matrices and full CPU state."""
    output = Path(output)
    path = output / "manifest.json"
    if _sha256(path) != manifest_sha256:
        raise ValueError("Wrong body manifest digest")
    meta = json.loads(path.read_bytes())
    if meta.get("format") == "rotquant-qwen4-mixed-body-v2":
        from scripts import qwen4_reference_body

        return qwen4_reference_body.load(output, manifest_sha256, device)
    if meta["format"] != FORMAT or meta["revision"] != prep.REVISION:
        raise ValueError("Unexpected Qwen4 body revision or format")
    if _sha256(output / PAYLOAD) != meta["payload_sha256"]:
        raise ValueError("Wrong body payload digest")
    entries = meta["entries"]
    _layout(entries)
    state, books = {}, {}
    with safe_open(output / PAYLOAD, framework="pt", device="cpu") as handle:
        for name, spec in entries.items():
            bits = spec["bits"]
            if bits == 16:
                state[name] = _tensor(handle, name, spec["shape"], DTYPES[spec["dtype"]])
                continue
            if bits not in books:
                book = _tensor(handle, f"book_{bits}", (1 << bits,), torch.float32)
                if not torch.isfinite(book).all():
                    raise ValueError("Invalid body codebook")
                books[bits] = book.to(device)
            state[name] = _decode(handle, name, spec, books[bits], device)
    return state
