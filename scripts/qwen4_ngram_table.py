"""Pack and serve the complete Qwen4 n-gram table from an offline source cache.

Each part uses the probe's signed Hadamard, Gaussian MSE search and FP16 scales.
An interrupted run can reuse committed parts in the same output directory. The
final manifest pins the numeric order, payload digests and shared codebook.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from rotquant.checkpoint import _sha256
from rotquant.pack import _unpack_words
from rotquant.quantize import QuantConfig, Quantizer, _quantize_groups, _storage_scales
from rotquant.rotate import RandomizedHadamard, fwht
from scripts import prepare_qwen4_prefix as prep
from scripts.qwen4_layer_pack import _words

PARTS, ROWS, WIDTH = 128, 1_250_028, 128
BATCH = 65_536
PREFIX = prep.PREFIX + "1." + prep.TABLE
FORMAT = "rotquant-qwen4-ngram-v1"
MANIFEST = "manifest.json"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _sources(cache):
    path = cache / "sources.json" if cache.is_dir() else cache
    data = json.loads(path.read_bytes())
    if data["revision"] != prep.REVISION or data["audit_sha256"] != prep.DIGEST:
        raise ValueError("Wrong source revision or audit")
    names = [f"{PREFIX}{i}.weight" for i in range(PARTS)]
    inventory = data["inventory"]
    if set(names) != {k for k in inventory if k.startswith(PREFIX)}:
        raise ValueError("Incomplete n-gram inventory")
    parts = [inventory[name] for name in names]
    for spec in parts:
        if (
            spec["dtype"] != "BF16"
            or spec["shape"] != [ROWS, WIDTH]
            or spec["stop"] - spec["start"] != ROWS * WIDTH * 2
            or Path(spec["shard"]).name != spec["shard"]
            or not re.fullmatch("[0-9a-f]{64}", spec["sha256"])
        ):
            raise ValueError("Unexpected n-gram source layout")
    return path.parent, parts


def verify_sources(cache, output, digest):
    _, parts = _sources(cache)
    manifest = output / MANIFEST
    if _sha256(manifest) != digest:
        raise ValueError("N-gram manifest checksum mismatch")
    config = json.loads(manifest.read_bytes())["config"]
    if config["sources"] != [spec["sha256"] for spec in parts]:
        raise ValueError("N-gram shards differ from the teacher source")


def _layout(bits):
    if type(bits) is not int or bits not in (3, 4):
        raise ValueError("Expected W3 or W4")
    return {
        "format": FORMAT,
        "revision": prep.REVISION,
        "audit_sha256": prep.DIGEST,
        "bits": bits,
        "parts": PARTS,
        "rows_per_part": ROWS,
        "width": WIDTH,
        "scale_bits": 16,
        "scale": "mse_search",
        "codebook": "gaussian",
        "rotation_seed": "part",
    }


def _decode(words, scales, signs, book, bits):
    codes = _unpack_words(words.flatten(), bits)
    y = book.index_select(0, codes).view(-1, WIDTH) * scales.float()
    return (fwht(y) * signs).bfloat16().float()


def _stats(x, y):
    # Only the row reductions are accumulated in FP64.
    power = x.square().sum(1)
    return torch.stack(
        [
            (x - y).square().sum(1).sum(dtype=torch.float64),
            power.sum(dtype=torch.float64),
            nn.functional.cosine_similarity(x, y).sum(dtype=torch.float64),
            (power == 0).sum(dtype=torch.float64),
        ]
    )


def _pack(source, i, q, device):
    bits = q.cfg.bits
    rotation = RandomizedHadamard(WIDTH, block=WIDTH, seed=i, device=device)
    words = torch.empty((ROWS, 4 * bits), dtype=torch.int32, device="cpu")
    scales = torch.empty((ROWS, 1), dtype=torch.float16, device="cpu")
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    for start in range(0, ROWS, BATCH):
        rows = slice(start, start + BATCH)
        x = source[rows].to(device=device, dtype=torch.float32)
        rotated = rotation.rotate_weight(x)
        stored = _storage_scales(q.select_scales(rotated), 16)
        _, codes = _quantize_groups(rotated, stored, q.codebook, WIDTH)
        packed = _words(codes, bits).view(len(x), -1)
        y = _decode(packed, stored, rotation.signs, q.codebook.centroids, bits)
        stats += _stats(x, y)
        words[rows].copy_(packed)
        scales[rows].copy_(stored)
    return {"words": words, "scales": scales, "signs": rotation.signs.cpu()}, stats.tolist()


def _commit(output, i, plan, tensors, stats):
    # Publish the digest and the payload in one rename. A killed job cannot
    # leave an apparently complete but unhashed shard inside the directory.
    metadata = {"plan": plan, "part": str(i), "stats": _json(stats)}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "part.safetensors"
        save_file(tensors, path, metadata=metadata)
        digest = _sha256(path)
        final = output / f"{i:03d}-{digest}.safetensors"
        path.rename(final)
    return _receipt(final, i, digest, stats)


def _receipt(path, i, digest, stats):
    return {"part": i, "sha256": digest, "bytes": path.stat().st_size, "stats": stats}


def _verify(path, i, plan, digest):
    if path.is_symlink() or _sha256(path) != digest:
        raise ValueError(f"N-gram part {i} checksum mismatch")
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
    if not meta or meta.get("plan") != plan or meta.get("part") != str(i):
        raise ValueError(f"Incompatible n-gram part {i}")
    return _receipt(path, i, digest, json.loads(meta["stats"]))


def _resume(output, plan):
    found = {}
    for path in output.iterdir():
        if path.name == MANIFEST:
            continue
        match = re.fullmatch(r"(\d{3})-([0-9a-f]{64})\.safetensors", path.name)
        if match is None or int(match[1]) >= PARTS or int(match[1]) in found:
            raise FileExistsError(f"Unexpected output file {path}")
        i = int(match[1])
        found[i] = _verify(path, i, plan, match[2])
    if (output / MANIFEST).exists() and len(found) != PARTS:
        raise ValueError("Completed n-gram artifact has missing parts")
    return found


def _metrics(parts):
    error, power, cosine, zero = map(sum, zip(*(p["stats"] for p in parts), strict=True))
    rows = PARTS * ROWS
    if power <= 0 or zero >= rows:
        raise ValueError("Degenerate n-gram table")
    return {
        "mse": error / (rows * WIDTH),
        "relative_squared_error": error / power,
        "mean_row_cosine": cosine / (rows - zero),
        "zero_source_rows": int(zero),
    }


def _finish(output, config, parts):
    metrics = _metrics(parts)
    manifest = {"config": config, "parts": parts, "metrics": metrics}
    path = output / MANIFEST
    raw = (_json(manifest) + "\n").encode()
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError("Existing n-gram manifest mismatch")
    else:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / MANIFEST
            staged.write_bytes(raw)
            staged.rename(path)
    bits = config["layout"]["bits"]
    rows = PARTS * ROWS
    return {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "artifact_bytes": sum(part["bytes"] for part in parts) + len(raw),
        "tensor_bytes": rows * (bits * 16 + 2) + PARTS * WIDTH + (1 << bits) * 4,
        "source_bytes": rows * WIDTH * 2,
        "bits": bits,
        "rows": rows,
        "parts": PARTS,
        **metrics,
    }


@torch.inference_mode()
def compress(cache, output, bits=3, device="cuda"):
    """Pack from sources.json or its directory, resuming only the identical plan."""
    layout = _layout(bits)
    root, specs = _sources(Path(cache))
    q = Quantizer(
        QuantConfig(
            bits=bits, group_size=WIDTH, codebook="gaussian", scale="mse_search", scale_bits=16
        )
    )
    config = {
        "layout": layout,
        "sources": [spec["sha256"] for spec in specs],
        "centroids": q.codebook.centroids.tolist(),
    }
    plan = _digest(config)
    q.codebook = q.codebook.to(device)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    found = _resume(output, plan)
    parts = []
    for i, spec in enumerate(specs):
        if i in found:
            parts.append(found[i])
            continue
        tensors, stats = _pack(prep.tensor(root, spec), i, q, device)
        parts.append(_commit(output, i, plan, tensors, stats))
        del tensors
        if i == 0 or (i + 1) % 8 == 0:
            print(f"Packed n-gram W{bits} {i + 1}/{PARTS}", flush=True)
    return _finish(output, config, parts)


class NGramTable(nn.Module):
    """Gather only requested packed rows. Out-of-range IDs return all zeros."""

    def __init__(self, bits, book, device):
        super().__init__()
        self.bits = bits
        self.num_embeddings = PARTS * ROWS
        self.embedding_dim = WIDTH
        self.rows_per_part = ROWS
        buffers = {
            "weight": torch.empty(0, device=device),
            "words": torch.empty(self.num_embeddings, bits * 4, dtype=torch.int32, device=device),
            "scales": torch.empty(self.num_embeddings, 1, dtype=torch.float16, device=device),
            "signs": torch.empty(PARTS, WIDTH, dtype=torch.int8, device=device),
            "book": book.to(device),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value, persistent=False)

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())

    def lookup(self, ids):
        if ids.dtype not in (torch.int32, torch.int64) or ids.device != self.weight.device:
            raise ValueError("Expected integer n-gram IDs on the lookup device")
        if ids.numel() == 0:
            return self.weight.new_empty((*ids.shape, WIDTH), dtype=torch.float32)
        # W4 exceeds 2^31 storage words. Use int64 indexing even for int32 IDs.
        flat = ids.reshape(-1).long()
        safe = flat.clamp(0, self.num_embeddings - 1)
        y = _decode(
            self.words.index_select(0, safe),
            self.scales.index_select(0, safe),
            self.signs.index_select(0, safe // self.rows_per_part),
            self.book,
            self.bits,
        )
        return y.masked_fill_((safe != flat)[:, None], 0).reshape(*ids.shape, WIDTH)

    def forward(self, ids):
        return self.lookup(ids)


def _copy_part(table, i, path):
    rows = slice(i * ROWS, (i + 1) * ROWS)
    targets = {"words": table.words[rows], "scales": table.scales[rows], "signs": table.signs[i]}
    with safe_open(path, framework="pt", device="cpu") as f:
        if set(f.keys()) != targets.keys():
            raise ValueError("Unexpected n-gram tensors")
        for name, target in targets.items():
            value = f.get_tensor(name)
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"Unexpected packed n-gram {name} layout")
            target.copy_(value)


@torch.inference_mode()
def load_table(output, manifest_sha256, device="cuda"):
    """Reload from pinned packed parts alone, with one resident allocation per buffer."""
    output = Path(output)
    raw = (output / MANIFEST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("N-gram manifest checksum mismatch")
    data = json.loads(raw)
    config, parts = data["config"], data["parts"]
    bits = config["layout"]["bits"]
    if config["layout"] != _layout(bits) or len(parts) != PARTS or len(config["sources"]) != PARTS:
        raise ValueError("Invalid n-gram manifest layout")
    book = torch.tensor(config["centroids"], dtype=torch.float32)
    if book.shape != (1 << bits,) or not torch.isfinite(book).all():
        raise ValueError("Invalid n-gram codebook")
    plan = _digest(config)
    table = NGramTable(bits, book, device)
    for i, record in enumerate(parts):
        digest = record["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid n-gram digest")
        path = output / f"{i:03d}-{digest}.safetensors"
        if _verify(path, i, plan, digest) != record:
            raise ValueError(f"N-gram receipt mismatch for part {i}")
        _copy_part(table, i, path)
    return table.eval()
