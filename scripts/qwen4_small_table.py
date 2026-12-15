"""Mixed PTQ1_0/W2/W3 n-gram shards with selective mmap reads and a bounded row cache.

Each 128-value row is independently addressable. The FP16 scale is stored in
the last two bytes of the row. One signed FWHT per shard uses the numeric shard
index as seed. Precision 1 selects five-trit packing, 2 and 3 select Gaussian
scalar codes. Compression uses two least-squares scale updates.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from rotquant import trits
from rotquant.pack import _unpack_words
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard, fwht
from scripts import qwen4_ngram_table as base
from scripts.qwen4_layer_pack import _words

FORMAT = "rotquant-qwen4-small-ngram-v1"
WIDTH = 128
ROW_BYTES = {1: 28, 2: 34, 3: 50}
BATCH = 65_536
verify_sources = base.verify_sources


def _layout(bits):
    if (
        not isinstance(bits, list)
        or len(bits) != base.PARTS
        or any(type(b) is not int or b not in ROW_BYTES for b in bits)
    ):
        raise ValueError("Expected one precision per n-gram part, each 1, 2 or 3")
    return {
        "format": FORMAT,
        "revision": base.prep.REVISION,
        "audit_sha256": base.prep.DIGEST,
        "bits": bits,
        "rows_per_part": base.ROWS,
        "width": WIDTH,
        "rotation_seed": "part",
        "scale": "rms-lsq2-fp16",
    }


def _book(bits):
    cfg = QuantConfig(bits=bits, group_size=WIDTH, codebook="gaussian", scale="rms")
    return Quantizer(cfg).codebook.centroids


def _plan(config, i):
    # A change to an unrelated shard must not invalidate this one.
    layout = config["layout"]
    b = layout["bits"][i]
    return base._digest(
        {
            "layout": {**layout, "bits": b},
            "centroids": config["centroids"].get(str(b)),
            "source": config["sources"][i],
            "part": i,
        }
    )


def _trits(z, rms):
    a = z.abs()
    scale = rms * 1.224
    for _ in range(2):
        keep = a > scale * 0.5
        scale = (a * keep).sum(1, keepdim=True) / keep.sum(
            1, keepdim=True, dtype=torch.float32
        ).clamp_min(1)
    stored = scale.clamp(2**-24, 65504).half()
    codes = torch.where(a > stored.float() * 0.5, z.sign(), 0)
    return trits.pack_trits(codes, stored).squeeze(1)


def _scalar(z, rms, bits, book):
    bounds = (book[1:] + book[:-1]) * 0.5
    scale = rms
    for _ in range(2):
        idx = torch.bucketize(z / scale.clamp_min(2**-24), bounds, out_int32=True)
        q = book.index_select(0, idx.flatten()).view_as(z)
        scale = (q * z).sum(1, keepdim=True) / q.square().sum(1, keepdim=True)
    stored = scale.clamp(2**-24, 65504).half()
    codes = torch.bucketize(z / stored.float(), bounds, out_int32=True)
    if bits == 2:
        shifts = torch.arange(0, 32, 2, dtype=torch.int32, device=z.device)
        words = (codes.view(-1, 16) << shifts).sum(1, dtype=torch.int32)
    else:
        words = _words(codes, bits)
    return torch.cat((words.view(torch.uint8).view(len(z), -1), stored.view(torch.uint8)), dim=1)


def _decode(raw, bits, signs, book):
    if bits == 1:
        codes, scales = trits._decode(raw)
        y = codes.float() * scales.float()[:, None]
    else:
        data = raw[:, :-2].flatten().contiguous().view(torch.int32)
        codes = _unpack_words(data, bits)
        scales = raw[:, -2:].contiguous().view(torch.float16).float()
        y = book.index_select(0, codes).view(-1, WIDTH) * scales
    return (fwht(y) * signs).bfloat16()


def _fit(x, signs, bits, book):
    z = fwht(x * signs)
    rms = z.square().mean(dim=1, keepdim=True).sqrt()
    payload = _trits(z, rms) if bits == 1 else _scalar(z, rms, bits, book)
    restored = _decode(payload, bits, signs, book)
    return payload, base._stats(x, restored.float())


def _pack(source, i, bits, book, device):
    signs = RandomizedHadamard(WIDTH, seed=i, device=device).signs
    raw = torch.empty((len(source), ROW_BYTES[bits]), dtype=torch.uint8, device="cpu")
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    for start in range(0, len(source), BATCH):
        sl = slice(start, start + BATCH)
        x = source[sl].to(device=device, dtype=torch.float32)
        packed, batch_stats = _fit(x, signs, bits, book)
        raw[sl].copy_(packed)
        stats += batch_stats
    return {"rows": raw, "signs": signs.cpu()}, stats.tolist()


def _metrics(stats, rows):
    error, power, cosine, zero = stats
    return {
        "mse": error / (rows * WIDTH),
        "relative_squared_error": error / power if power else None,
        "mean_row_cosine": cosine / (rows - zero) if rows > zero else None,
        "zero_source_rows": int(zero),
    }


@torch.inference_mode()
def probe(cache, device="cuda", rows=1024):
    """Quick unweighted probe from one deterministic span per shard.

    The inventory and file lengths are checked. Hashes in this report cover
    only the sampled spans. compress() checks the complete source digests.
    """
    root, specs = base._sources(Path(cache))
    if type(rows) is not int or not 0 < rows <= base.ROWS:
        raise ValueError("Invalid probe length")
    books = {b: _book(b).to(device) for b in (2, 3)}
    totals = {b: [0.0] * 4 for b in ROW_BYTES}
    records = []
    for i, spec in enumerate(specs):
        if base.prep._file(root, spec).stat().st_size != base.ROWS * WIDTH * 2:
            raise ValueError("Wrong n-gram source length")
        offset = (i * 104729) % (base.ROWS - rows + 1)
        source = base.prep.tensor(root, spec, verify=False)[offset : offset + rows]
        digest = hashlib.sha256(source.view(torch.uint8).numpy()).hexdigest()
        record = {"part": i, "offset": offset, "sample_sha256": digest}
        for b in ROW_BYTES:
            _, stats = _pack(source, i, b, books.get(b), device)
            totals[b] = [v + w for v, w in zip(totals[b], stats, strict=True)]
            record[str(b)] = _metrics(stats, rows)
        records.append(record)
    return {
        "rows_per_part": rows,
        "metrics": {str(b): _metrics(v, base.PARTS * rows) for b, v in totals.items()},
        "by_part": records,
    }


def _manifest(output, digest):
    raw = (output / base.MANIFEST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("N-gram manifest checksum mismatch")
    data = json.loads(raw)
    config, parts = data["config"], data["parts"]
    layout = config["layout"]
    if layout != _layout(layout["bits"]) or len(config["sources"]) != base.PARTS:
        raise ValueError("Unexpected n-gram configuration")
    if [p["part"] for p in parts] != list(range(base.PARTS)):
        raise ValueError("Missing or unordered n-gram parts")
    for b in set(layout["bits"]) - {1}:
        book = torch.tensor(config["centroids"][str(b)], dtype=torch.float32)
        if book.shape != (1 << b,) or not torch.isfinite(book).all():
            raise ValueError("Unexpected n-gram codebook")
    return config, parts


def _verified_path(folder, config, record):
    i, digest = record["part"], record["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid n-gram digest")
    path = folder / f"{i:03d}-{digest}.safetensors"
    if base._verify(path, i, _plan(config, i), digest) != record:
        raise ValueError(f"N-gram part {i} receipt mismatch")
    return path


def _resume(output, config):
    found = {}
    for path in output.iterdir():
        if path.name == base.MANIFEST:
            continue
        match = re.fullmatch(r"(\d{3})-([0-9a-f]{64})\.safetensors", path.name)
        if not match or int(match[1]) >= base.PARTS or int(match[1]) in found:
            raise FileExistsError(f"Unexpected output file {path}")
        i = int(match[1])
        found[i] = base._verify(path, i, _plan(config, i), match[2])
    if (output / base.MANIFEST).exists() and len(found) != base.PARTS:
        raise ValueError("Completed artifact is missing n-gram parts")
    return found


def _share(output, config, reuse, found):
    for folder, digest in reuse:
        folder = Path(folder)
        prior, records = _manifest(folder, digest)
        for i, record in enumerate(records):
            if i in found or _plan(config, i) != _plan(prior, i):
                continue
            path = _verified_path(folder, prior, record)
            target = output / path.name
            try:
                os.link(path, target)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                    staged = Path(tmp) / path.name
                    shutil.copyfile(path, staged)
                    _verified_path(Path(tmp), prior, record)
                    staged.rename(target)
            found[i] = record


def _prefetch(root, specs, found):
    # Overlap the next 320 MB source checksum with the current device batch.
    todo = iter(i for i in range(len(specs)) if i not in found)
    with ThreadPoolExecutor(max_workers=1) as pool:
        current = next(todo, None)
        if current is None:
            return
        future = pool.submit(base.prep.tensor, root, specs[current])
        while current is not None:
            source = future.result()
            following = next(todo, None)
            if following is not None:
                future = pool.submit(base.prep.tensor, root, specs[following])
            yield current, source
            current = following


def _finish(output, config, parts):
    metrics = base._metrics(parts)
    raw = (base._json({"config": config, "parts": parts, "metrics": metrics}) + "\n").encode()
    path = output / base.MANIFEST
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError("Existing n-gram manifest mismatch")
    else:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / base.MANIFEST
            staged.write_bytes(raw)
            staged.rename(path)
    bits = config["layout"]["bits"]
    books = sum(len(values) * 4 for values in config["centroids"].values())
    return {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "artifact_bytes": sum(p["bytes"] for p in parts) + len(raw),
        "tensor_bytes": sum(ROW_BYTES[b] * base.ROWS + WIDTH for b in bits) + books,
        "source_bytes": base.PARTS * base.ROWS * WIDTH * 2,
        "bits": bits,
        "rows": base.PARTS * base.ROWS,
        "parts": base.PARTS,
        **metrics,
    }


@torch.inference_mode()
def compress(cache, output, *, bits: list[int], device="cuda", reuse=()):
    """Pack or resume. Pass reuse=[(prior_output, manifest_sha256)] to link exact matches."""
    layout = _layout(bits)
    root, specs = base._sources(Path(cache))
    books = {b: _book(b) for b in sorted(set(bits) - {1})}
    config = {
        "layout": layout,
        "sources": [s["sha256"] for s in specs],
        "centroids": {str(b): v.tolist() for b, v in books.items()},
    }
    books = {b: v.to(device) for b, v in books.items()}
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    found = _resume(output, config)
    _share(output, config, reuse, found)
    for i, source in _prefetch(root, specs, found):
        b = bits[i]
        tensors, stats = _pack(source, i, b, books.get(b), device)
        found[i] = base._commit(output, i, _plan(config, i), tensors, stats)
        del tensors
        if len(found) == 1 or len(found) % 8 == 0:
            print(f"Packed mixed n-grams {len(found)}/{base.PARTS}", flush=True)
    return _finish(output, config, [found[i] for i in range(base.PARTS)])


def _mapped(path, bits):
    # safetensors CPU tensors retain their mmap storage after the handle closes.
    with safe_open(path, framework="pt", device="cpu") as f:
        if set(f.keys()) != {"rows", "signs"}:
            raise ValueError("Unexpected packed n-gram tensors")
        raw, signs = f.get_tensor("rows"), f.get_tensor("signs")
        if raw.shape != (base.ROWS, ROW_BYTES[bits]) or raw.dtype != torch.uint8:
            raise ValueError("Unexpected n-gram row layout")
        if signs.shape != (WIDTH,) or signs.dtype != torch.int8 or not (signs.abs() == 1).all():
            raise ValueError("Invalid n-gram signs")
    return raw, signs


class SmallTable(nn.Module):
    """Serial, single-stream lookup with a device BF16 cache and host LRU index.

    Only row IDs cross back to the host. Misses are deduplicated, gathered from
    mmap on CPU, and transferred as packed bytes in at most three groups.
    Invalid row IDs return zero and never populate the cache.
    """

    def __init__(self, mapped, signs, config, device, cache_rows):
        super().__init__()
        self.num_embeddings = base.PARTS * base.ROWS
        self.embedding_dim = WIDTH
        self.rows_per_part = base.ROWS
        self.cache_rows = min(cache_rows, self.num_embeddings)
        self.bits = tuple(config["layout"]["bits"])
        self._mapped = mapped
        self.host_nbytes = sum(part.nbytes for part in mapped)
        self._slots = OrderedDict()
        self.register_buffer("weight", torch.empty(0, device=device), persistent=False)
        self.register_buffer("signs", signs.to(device), persistent=False)
        for b, values in config["centroids"].items():
            book = torch.tensor(values, dtype=torch.float32, device=device)
            self.register_buffer(f"book_{b}", book, persistent=False)
        cache = torch.empty((self.cache_rows, WIDTH), device=device, dtype=torch.bfloat16)
        self.register_buffer("cache", cache, persistent=False)
        self._stats = {
            "calls": 0,
            "requested_rows": 0,
            "hits": 0,
            "misses": 0,
            "invalid_rows": 0,
            "decoded_rows": 0,
            "packed_bytes_read": 0,
            "evictions": 0,
        }

    @property
    def nbytes(self):
        """Persistent device tensor bytes, including the entire allocated cache."""
        return sum(t.nbytes for t in self.buffers())

    @property
    def counters(self):
        return {**self._stats, "cache_rows": self.cache_rows, "cached_rows": len(self._slots)}

    def _fill(self, values, missing):
        groups = {}
        for row, dest in missing:
            part, local = divmod(row, self.rows_per_part)
            by_part = groups.setdefault(self.bits[part], {})
            by_part.setdefault(part, []).append((local, dest))
        for bits, by_part in groups.items():
            chunks, parts, dests = [], [], []
            for part, requests in by_part.items():
                local, dest = zip(*requests, strict=True)
                chunks.append(self._mapped[part].index_select(0, torch.tensor(local, device="cpu")))
                parts.extend([part] * len(local))
                dests.extend(dest)
            packed = torch.cat(chunks).to(self.weight.device)
            self._stats["packed_bytes_read"] += packed.nbytes
            which, dest = torch.tensor([parts, dests], device=self.weight.device)
            signs = self.signs.index_select(0, which)
            rows = _decode(packed, bits, signs, getattr(self, f"book_{bits}", None))
            values.index_copy_(0, dest, rows)

    def _insert(self, values, positions):
        if not self.cache_rows:
            return
        # Discarded rows have already been copied into this call's result.
        # Limit each write to distinct slots even for a prefill larger than the cache.
        source, target = [], []
        for row, pos in list(positions.items())[-self.cache_rows :]:
            if row in self._slots:
                self._slots.move_to_end(row)
                continue
            if len(self._slots) == self.cache_rows:
                _, slot = self._slots.popitem(last=False)
                self._stats["evictions"] += 1
            else:
                slot = len(self._slots)
            self._slots[row] = slot
            source.append(pos)
            target.append(slot)
        if source:
            src, dst = torch.tensor([source, target], device=self.weight.device)
            self.cache.index_copy_(0, dst, values.index_select(0, src))

    def _lookup(self, rows):
        valid = [r for r in rows if 0 <= r < self.num_embeddings]
        self._stats["invalid_rows"] += len(rows) - len(valid)
        hits = sum(r in self._slots for r in valid)
        self._stats["hits"] += hits
        self._stats["misses"] += len(valid) - hits
        # Last occurrence determines recency. Reserve one zero row for invalid IDs.
        keys = list(dict.fromkeys(reversed(valid)))
        positions = {r: j for j, r in enumerate(reversed(keys))}
        inverse = [positions.get(r, len(keys)) for r in rows]
        values = self.cache.new_zeros((len(keys) + 1, WIDTH))
        cached, missing = [], []
        for row, pos in positions.items():
            if row in self._slots:
                cached.append((self._slots[row], pos))
                self._slots.move_to_end(row)
            else:
                missing.append((row, pos))
        if cached:
            src, dst = torch.tensor(cached, device=self.weight.device).unbind(1)
            values.index_copy_(0, dst, self.cache.index_select(0, src))
        self._stats["decoded_rows"] += len(missing)
        self._fill(values, missing)
        self._insert(values, positions)
        return values.index_select(0, torch.tensor(inverse, device=self.weight.device))

    @torch.inference_mode()
    def lookup(self, ids):
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer n-gram IDs")
        self._stats["calls"] += 1
        self._stats["requested_rows"] += ids.numel()
        if not ids.numel():
            return self.weight.new_empty((*ids.shape, WIDTH), dtype=torch.float32)
        flat = ids.flatten().cpu()
        rows = [self._lookup(chunk.tolist()) for chunk in flat.split(BATCH)]
        return torch.cat(rows).view(*ids.shape, WIDTH).float()

    def forward(self, ids):
        return self.lookup(ids)


@torch.inference_mode()
def load_table(output, manifest_sha256, device="cuda", cache_rows=65536):
    """Pin and map every shard without materialising a full resident table."""
    if type(cache_rows) is not int or cache_rows < 0:
        raise ValueError("Expected nonnegative integer cache_rows")
    output = Path(output)
    config, records = _manifest(output, manifest_sha256)
    mapped, signs = [], []
    for record, bits in zip(records, config["layout"]["bits"], strict=True):
        path = _verified_path(output, config, record)
        raw, diag = _mapped(path, bits)
        mapped.append(raw)
        signs.append(diag)
    return SmallTable(mapped, torch.stack(signs), config, device, cache_rows).eval()
