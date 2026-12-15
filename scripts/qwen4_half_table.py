"""Exact BF16 Qwen4 n-gram lookup with mmap shards and a bounded device LRU."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

from scripts import qwen4_ngram_table as base
from scripts import qwen4_small_table as small
from scripts.qwen4_small_compare import SOURCE


class HalfTable(small.SmallTable):
    """Share the compressed table's serial LRU, replacing decoding with BF16 gathers.

    The mapped size is the addressable file payload. Resident host memory depends
    on the OS page cache. Only the persistent row cache counts toward nbytes.
    """

    def __init__(self, mapped, device, cache_rows):
        # No codec, signs, centroids or precision plan for the original weights.
        nn.Module.__init__(self)
        self.num_embeddings = base.PARTS * base.ROWS
        self.rows_per_part = base.ROWS
        self.embedding_dim = base.WIDTH
        self.cache_rows = min(cache_rows, self.num_embeddings)
        self._mapped = mapped
        self.host_nbytes = sum(t.nbytes for t in mapped)
        self._slots = OrderedDict()
        cache = torch.empty((self.cache_rows, base.WIDTH), device=device, dtype=torch.bfloat16)
        self.register_buffer("weight", cache.new_empty(0), persistent=False)
        self.register_buffer("cache", cache, persistent=False)
        self._stats = dict.fromkeys(
            (
                "calls",
                "requested_rows",
                "hits",
                "misses",
                "invalid_rows",
                "decoded_rows",
                "packed_bytes_read",
                "source_bytes_read",
                "evictions",
            ),
            0,
        )

    def _fill(self, values, missing):
        if not missing:
            return
        groups = {}
        for row, dest in missing:
            part, local = divmod(row, self.rows_per_part)
            groups.setdefault(part, []).append((local, dest))
        # Gather contiguous slices of a single staging buffer, then one transfer.
        host = torch.empty((len(missing), self.embedding_dim), device="cpu", dtype=torch.bfloat16)
        positions = []
        for part, requests in groups.items():
            local, dest = zip(*requests, strict=True)
            start = len(positions)
            positions.extend(dest)
            index = torch.tensor(local, device="cpu", dtype=torch.long)
            torch.index_select(self._mapped[part], 0, index, out=host[start : len(positions)])
        self._stats["source_bytes_read"] += host.nbytes
        device = self.weight.device
        values.index_copy_(0, torch.tensor(positions, device=device), host.to(device))

    @property
    def counters(self):
        # SmallTable counts unique cold rows in decoded_rows. No codec is used here.
        stats = super().counters
        stats["gathered_rows"] = stats["decoded_rows"]
        stats["decoded_rows"] = 0
        return stats

    @torch.inference_mode()
    def lookup(self, ids):
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer n-gram IDs")
        self._stats["calls"] += 1
        self._stats["requested_rows"] += ids.numel()
        shape = (*ids.shape, self.embedding_dim)
        if not ids.numel():
            return self.cache.new_empty(shape)
        flat = ids.flatten().cpu()
        if len(flat) <= small.BATCH:
            return self._lookup(flat.tolist()).view(shape)
        rows = [self._lookup(chunk.tolist()) for chunk in flat.split(small.BATCH)]
        return torch.cat(rows).view(shape)


def load_table(cache: Path, inventory: dict, device="cuda", cache_rows=65536, verify=True):
    """Map the pinned source in shard order. Skip rehashing only after source preparation."""
    if type(cache_rows) is not int or cache_rows < 0:
        raise ValueError("Expected nonnegative integer cache_rows")
    if type(verify) is not bool:
        raise ValueError("Expected boolean verify")
    cache = Path(cache)
    raw = (cache / "sources.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE or json.loads(raw)["inventory"] != inventory:
        raise ValueError("Unexpected source digest or inventory")
    _, parts = base._sources(cache)
    for part in parts:
        path = base.prep._file(cache, part)
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != base.ROWS * base.WIDTH * 2
        ):
            raise ValueError("Missing or incorrectly sized n-gram shard")
    mapped = [base.prep.tensor(cache, part, verify=verify) for part in parts]
    return HalfTable(mapped, device, cache_rows)
