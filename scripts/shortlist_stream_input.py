"""Bounded, in-order downloads from pinned GGUFs with full-source checks."""

import hashlib
import json
import shutil
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import torch

from scripts import shortlist_eval as ev
from scripts import shortlist_gguf as hub

TOK = Path("/opt/homebrew/bin/llama-tokenize")


def group(name):
    return int(name.split(".")[1]) if name.startswith("blk.") else -1


def intervals(index):
    groups = []
    items = sorted(index["tensors"], key=lambda name: index["tensors"][name]["offset"])
    for layer, names in groupby(items, key=group):
        names = list(names)
        groups.append((layer, index["tensors"][names[0]]["offset"], names))
    if groups[0][1] != index["data_offset"]:
        raise ValueError("Unexpected GGUF prefix")
    for j, (layer, start, names) in enumerate(groups):
        stop = groups[j + 1][1] if j + 1 < len(groups) else index["bytes"]
        yield layer, start, stop, names


def windows(count, docs, length, disjoint=False):
    if count < docs * length:
        raise ValueError("Not enough distinct windows")
    if not disjoint:
        return [(count - length) * i // max(docs - 1, 1) for i in range(docs)]
    excluded = windows(count, 8, 96) + windows(count, 24, 96)
    available = [
        i
        for i in range(0, count - length + 1, length)
        if all(i + length <= s or s + 96 <= i for s in excluded)
    ]
    if len(available) < docs:
        raise ValueError("Insufficient unscored windows")
    return [available[(2 * i + 1) * len(available) // (2 * docs)] for i in range(docs)]


def tokens(header, index, folder, docs, length, tokenizer=TOK, *, disjoint=False):
    if hashlib.sha256(header).hexdigest() != index["header_sha256"]:
        raise ValueError("Header SHA mismatch")
    if not 1 <= docs <= 64 or not 4 <= length <= 512:
        raise ValueError("Invalid study dimensions")
    text = ev.validation(ev.WIKI)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        empty = Path(work) / "vocab-only.gguf"
        with empty.open("xb") as f:
            f.write(header)
            # The GGUF loader bounds-checks all offsets even in vocab-only mode.
            f.truncate(index["bytes"])
        prompt = Path(work) / "validation.txt"
        prompt.write_bytes(text)
        proc = subprocess.run(
            [str(tokenizer), "-m", str(empty), "-f", str(prompt), "--no-escape", "--ids"],
            capture_output=True,
            check=True,
        )
        values = json.loads(proc.stdout)
    if not all(
        type(t) is int and 0 <= t < index["tensors"]["token_embd.weight"]["shape"][1]
        for t in values
    ):
        raise ValueError("Invalid tokens")
    starts = windows(len(values), docs, length, disjoint)
    ids = torch.tensor([values[i : i + length] for i in starts])
    return ids, {
        "dataset": "WikiText-2 raw validation",
        "arrow_sha256": ev.WIKI_SHA,
        "text_sha256": hashlib.sha256(text).hexdigest(),
        "tokenizer_sha256": ev.digest(tokenizer),
        "ids_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "starts": starts,
        "disjoint_from_8_and_24_by_96": disjoint,
        "context": length,
        "documents_independent": False,
        "scored_positions": "second half of each window",
    }


def read_span(index, start, stop, read=hub.read):
    if not 0 <= start < stop <= index["bytes"] or stop - start > 1 << 30:
        raise ValueError("Out of bounds")
    step = 24 << 20
    buffer = bytearray(stop - start)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque()
        for pos in range(start, stop, step):
            n = min(stop - pos, step)
            pending.append((pos - start, n, pool.submit(read, index, pos, n)))
            if len(pending) >= 5:
                place, size, f = pending.popleft()
                part = f.result()
                if len(part) != size:
                    raise ValueError("Truncated range")
                buffer[place : place + size] = part
        for place, size, f in pending:
            part = f.result()
            if len(part) != size:
                raise ValueError("Truncated range")
            buffer[place : place + size] = part
    return buffer


class Stream:
    """Re-fetch loop layers only if required. Hash the source in physical order."""

    def __init__(self, index, header, order, folder, cache_bytes=0, reuse_layers=None):
        self.index = index
        self.digest = hashlib.sha256(header)
        self.offset = len(header)
        self.paths = {}
        self.blocks = {}
        self.folder = folder
        self.cache = cache_bytes
        self.extra = None
        self.hashes = {}
        self.raw_bytes = 0
        self.cache_used = 0
        for layer, start, stop, names in intervals(index):
            if layer in self.blocks:
                if (
                    index["key"] != "inkling"
                    or len(names) != 1
                    or not names[0].endswith(".loop_msg_query.weight")
                ):
                    raise ValueError("Unexpected split layer")
                if self.extra is None:
                    self.extra = (start, read_span(index, start, index["bytes"]), {})
                origin, payload, items = self.extra
                items[layer] = (names[0], memoryview(payload)[start - origin : stop - origin])
                continue
            self.blocks[layer] = (start, stop, names)
        # Optional local fragments from an earlier pass. They have no authority
        # over the model identity: the complete GGUF hash still has to match.
        if reuse_layers is not None:
            for layer, (start, stop, _) in self.blocks.items():
                cached = reuse_layers / f"layer{layer}.tmp"
                if not cached.exists():
                    continue
                if (
                    cached.is_symlink()
                    or not cached.is_file()
                    or cached.stat().st_size != stop - start
                ):
                    raise ValueError("Invalid cached layer")
                self.paths[layer] = cached
        self.order = [-1, *order]
        if list(dict.fromkeys(self.order)) != list(self.blocks):
            raise ValueError("Schedule does not cover the physical layers in order")

    def _get(self, layer):
        start, stop, _ = self.blocks[layer]
        if layer in self.paths:
            return self.paths[layer].read_bytes()
        return read_span(self.index, start, stop)

    def __iter__(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            request = pool.submit(self._get, self.order[0])
            for j, layer in enumerate(self.order):
                reused = layer in self.paths
                payload = request.result()
                start, stop, names = self.blocks[layer]
                if len(payload) != stop - start:
                    raise ValueError("Truncated layer")
                first = layer not in self.hashes
                if first:
                    if self.offset != start:
                        raise ValueError("Input discontinuity")
                    self.digest.update(payload)
                    self.offset = stop
                    self.hashes[layer] = hashlib.sha256(payload).hexdigest()
                    if (
                        not reused
                        and layer in self.order[j + 1 :]
                        and self.cache_used + len(payload) <= self.cache
                        and shutil.disk_usage(self.folder).free > len(payload) + (8 << 30)
                    ):
                        path = self.folder / f"layer{layer}.tmp"
                        with path.open("xb") as f:
                            f.write(payload)
                        self.paths[layer] = path
                        self.cache_used += len(payload)
                elif hashlib.sha256(payload).hexdigest() != self.hashes[layer]:
                    raise ValueError("Repeated layer changed")
                if not reused:
                    self.raw_bytes += len(payload)
                if j + 1 < len(self.order):
                    request = pool.submit(self._get, self.order[j + 1])
                raw = {}
                for name in names:
                    t = self.index["tensors"][name]
                    a = t["offset"] - start
                    raw[name] = memoryview(payload)[a : a + t["bytes"]]
                if self.extra and layer in self.extra[2]:
                    name, value = self.extra[2][layer]
                    raw[name] = value
                yield layer, raw, memoryview(payload), first
                del payload, raw
        if self.extra:
            if self.offset != self.extra[0]:
                raise ValueError("Invalid loop trailer")
            self.digest.update(self.extra[1])
            self.offset += len(self.extra[1])
            self.raw_bytes += len(self.extra[1])
        if self.offset != self.index["bytes"] or self.digest.hexdigest() != self.index["sha256"]:
            raise ValueError("Complete GGUF SHA mismatch")
