"""Build and verify train-only original BF16 PLE overrides for the Qwen4 hybrid."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch

from scripts import qwen4_ngram_table as table
from scripts import qwen4_ple_hot as hot
from scripts import qwen4_recovery_data as data
from scripts.qwen4_small_compare import SOURCE

MAGIC = b"RQ4HOT01"
HEADER = struct.Struct("<8sI")
LIMIT = 7000
TOTAL = table.ROWS * table.PARTS


def verify(path, digest):
    """Check the exact bytes consumed by the native row override lookup."""
    path = Path(path)
    if path.is_symlink() or not HEADER.size <= path.stat().st_size <= HEADER.size + LIMIT * 260:
        raise ValueError("Unexpected hot row file size or symlink")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Hot row checksum mismatch")
    magic, n = HEADER.unpack_from(raw)
    if magic != MAGIC or not 1 <= n <= LIMIT or len(raw) != HEADER.size + 260 * n:
        raise ValueError("Invalid hot row header or size")
    ids = np.frombuffer(raw, "<u4", n, HEADER.size)
    if ids[-1] >= TOTAL or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("Invalid or unordered hot row IDs")
    values = np.frombuffer(raw, "<u2", offset=HEADER.size + n * 4)
    if np.any((values & 0x7F80) == 0x7F80):
        raise ValueError("Nonfinite BF16 hot row")
    return {
        "sha256": digest,
        "ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "bytes": len(raw),
        "rows": n,
    }


def _rank(accesses, rows):
    ids, counts = accesses.unique(sorted=True, return_counts=True)
    if not len(ids) or ids[0] < 0 or ids[-1] >= TOTAL:
        raise ValueError("Invalid PLE accesses")
    # Stable ties favour smaller global IDs. Restore ascending IDs for binary search.
    chosen = counts.argsort(descending=True, stable=True)[:rows]
    return ids[chosen].sort().values, int(counts[chosen].sum())


@torch.inference_mode()
def build(cache, records, output, rows=LIMIT):
    if type(rows) is not int or not 1 <= rows <= LIMIT:
        raise ValueError("Expected 1 to 7000 hot rows")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    train = data.load(records, "train")
    if table._sha256(cache / "sources.json") != SOURCE:
        raise ValueError("Unexpected Qwen4 source cache")
    layer, cfg = hot._hash(cache)
    accesses = torch.cat(
        [layer(hot.context._ids(r["ids"], cfg, "cpu"), cache=None).flatten() for r in train]
    )
    ids, hits = _rank(accesses, rows)
    root, specs = table._sources(cache)
    values = torch.empty((len(ids), table.WIDTH), dtype=torch.bfloat16)
    shards = ids // table.ROWS
    for i in shards.unique().tolist():
        mask = shards == i
        values[mask] = table.prep.tensor(root, specs[i])[ids[mask] % table.ROWS]
    if not values.isfinite().all():
        raise ValueError("Nonfinite source rows")
    raw = (
        HEADER.pack(MAGIC, len(ids))
        + ids.numpy().astype("<u4").tobytes()
        + values.view(torch.int16).numpy().astype("<i2").tobytes()
    )
    with output.open("xb") as f:
        f.write(raw)
    return {
        **verify(output, hashlib.sha256(raw).hexdigest()),
        "source_sha256": SOURCE,
        "train_sha256": data.RECORDS["train"],
        "accesses": accesses.numel(),
        "hits": hits,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "records", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--rows", type=int, default=LIMIT)
    print(json.dumps(build(**vars(parser.parse_args()))), flush=True)
