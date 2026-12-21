"""Opt-in, resumable Qwen4 diagnostic cache for eight calibration and 64 dev windows.

Fetch original BF16 ranges. Keep each non-table tensor and its digest. Reduce
each temporary n-gram shard to requested rows and its sampled bias before
discarding the shard. With --df11, reuse a full local lossless cache on the
same volume without downloading any weights. This diagnostic cache cannot
score arbitrary new documents.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from scripts import qwen4_recovery_blind as blind
from scripts import qwen4_source_ple as ple
from scripts import qwen4_source_train as tr

q = tr.prep
RECORDS = "a11ef177096c1b20f1d896a3f16226cce262920ea18cd7577695c20788e88108"
RESERVE = 32 << 30
STRIDE = 153


def _inputs(metadata, records):
    def read(path, digest):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1 << 20:
            raise ValueError("Expected a pinned local input file")
        raw = path.read_bytes()
        if q._sha(raw) != digest:
            raise ValueError("Wrong metadata or development digest")
        return json.loads(raw)

    model = read(Path(metadata), tr.SOURCE)
    development = read(Path(records), RECORDS)
    blind._data()._validate(development, "dev")
    q.validate(model["records"])
    calibration = [r for r in model["records"] if r["split"] == "calibration"]
    docs = [r["ids"] for r in calibration + development]
    contract = {
        "format": "rotquant-qwen4-stream-v1",
        "source_sha256": tr.SOURCE,
        "revision": model["revision"],
        "records_sha256": RECORDS,
        "windows": {"calibration": len(calibration), "development": len(development)},
        "bias_stride": STRIDE,
    }
    return model, docs, contract


def _commit(staged, dest):
    # Publish once on the same volume. A restart may encounter the same bytes
    # after a previous process committed the payload but before its receipt.
    try:
        os.link(staged, dest)
    except FileExistsError:
        if dest.is_symlink() or not dest.is_file() or tr.sha(dest) != tr.sha(staged):
            raise ValueError(f"Conflicting cache file {dest.name}") from None


def _publish(path, data, *, staging=None):
    with tempfile.NamedTemporaryFile(dir=path.parent if staging is None else staging) as tmp:
        tmp.write(data)
        tmp.flush()
        _commit(Path(tmp.name), path)


def _fetch(folder, name, spec):
    if shutil.disk_usage(folder).free < RESERVE + spec["stop"] - spec["start"]:
        raise ValueError("Insufficient disk space for verified range")
    unpacked = {k: v for k, v in spec.items() if k != "sha256"}
    _, got = q._fetch(folder, (name, unpacked))
    if got != spec:
        raise ValueError(f"Unexpected source digest for {name}")
    q._check(q._file(folder, spec), spec, spec["sha256"])


def _tensor(source, name, spec, *, download):
    path = q._file(source, spec)
    pin = path.with_suffix(".sha256")
    archive = path.with_suffix(".rqdf")
    if path.is_symlink() or pin.is_symlink() or archive.is_symlink():
        raise ValueError("Unexpected tensor link")
    if not path.is_file() and not (spec["dtype"] == "BF16" and archive.is_file()):
        if not download:
            raise ValueError(f"Missing tensor {name}")
        with tempfile.TemporaryDirectory(dir=source) as tmp:
            _fetch(Path(tmp), name, spec)
            _commit(q._file(Path(tmp), spec), path)
    tensor = q.tensor(source, spec)
    if not pin.exists() and download:
        _publish(pin, spec["sha256"].encode())
    if not pin.is_file() or pin.read_text() != spec["sha256"]:
        raise ValueError("Tensor digest sidecar mismatch")
    return tensor


def _row_ids(source, model, docs):
    prefix = q.PREFIX + "1."
    state = {
        k.removeprefix(prefix): q.tensor(source, spec)
        for k, spec in model["inventory"].items()
        if k.startswith(prefix) and spec["dtype"] == "I64"
    }
    ids = q.ple_rows(model["config"], 1, state, docs)
    if (
        ids.ndim != 1
        or not ids.numel()
        or ids.dtype != torch.long
        or ids[0] < 0
        or ids[-1] >= ple.PARTS * ple.ROWS
        or (ids.diff() <= 0).any()
    ):
        raise ValueError("Invalid development PLE row addresses")
    return ids


def _part(parts, i, spec, ids, df11=None):
    # Persist only compact, hash-addressed pieces until the table is sealed.
    matches = list(parts.glob(f"{i:03}-*.safetensors"))
    if len(matches) > 1:
        raise ValueError("Ambiguous PLE part")
    if matches:
        path = matches[0]
        if path.is_symlink() or tr.sha(path) != path.stem[4:]:
            raise ValueError("Changed PLE part")
        return path
    with tempfile.TemporaryDirectory(dir=parts) as tmp:
        tmp = Path(tmp)
        name = f"{ple.PREFIX}{i}.weight"
        if df11 is None:
            _fetch(tmp, name, spec)
            table = q.tensor(tmp, spec, False)
        else:
            table = _tensor(df11, name, spec, download=False)
        stage = tmp / "compact.safetensors"
        save_file(
            {
                "ids": ids,
                "rows": table[ids % ple.ROWS],
                "bias": table[::STRIDE].double().mean(0).float(),
            },
            stage,
        )
        path = parts / f"{i:03}-{tr.sha(stage)}.safetensors"
        _commit(stage, path)
        return path


def _compact(cache, ids, inventory, pool, df11=None):
    parts = cache / "parts"
    if parts.is_symlink():
        raise ValueError("Unexpected PLE staging link")
    parts.mkdir(exist_ok=True)
    shards = ids // ple.ROWS
    rows = torch.empty(len(ids), ple.WIDTH, dtype=torch.bfloat16)
    bias = torch.empty(ple.PARTS, ple.WIDTH, dtype=torch.float32)

    def shard(i):
        idx = torch.where(shards == i)[0]
        path = _part(parts, i, inventory[f"{ple.PREFIX}{i}.weight"], ids[idx], df11)
        return idx, path

    completed = []
    for i, (idx, path) in enumerate(pool.map(shard, range(ple.PARTS))):
        data = load_file(path)
        if (
            set(data) != {"ids", "rows", "bias"}
            or not torch.equal(data["ids"], ids[idx])
            or data["ids"].dtype != torch.long
            or data["rows"].shape != (len(idx), ple.WIDTH)
            or data["rows"].dtype != torch.bfloat16
            or data["bias"].shape != (ple.WIDTH,)
            or data["bias"].dtype != torch.float32
        ):
            raise ValueError("Unexpected PLE addresses or payload")
        rows[idx] = data["rows"]
        bias[i] = data["bias"]
        completed.append(path)
        if i % 8 == 7:
            print("PLE", i + 1, "/", ple.PARTS, flush=True)
    if not torch.isfinite(rows).all() or not torch.isfinite(bias).all():
        raise ValueError("Non-finite PLE data")
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp) / "ple72.safetensors"
        save_file({"ids": ids, "rows": rows, "bias": bias}, stage)
        _commit(stage, cache / stage.name)
    return completed


def _json(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def prepare(metadata, records, cache, *, resume=False, workers=8, df11=None):
    """Build or verify the diagnostic cache. Return the SHA-256 of stream.json."""
    if type(workers) is not int or not 1 <= workers <= 8 or type(resume) is not bool:
        raise ValueError("Expected 1–8 workers and a boolean resume flag")
    model, docs, contract = _inputs(metadata, records)
    cache = Path(cache)
    if df11 is not None:
        from scripts import qwen4_df11_direct as direct

        df11 = Path(df11)
        marker = {"format": direct.df.FORMAT, "source_sha256": tr.SOURCE, "full": True}
        if (
            df11.is_symlink()
            or not df11.is_dir()
            or any((df11 / k).is_symlink() for k in ("format.json", "sources.json"))
            or cache.resolve().is_relative_to(df11.resolve())
            or df11.resolve().is_relative_to(cache.resolve())
            or (df11 / "format.json").read_bytes() != _json(marker)
            or tr.sha(df11 / "sources.json") != tr.SOURCE
        ):
            raise ValueError("Expected a separate full DF11 cache for the pinned source")
        contract["storage"] = direct.df.FORMAT
    source, marker = cache / "source", cache / "inputs.json"
    receipt, table = cache / "stream.json", cache / "ple72.safetensors"
    if any(p.is_symlink() for p in (cache, source, marker, receipt, table)):
        raise ValueError("Unexpected cache link")
    if resume:
        if not marker.is_file() or marker.read_bytes() != _json(contract):
            raise ValueError("Missing or changed stream inputs")
    else:
        cache.mkdir(parents=True)
        _publish(marker, _json(contract))
    source.mkdir(exist_ok=True)
    inventory = model["inventory"]
    names = [k for k in inventory if q.TABLE not in k]
    groups = [q.PREFIX + f"{i}." for i in range(model["layers"])]
    early = [k for k in names if k == q.EMBED or k.startswith(tuple(groups[:2]))]
    sealed = receipt.exists()

    def item(k):
        if df11 is not None and not sealed:
            # Only non-table names reach this path. Reuse verifies each
            # decoded range against the original SHA before publishing it.
            direct._range(source, k, inventory[k], df11, False)
        else:
            _tensor(source, k, inventory[k], download=not sealed)

    def batch(keys):
        order = sorted(keys, key=lambda k: inventory[k]["start"] - inventory[k]["stop"])
        list(pool.map(item, order))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        batch([k for k in early if k == q.EMBED or k.startswith(groups[0])])
        print("Verified layer 0 and embeddings", flush=True)
        batch([k for k in early if k.startswith(groups[1])])
        ids = _row_ids(source, model, docs)
        parts = [] if sealed else _compact(cache, ids, inventory, pool, df11)
        print("Verified development row addresses", len(ids), flush=True)
        for i, prefix in enumerate(groups[2:], start=2):
            batch([k for k in names if k.startswith(prefix)])
            print("Verified layer", i, flush=True)
        batch([k for k in names if not k.startswith(q.PREFIX) and k != q.EMBED])
    report = {
        **contract,
        "tensors": len(names),
        "tensor_bytes": sum(inventory[k]["stop"] - inventory[k]["start"] for k in names),
        "ple_rows": len(ids),
        "ple_sha256": tr.sha(table),
        "ple_bytes": table.stat().st_size,
    }
    _publish(receipt, _json(report))
    for path in parts:
        path.unlink()
    return tr.sha(receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("metadata", "records", "cache"):
        cli.add_argument("--" + field, required=True, type=Path)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--df11", type=Path, help="Complete local DF11 cache, offline only")
    cli.add_argument("--resume", action="store_true")
    print(prepare(**vars(cli.parse_args())))
