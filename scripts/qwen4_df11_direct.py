"""Capture the original Qwen4 text model directly into a lossless DF11 cache.

Supply the pinned sources.json as --metadata and the original tokenizer.json
as --tokenizer. Each worker holds at most one temporary raw range. With
--reuse CACHE (or CACHE/source) fetch just the full PLE table and hard-link
verified non-PLE ranges from a diagnostic DF11 cache on the same filesystem.
Use --wait while that cache is still streaming, and --resume after interruption.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import struct
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as completed
from pathlib import Path

from scripts import qwen4_df11_cache as df
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

prep = tr.prep


def _publish(path, data):
    # A hard interruption must not leave an unrecognised temporary file in
    # the cache. The resume check rejects all files outside its inventory.
    stream._publish(path, data, staging=path.parent.parent)


def _payload(root, spec):
    raw = prep._file(root, spec)
    return raw if spec["dtype"] == "I64" else raw.with_suffix(".rqdf")


def _verify(path, spec):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe tensor {path.name}")
    if spec["dtype"] == "I64":
        prep._check(path, spec, spec["sha256"])
    else:
        df._verified(path, spec)


def _range(output, name, spec, reuse, wait):
    dst = _payload(output, spec)
    pin = dst.with_suffix(".sha256")
    if pin.is_symlink() or (pin.exists() and pin.read_text() != spec["sha256"]):
        raise ValueError(f"Conflicting digest for {name}")
    if dst.exists() or dst.is_symlink():
        _verify(dst, spec)
    elif pin.exists():
        raise ValueError(f"Published digest without its payload for {name}")
    else:
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp)
            if reuse is not None and prep.TABLE not in name:
                src = reuse / dst.name
                marker = src.with_suffix(".sha256")
                df._wait(marker, wait)
                if (
                    reuse.is_symlink()
                    or marker.is_symlink()
                    or not marker.is_file()
                    or marker.read_text() != spec["sha256"]
                    or src.is_symlink()
                    or not src.is_file()
                ):
                    raise ValueError(f"Missing or invalid reusable DF11 range {name}")
                # Pin the inode before decoding, then publish only the verified link.
                linked = stage / dst.name
                os.link(src, linked, follow_symlinks=False)
                _verify(linked, spec)
                stream._commit(linked, dst)
            else:
                stream._fetch(stage, name, spec)
                raw = prep._file(stage, spec)
                if spec["dtype"] == "I64":
                    stream._commit(raw, dst)
                else:
                    packed = stage / dst.name
                    df.convert(raw, packed, spec)
                    stream._commit(packed, dst)
    _publish(pin, spec["sha256"].encode())
    return dst.stat().st_size


def _process(names, inventory, output, reuse, wait, workers):
    # Bound outstanding requests so a bad digest cannot leave the remaining
    # model downloading while the executor shuts down.
    pending = set()
    todo = iter(names)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(len(names)):
            while len(pending) < workers and (name := next(todo, None)) is not None:
                pending.add(pool.submit(_range, output, name, inventory[name], reuse, wait))
            ready, _ = completed(pending, return_when=FIRST_COMPLETED)
            task = ready.pop()
            pending.remove(task)
            task.result()
            if (i + 1) % 16 == 0 or i + 1 == len(names):
                print("Verified", i + 1, "/", len(names), flush=True)


def _row_bytes(path, expected):
    """Recover an older safetensors key order only if its exact pin matches."""
    data = path.read_bytes()
    if prep._sha(data) == expected:
        return data
    (length,) = struct.unpack_from("<Q", data)
    header = json.loads(data[8 : 8 + length])
    if set(header) != {"ids", "embeddings", "ple_row_ids", "ple_row_weights"}:
        raise ValueError("Unexpected compact row layout")
    payload = data[8 + length :]
    parts = {key: payload[slice(*item["data_offsets"])] for key, item in header.items()}
    # Four entries, with no metadata. Reorder whole tensors and their offsets
    # together. The source digest is the sole criterion for accepting a layout.
    for order in itertools.permutations(header):
        frames = b"".join(parts[k] for k in order)
        cursor = 0
        for k in order:
            end = cursor + len(parts[k])
            header[k]["data_offsets"] = [cursor, end]
            cursor = end
        for keys in itertools.permutations(order):
            meta = json.dumps({k: header[k] for k in keys}, separators=(",", ":")).encode()
            meta += b" " * (-len(meta) % 8)
            candidate = struct.pack("<Q", len(meta)) + meta + frames
            if prep._sha(candidate) == expected:
                return candidate
    raise ValueError("Could not reproduce pinned compact rows")


def _rows(output, data):
    path = output / "rows.safetensors"
    expected = data["rows"]
    if path.exists() or path.is_symlink():
        if path.is_symlink() or tr.sha(path) != expected["sha256"]:
            raise ValueError("Changed compact row file")
        return
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        for name, spec in data["inventory"].items():
            if name == prep.EMBED or name.startswith(prep.PREFIX + "1.ple."):
                src = _payload(output, spec)
                os.link(src, stage / src.name, follow_symlinks=False)
        counts = prep._compact(stage, data["config"], data["inventory"], data["records"])
        if any(counts[k] != expected[k] for k in ("ple_rows", "embedding_rows")):
            raise ValueError("Wrong compact row coverage")
        raw = _row_bytes(stage / path.name, expected["sha256"])
        _publish(path, raw)


def _report(output, inventory, marker, meta_size):
    raw = encoded = integers = bf16 = 0
    for spec in inventory.values():
        if spec["dtype"] == "I64":
            integers += spec["stop"] - spec["start"]
        else:
            bf16 += 1
            raw += spec["stop"] - spec["start"]
            encoded += _payload(output, spec).stat().st_size
    before = (
        sum(
            p.stat().st_size
            for p in output.iterdir()
            if p.name not in ("sources.json", "df11.json")
        )
        + meta_size
    )
    report = {
        **marker,
        "tensors": len(inventory),
        "bf16_tensors": bf16,
        "bf16_bytes": raw,
        "bf16_encoded_bytes": encoded,
        "bf16_percent": 100 * encoded / raw,
        "i64_bytes": integers,
        "source_bytes": raw + integers,
        "encoded_bytes": encoded + integers,
        "saved_bytes": raw - encoded,
        "cache_bytes_before_receipt": before,
        "bit_exact": True,
    }
    # Count the receipt itself in the complete cache total.
    report["cache_bytes"] = before
    while (size := before + len(stream._json(report))) != report["cache_bytes"]:
        report["cache_bytes"] = size
    return report


def build(metadata, tokenizer, output, *, reuse=None, wait=False, resume=False, workers=4):
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Expected 1 to 6 capture workers")
    if wait and reuse is None:
        raise ValueError("--wait requires --reuse")
    metadata, tokenizer, output = map(Path, (metadata, tokenizer, output))
    if any(p.is_symlink() for p in (metadata, tokenizer, output)):
        raise ValueError("Unexpected metadata, tokenizer or output link")
    meta = metadata.read_bytes()
    if prep._sha(meta) != tr.SOURCE:
        raise ValueError("Unexpected source metadata")
    data = json.loads(meta)
    tok = tokenizer.read_bytes()
    if prep._sha(tok) != prep.TOKENIZER or data["tokenizer"] != prep.TOKENIZER:
        raise ValueError("Unexpected tokenizer")
    prep.validate(data["records"])
    inventory = data["inventory"]
    if reuse is not None:
        root = Path(reuse)
        reuse = root if root.name == "source" else root / "source"
        if (
            root.is_symlink()
            or reuse.is_symlink()
            or root.resolve().is_relative_to(output.resolve())
            or output.resolve().is_relative_to(root.resolve())
            or (not wait and not reuse.is_dir())
        ):
            raise ValueError("Expected a separate diagnostic DF11 cache")
    marker = {"format": df.FORMAT, "source_sha256": tr.SOURCE, "full": True}
    allowed = {"format.json", "tokenizer.json", "rows.safetensors", "sources.json", "df11.json"}
    for spec in inventory.values():
        dst = _payload(output, spec)
        allowed.update((dst.name, dst.with_suffix(".sha256").name))
    if resume:
        if not output.is_dir() or any(
            p.is_symlink() or not p.is_file() or p.name not in allowed for p in output.iterdir()
        ):
            raise ValueError("Unexpected file in direct DF11 cache")
        if any(output.iterdir()) and (
            not (output / "format.json").exists()
            or (output / "format.json").read_bytes() != stream._json(marker)
        ):
            raise ValueError("Mismatched direct DF11 cache marker")
    else:
        output.mkdir(parents=True)
    _publish(output / "format.json", stream._json(marker))
    _publish(output / "tokenizer.json", tok)

    def order(name):
        if name == prep.EMBED:
            return -1
        if name.startswith(prep.PREFIX):
            return int(name.removeprefix(prep.PREFIX).split(".")[0])
        return data["layers"]

    table = [name for name in inventory if prep.TABLE in name]
    model = sorted((name for name in inventory if prep.TABLE not in name), key=order)
    for names in (table, model) if reuse else (model, table):
        _process(names, inventory, output, reuse, wait, workers)
    _rows(output, data)
    report = _report(output, inventory, marker, len(meta))
    _publish(output / "df11.json", stream._json(report))
    # sources.json is the direct trainer's completion signal.
    _publish(output / "sources.json", meta)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("metadata", "tokenizer", "output"):
        cli.add_argument("--" + field, required=True, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    cli.add_argument("--reuse", type=Path)
    cli.add_argument("--wait", action="store_true")
    cli.add_argument("--resume", action="store_true")
    print(build(**vars(cli.parse_args())))
