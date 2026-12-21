"""Repackage the pinned UD-IQ2_M shards for matched native text decoding.

Only descriptors and offsets change for retained tensors. Keep the original
IQ4_NL table in the GGUF, omit the unused MTP branch as in the two releases.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from scripts import qwen4_hybrid_backbone as bb

SHARDS = (
    "8d1e8959bfc6d8311ddb67caf71b3334fccff0d74550abccf89b92babd1327cd",
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
)


def layout(first, second):
    fields = {
        name: raw
        for name, raw in bb._fields(first, "0" * 64).items()
        if not name.startswith("rotquant.")
    }
    body = []
    mtp = 0
    for x in first.tensors:
        if x.name.startswith("blk.40."):
            mtp += int(x.n_bytes)
            continue
        part = bb._Tensor(
            x.name, tuple(map(int, x.shape)), int(x.tensor_type), int(x.data_offset), int(x.n_bytes)
        )
        body.extend(bb._split(part))
    (table,) = second.tensors
    if (
        mtp != bb.MTP_BYTES
        or len(body) != 1021
        or len({t.name for t in body}) != 1021
        or table.name != "per_layer_token_embd.weight"
        or tuple(table.shape) != (128, 160003584)
        or table.tensor_type.name != "IQ4_NL"
    ):
        raise ValueError("Unexpected UD-IQ2_M tensor inventory")
    body.append(
        bb._Tensor(
            table.name,
            tuple(map(int, table.shape)),
            int(table.tensor_type),
            int(table.data_offset),
            int(table.n_bytes),
        )
    )
    return bb._layout(body, fields, int(first.data_offset))


def convert(folder, output):
    sources = [
        (folder / f"Qwen4-35B-A3B-UD-IQ2_M-{i:05d}-of-00002.gguf").resolve(strict=True)
        for i in (1, 2)
    ]
    bb._fresh(output)
    for source, pin in zip(sources, SHARDS, strict=True):
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != pin:
                raise ValueError("Wrong UD-IQ2_M source digest")
    print("Verified both source files.", flush=True)
    header, tensors = layout(*(bb._reader(p) for p in sources))
    cloned = bb._clone(sources[0], output)
    if (
        output.is_symlink()
        or output.stat().st_nlink != 1
        or any(output.samefile(p) for p in sources)
    ):
        raise ValueError("Expected an independent destination")
    output.chmod(0o600)
    with output.open("r+b") as dst, sources[0].open("rb") as first, sources[1].open("rb") as second:
        dst.write(header)
        for t in tensors:
            source = second if t.name == "per_layer_token_embd.weight" else first
            if cloned and source is first and dst.tell() == t.start:
                dst.seek(t.size, 1)
            else:
                for chunk in bb._blocks(source, t.start, t.size):
                    dst.write(chunk)
        dst.truncate()
    print("Repacked. Checking every retained tensor.", flush=True)
    digest = hashlib.sha256(header)
    with output.open("rb") as dst, sources[0].open("rb") as first, sources[1].open("rb") as second:
        if dst.read(len(header)) != header:
            raise ValueError("Incorrect GGUF descriptors")
        for t in tensors:
            source = second if t.name == "per_layer_token_embd.weight" else first
            for chunk in bb._blocks(source, t.start, t.size):
                data = dst.read(len(chunk))
                if data != chunk:
                    raise ValueError(f"Changed tensor {t.name}")
                digest.update(data)
        if dst.read(1):
            raise ValueError("Trailing data in GGUF")
    return {
        "sha256": digest.hexdigest(),
        "tensors": len(tensors),
        "bytes": output.stat().st_size,
        "sources": list(SHARDS),
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.folder, args.output)))
