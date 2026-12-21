"""Losslessly stage original Qwen4 BF16 tensor ranges before RotQuant fitting.

The archive stores independent BF16 frames. Indices stay int64. A diagnostic
capture includes only the PLE addresses of 72 known windows. Full-cache mode
also packs all original PLE shards and retains the original capture receipt.
Every tensor must match the external original SHA-256 *after* decoding.
"""

import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path

import torch

from rotquant import dfloat11 as df
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

SIZE = struct.Struct("<I")
FORMAT = "rotquant-bf16-df11-v1"


def _parts(handle, length):
    left = length
    while left:
        n = min(left, df.MAX_BYTES)
        prefix = handle.read(SIZE.size)
        if len(prefix) != SIZE.size:
            raise ValueError("Truncated DFloat11 size")
        size = SIZE.unpack(prefix)[0]
        if size > df.HEAD.size + df.DIGEST + n:
            raise ValueError("Oversized DFloat11 frame")
        raw = df.unpack(handle.read(size))
        if len(raw) != n:
            raise ValueError("Unexpected DFloat11 output length")
        yield raw
        left -= n
    if handle.read(1):
        raise ValueError("Trailing DFloat11 frame")


def _verified(path, spec, buffer=None):
    digest = hashlib.sha256()
    cursor = 0
    with path.open("rb") as f:
        for part in _parts(f, spec["stop"] - spec["start"]):
            digest.update(part)
            if buffer is not None:
                buffer[cursor : cursor + len(part)] = part
            cursor += len(part)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError("Decoded weights differ from pinned BF16")


def tensor(root, spec):
    path = tr.prep._file(root, spec)
    if spec["dtype"] == "I64":
        return tr.prep.tensor(root, spec)
    archive = path.with_suffix(".rqdf")
    length = spec["stop"] - spec["start"]
    if archive.is_symlink() or spec["dtype"] != "BF16" or length != 2 * math.prod(spec["shape"]):
        raise ValueError("Invalid BF16 tensor specification")
    data = bytearray(length)
    _verified(archive, spec, data)
    return torch.frombuffer(data, dtype=torch.bfloat16).view(spec["shape"])


def convert(path, output, spec):
    """Publish a verified new archive without overwriting an existing result."""
    if path.is_symlink() or output.is_symlink() or spec["dtype"] != "BF16":
        raise ValueError("Expected a BF16 tensor and separate regular files")
    size = spec["stop"] - spec["start"]
    if size <= 0 or size != 2 * math.prod(spec["shape"]):
        raise ValueError("Invalid BF16 length")
    if output.exists():
        # The raw staging range can be released as soon as its archive is
        # verified. On resume the external source digest is authoritative.
        _verified(output, spec)
        return output.stat().st_size
    if path.stat().st_size != size:
        raise ValueError("Invalid BF16 length")
    with tempfile.NamedTemporaryFile(dir=output.parent) as tmp:
        with path.open("rb") as f:
            while chunk := f.read(df.MAX_BYTES):
                encoded = df.pack(chunk)
                tmp.write(SIZE.pack(len(encoded)))
                tmp.write(encoded)
        tmp.flush()
        _verified(Path(tmp.name), spec)
        os.link(tmp.name, output)
    return output.stat().st_size


def _wait(path, wait):
    if wait and not path.exists():
        tr.StagingSource.wait_for(None, path)


def build(cache, metadata, output, *, wait=False, resume=False, full=False):
    if tr.sha(metadata) != tr.SOURCE:
        raise ValueError("Wrong Qwen4 source")
    data = json.loads(metadata.read_bytes())
    if cache.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(
        cache.resolve()
    ):
        raise ValueError("Choose a separate DFloat11 cache")
    root = cache if full else cache / "source"
    dest = output if full else output / "source"
    if output.exists() and (not resume or (output / "df11.json").exists()):
        raise FileExistsError(output)
    dest.mkdir(parents=True, exist_ok=resume)
    marker = {"format": FORMAT, "source_sha256": tr.SOURCE, "full": full}
    stream._publish(output / "format.json", stream._json(marker))
    inventory = data["inventory"]
    names = [n for n in inventory if full or tr.prep.TABLE not in n]

    def order(n):
        if n == tr.prep.EMBED:
            return -1
        if n.startswith(tr.prep.PREFIX):
            return int(n.removeprefix(tr.prep.PREFIX).split(".")[0])
        return 40

    t = time.monotonic()
    raw = encoded = count = 0
    for name in sorted(names, key=order):
        s = inventory[name]
        path = tr.prep._file(root, s)
        dst = dest / path.name
        if s["dtype"] == "I64" or not dst.with_suffix(".rqdf").exists():
            _wait(path.with_suffix(".sha256"), wait)
        if s["dtype"] == "I64":
            tr.prep._check(path, s, s["sha256"])
            stream._publish(dst, path.read_bytes())
        else:
            raw += s["stop"] - s["start"]
            encoded += convert(path, dst.with_suffix(".rqdf"), s)
            count += 1
        stream._publish(dst.with_suffix(".sha256"), s["sha256"].encode())
        if name == tr.prep.EMBED or name.endswith(".experts.gate_up_proj"):
            print(
                name,
                round(time.monotonic() - t, 1),
                raw,
                encoded,
                round(100 * encoded / raw, 4),
                flush=True,
            )
    if full:
        for key, expected in (
            ("sources.json", tr.SOURCE),
            ("rows.safetensors", data["rows"]["sha256"]),
            ("tokenizer.json", tr.prep.TOKENIZER),
        ):
            if tr.sha(cache / key) != expected:
                raise ValueError("Invalid source cache companion")
            stream._publish(output / key, (cache / key).read_bytes())
    else:
        _wait(cache / "ple72.safetensors", wait)
        stream._publish(output / "ple72.safetensors", (cache / "ple72.safetensors").read_bytes())
    result = {
        **marker,
        "bf16_tensors": count,
        "bf16_bytes": raw,
        "bf16_encoded_bytes": encoded,
        "bf16_percent": 100 * encoded / raw,
        "cache_bytes_before_receipt": tr._bytes(output),
        "bit_exact": True,
        "seconds": time.monotonic() - t,
    }
    tr.write(output / "df11.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "metadata", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wait", action="store_true")
    print(build(**vars(p.parse_args())))
