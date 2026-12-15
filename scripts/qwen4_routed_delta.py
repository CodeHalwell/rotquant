"""Transfer packed Qwen4 expert layers relative to a byte-identical balanced model.

The transfer index lists only delta.json and the binary shards. Each layer's
ordered spans are [base offset, length, changed scales]. An offset of -1 takes
literal bytes from the shards, including the exact padded safetensors header.
Nonzero scale counts patch the original projection's FP16 words in place.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import mmap
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_FORMAT = "qwen4-split-delta-v1"
_LAYERS = 40
_SHARD = 60_000_000
_LIMIT = 512_000_000
_GROUPS = 8192
_SCALES = 2 * _GROUPS
_COST = {b: _GROUPS * (2 + width) for b, width in enumerate((26, 32, 48, 64), 1)}


def _check(valid, reason):
    if not valid:
        raise ValueError(reason)


def _size(path):
    _check(path.is_file() and not path.is_symlink(), f"Expected regular file: {path}")
    return path.stat().st_size


@contextmanager
def _stage(output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "out"
        root.mkdir()
        yield root
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        root.rename(output)


def _write(root, name, data):
    if isinstance(data, (dict, list)):
        data = json.dumps(data, separators=(",", ":"), sort_keys=True).encode() + b"\n"
    _check(0 < len(data) <= _SHARD, "Oversized or empty transfer file")
    with (root / name).open("xb") as f:
        f.write(data)
    return {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _read(root, index, name):
    entry = index.pop(name, None)
    path = root / name
    _check(entry and 0 < entry["bytes"] == _size(path) <= _SHARD, f"Invalid file size: {name}")
    data = path.read_bytes()
    _check(hashlib.sha256(data).hexdigest() == entry["sha256"], f"Checksum mismatch: {name}")
    return data


@contextmanager
def _mapped(root, name):
    path = Path(root) / name
    _check(8 < _size(path) <= _LIMIT, f"Invalid layer size: {name}")
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        digest = hashlib.sha256(data).hexdigest()
        manifest = path.parent / "manifest.json"
        if manifest.exists():
            entries = json.loads(manifest.read_bytes())["layers"]
            item = next((v for v in entries if v["name"] == name), None)
            _check(
                item and (item["bytes"], item["sha256"]) == (len(data), digest),
                f"Manifest mismatch: {name}",
            )
        yield data, digest


def _widths(data, start, header):
    spec = header["bits"]
    left, right = spec["data_offsets"]
    n, roles = spec["shape"]
    _check(
        spec["dtype"] == "I64" and 8 <= n <= 256 and roles == 3 and right - left == n * 24,
        "Invalid precision plan",
    )
    bits = np.frombuffer(data[start + left : start + right], dtype="<i8")
    _check(bits.size == 3 * n and np.all((1 <= bits) & (bits <= 4)), "Invalid precision")
    return [_COST[b] for b in bits.tolist()]


def _layout(data):
    length = int.from_bytes(data[:8], "little")
    start = 8 + length
    _check(0 < length <= 1 << 20 and start < len(data), "Invalid safetensors header")
    header = json.loads(data[8:start])
    header.pop("__metadata__", None)
    _check({"bits", "codes"} <= header.keys(), "Missing expert tensors")
    widths = _widths(data, start, header)
    # Use expert-major projection numbers, independent of code offsets and
    # of the order in which the other tensors were serialized.
    spans = {None: (0, start)}
    pos = start
    for name, spec in sorted(header.items(), key=lambda entry: entry[1]["data_offsets"]):
        left, right = spec["data_offsets"]
        _check(left + start == pos and pos < right + start <= len(data), "Bad tensor offsets")
        if name == "codes":
            _check(
                spec["dtype"] == "U8" and spec["shape"] == [sum(widths)] == [right - left],
                "Incorrect projection payload size",
            )
            for i, width in enumerate(widths):
                spans[i] = pos, pos + width
                pos += width
        else:
            spans[name] = pos, right + start
            pos = right + start
    _check(pos == len(data), "Unexpected safetensors trailer")
    return spans


def _scale_patch(before, after):
    old = np.frombuffer(before, dtype="<u2", count=_GROUPS)
    new = np.frombuffer(after, dtype="<u2", count=_GROUPS)
    changed = old != new
    count = int(changed.sum())
    if count == _GROUPS:
        return count, after[:_SCALES]
    if count * 2 < _GROUPS // 8:
        mask = np.flatnonzero(changed).astype("<u2").tobytes()
    else:
        mask = np.packbits(changed).tobytes()
    return count, mask + new[changed].tobytes()


def _difference(source, target):
    old = _layout(source)
    spans, payload = [], bytearray()
    for key, (start, end) in _layout(target).items():
        new = target[start:end]
        left, right = old.get(key, (0, 0))
        prior = source[left:right]
        if key is not None and prior == new:
            spans.append([left, len(new), 0])
        elif isinstance(key, int) and prior[_SCALES:] == new[_SCALES:]:
            count, patch = _scale_patch(prior, new)
            spans.append([left, len(new), count])
            payload.extend(patch)
        else:
            spans.append([-1, len(new), 0])
            payload.extend(new)
    return spans, payload


def _pack_layer(base, trial, stage, i, index):
    name = f"layer{i:02}.safetensors"
    with _mapped(base, name) as (source, reference), _mapped(trial, name) as (target, digest):
        spans, payload = _difference(source, target)
        size = len(target)
    chunks = 0
    for start in range(0, len(payload), _SHARD):
        path = f"layer{i:02}.{chunks:03}.bin"
        index.append(_write(stage, path, memoryview(payload)[start : start + _SHARD]))
        chunks += 1
    return {
        "name": name,
        "bytes": size,
        "sha256": digest,
        "base_sha256": reference,
        "chunks": chunks,
        "spans": spans,
    }


def pack(base, trial, output):
    """Write expert-layer differences to a fresh directory and return its transfer index."""
    index, layers = [], []
    with _stage(output) as stage:
        for i in range(_LAYERS):
            layers.append(_pack_layer(base, trial, stage, i, index))
            print("packed", i, layers[-1]["sha256"], flush=True)
        index.append(_write(stage, "delta.json", {"format": _FORMAT, "layers": layers}))
        _write(stage, "index.json", index)
    return index


def _take(stream, size):
    data = stream.read(size)
    _check(len(data) == size, "Truncated delta")
    return data


def _patch(old, count, stream):
    _check(len(old) in _COST.values() and 0 < count <= _GROUPS, "Invalid scale patch")
    if count == _GROUPS:
        return _take(stream, _SCALES) + old[_SCALES:]
    if count * 2 < _GROUPS // 8:
        ids = np.frombuffer(_take(stream, count * 2), dtype="<u2")
        _check(ids[-1] < _GROUPS and np.all(ids[1:] > ids[:-1]), "Invalid scale positions")
    else:
        mask = np.frombuffer(_take(stream, _GROUPS // 8), dtype=np.uint8)
        ids = np.flatnonzero(np.unpackbits(mask))
        _check(len(ids) == count, "Invalid scale mask")
    values = np.frombuffer(old, dtype="<u2", count=_GROUPS).copy()
    values[ids] = np.frombuffer(_take(stream, count * 2), dtype="<u2")
    return values.tobytes() + old[_SCALES:]


def _rebuild(path, source, stream, record):
    total = 0
    digest = hashlib.sha256()
    with path.open("xb") as f:
        for offset, length, count in record["spans"]:
            total += length
            _check(0 < length and total <= record["bytes"] <= _LIMIT, "Invalid target size")
            if offset == -1:
                _check(count == 0, "Unexpected literal scale patch")
                block = _take(stream, length)
            else:
                _check(0 <= offset <= len(source) - length, "Invalid base span")
                block = source[offset : offset + length]
                if count:
                    block = _patch(block, count, stream)
            digest.update(block)
            f.write(block)
    _check(not stream.read(1) and total == record["bytes"], "Invalid delta length")
    _check(digest.hexdigest() == record["sha256"], f"Reconstruction mismatch: {path.name}")


def restore(base, delta, output):
    """Verify and rebuild only layerNN.safetensors files, without replacing existing files."""
    delta = Path(delta)
    _check(0 < _size(delta / "index.json") <= _SHARD, "Invalid transfer index size")
    entries = json.loads((delta / "index.json").read_bytes())
    index = {e["path"]: e for e in entries}
    _check(len(index) == len(entries), "Duplicate shard path")
    manifest = json.loads(_read(delta, index, "delta.json"))
    layers = manifest["layers"]
    _check(manifest["format"] == _FORMAT and len(layers) == _LAYERS, "Unexpected delta format")
    with _stage(output) as stage:
        for i, layer in enumerate(layers):
            name = f"layer{i:02}.safetensors"
            _check(layer["name"] == name and 0 < layer["chunks"] <= len(index), "Invalid layer")
            with _mapped(base, name) as (source, digest), io.BytesIO() as stream:
                _check(digest == layer["base_sha256"], f"Base mismatch: {name}")
                for j in range(layer["chunks"]):
                    stream.write(_read(delta, index, f"layer{i:02}.{j:03}.bin"))
                stream.seek(0)
                _rebuild(stage / name, source, stream, layer)
            print("restored", i, layer["sha256"], flush=True)
        _check(not index, "Unexpected transfer files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, arg in (("pack", "trial"), ("restore", "delta")):
        cmd = commands.add_parser(action)
        for key in ("base", arg, "output"):
            cmd.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    {"pack": pack, "restore": restore}[args.pop("action")](**args)
