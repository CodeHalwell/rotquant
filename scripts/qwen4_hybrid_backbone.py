"""Extract a stock UD-IQ1_S text backbone for an external RotQuant PLE table.

Only the first GGUF shard is needed. One small control tensor moves to the end
to make room for separate projection descriptors without shifting gigabytes
of weights. On APFS this keeps the bulk of the input shared via copy-on-write.
Pass --digest with an existing extracted backbone to change only the table pin.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

SOURCE = "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee"
SOURCE_BYTES = 9_752_076_384
MTP_BYTES = 486_792_192
PLE = "30e297278d41eea21176007a145341867bce6a3aa41087e2eaeef905a58d406b"
PIN = "rotquant.qwen4.ngram"
MODE = "ngram-v1"
PIECES = {
    "hc_attn_down_inject": (8192, 260, 256, "hc_attn_down", "hc_attn_inject"),
    "hc_ffn_down_inject": (8192, 260, 256, "hc_ffn_down", "hc_ffn_inject"),
    "ssm_beta_alpha": (2048, 64, 32, "ssm_beta", "ssm_alpha"),
    "attn_qkv_gate": (2048, 12288, 8192, "attn_qkv", "attn_gate"),
}
CHUNK = 4 << 20


def _valid(pin):
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Expected a lowercase SHA-256")
    return pin


def _reader(path):
    package = Path(__file__).resolve().parents[1] / "third_party/llama.cpp/gguf-py"
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    import gguf

    return gguf.GGUFReader(path)


def _string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _metadata_string(name, value):
    return _string(name) + struct.pack("<I", 8) + _string(value)


@dataclass(frozen=True)
class _Tensor:
    name: str
    shape: tuple[int, ...]
    kind: int
    start: int
    size: int

    def descriptor(self, offset):
        return (
            _string(self.name)
            + struct.pack("<I", len(self.shape))
            + struct.pack("<" + "Q" * len(self.shape), *self.shape)
            + struct.pack("<IQ", self.kind, offset)
        )


def _split(t):
    """GGUF rows are contiguous. Preserve quantized blocks without decoding."""
    match = re.fullmatch(r"(blk\.\d+\.)(\w+)\.weight", t.name)
    if match is None or match[2] not in PIECES:
        return [t]
    width, rows, left, first, second = PIECES[match[2]]
    if t.shape != (width, rows) or t.size % rows:
        raise ValueError(f"Unexpected fused tensor layout: {t.name}")
    cut = t.size // rows * left
    return [
        _Tensor(match[1] + first + ".weight", (width, left), t.kind, t.start, cut),
        _Tensor(
            match[1] + second + ".weight", (width, rows - left), t.kind, t.start + cut, t.size - cut
        ),
    ]


def _inventory(reader):
    tensors = []
    mtp = 0
    pos = int(reader.data_offset)
    for item in reader.tensors:
        size = int(item.n_bytes)
        if int(item.data_offset) != pos or size % 32:
            raise ValueError("Unexpected source tensor padding or order")
        if item.name.startswith("blk.40."):
            mtp += size
        else:
            t = _Tensor(item.name, tuple(map(int, item.shape)), int(item.tensor_type), pos, size)
            tensors.extend(_split(t))
        pos += size
    if mtp != MTP_BYTES or pos != SOURCE_BYTES or len(tensors) != 1021:
        raise ValueError("Wrong MTP size or tensor inventory")
    if len({t.name for t in tensors}) != len(tensors) or any(t.size % 32 for t in tensors):
        raise ValueError("Invalid tensor split")
    return tensors


def _fields(reader, ngram):
    # Copy complete, unmodified typed metadata fields including tokens, merges,
    # chat template, quantization and the 64-bit PLE hash constants.
    fields = {}
    entries = [f for k, f in reader.fields.items() if not k.startswith("GGUF.")]
    ends = [f.offset for f in entries[1:]] + [reader.tensors[0].field.offset]
    for field, end in zip(entries, ends, strict=True):
        name = field.name
        if name.startswith("split.") or name == "qwen4exp.nextn_predict_layers":
            continue
        raw = reader.data[field.offset : end].tobytes()
        if name == "qwen4exp.block_count":
            raw = raw[:-4] + struct.pack("<I", 40)
        elif name in ("qwen4exp.attention.recurrent_layers", "qwen4exp.attention.compress_ratios"):
            # GGUF array payload is element type, element count, then flat data.
            count_at = len(_string(name)) + 8
            if len(field.contents()) != 41:
                raise ValueError("Expected 41 layer descriptors")
            width = (len(raw) - count_at - 8) // 41
            raw = raw[:count_at] + struct.pack("<Q", 40) + raw[count_at + 8 : -width]
        fields[name] = raw
    for name, value in (("format", MODE), ("source", SOURCE), ("ple", PLE), ("ngram", ngram)):
        key = "rotquant.qwen4." + name
        fields[key] = _metadata_string(key, value)
    return fields


def _layout(tensors, fields, base):
    # Moving an 8 KiB shared gate to the end releases enough space for
    # the 140 extra descriptors. Only the first router needs shifting.
    tensors = list(tensors)
    tensors.append(tensors.pop(1))
    start = base + tensors[-1].size
    descriptors = bytearray()
    offset = 0
    for tensor in tensors:
        descriptors.extend(tensor.descriptor(offset))
        offset += tensor.size
    prefix = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields) + 1)
    prefix += b"".join(fields.values())
    pad = "rotquant.qwen4.padding"
    n = start - len(prefix) - len(descriptors) - len(_metadata_string(pad, ""))
    if n < 0 or start % 32:
        raise ValueError(f"Insufficient room for new GGUF header ({n})")
    return prefix + _metadata_string(pad, " " * n) + descriptors, tensors


def _clone(source, target):
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(source), os.fsencode(target), 0) == 0:
            return True
    # For non-APFS filesystems write directly into an empty file.
    target.touch(exist_ok=False)
    return False


def _blocks(src, start, size):
    src.seek(start)
    while size:
        raw = src.read(min(size, CHUNK))
        if not raw:
            raise ValueError("Truncated input")
        yield raw
        size -= len(raw)


def _write(source, target, header, tensors):
    cloned = _clone(source, target)
    changed = len(header)
    with source.open("rb") as src, target.open("r+b") as out:
        out.write(header)
        for tensor in tensors:
            if cloned and tensor.start == out.tell():
                out.seek(tensor.size, 1)
                continue
            for chunk in _blocks(src, tensor.start, tensor.size):
                out.write(chunk)
            changed += tensor.size
        out.truncate()
    return cloned, changed


def _verify(source, target, header, tensors):
    # Check every byte, including the descriptor directory and each half of
    # formerly fused projections. Digest the actual reopened output.
    digest = hashlib.sha256()
    with source.open("rb") as src, target.open("rb") as out:
        prefix = out.read(len(header))
        if prefix != header:
            raise ValueError("Output header mismatch")
        digest.update(prefix)
        for t in tensors:
            for chunk in _blocks(src, t.start, t.size):
                actual = out.read(len(chunk))
                if actual != chunk:
                    raise ValueError(f"Tensor differs from source: {t.name}")
                digest.update(actual)
        if out.read(1):
            raise ValueError("Trailing data after tensor payloads")
    return digest.hexdigest()


def _fresh(path):
    if path.is_symlink() or path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)


def _check(source, digest):
    _valid(digest)
    h = hashlib.sha256()
    with source.open("rb") as src:
        for block in _blocks(src, 0, source.stat().st_size):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError("Input GGUF digest mismatch")


def extract(source: Path, output: Path, ngram: str):
    """Build a fresh single-file text backbone. Supply SHA-256 of ngram/manifest.json."""
    _valid(ngram)
    source, output = Path(source), Path(output)
    _fresh(output)
    if source.stat().st_size != SOURCE_BYTES:
        raise ValueError("Expected first UD-IQ1_S GGUF shard")
    _check(source, SOURCE)
    print("Source verified", flush=True)
    reader = _reader(source)
    tensors = _inventory(reader)
    header, tensors = _layout(tensors, _fields(reader, ngram), int(reader.data_offset))
    del reader
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "backbone.gguf"
        cloned, changed = _write(source, stage, header, tensors)
        print(
            "Checking output tensors", len(tensors), "clone", cloned, "written", changed, flush=True
        )
        digest = _verify(source, stage, header, tensors)
        os.link(stage, output)
    return {
        "format": MODE,
        "source_sha256": SOURCE,
        "source_bytes": SOURCE_BYTES,
        "mtp_bytes_removed": MTP_BYTES,
        "source_tensors_removed": 30,
        "fused_tensors_split": 140,
        "verified_tensors": len(tensors),
        "header_bytes": len(header),
        "tensor_bytes": sum(t.size for t in tensors),
        "ngram_sha256": ngram,
        "sha256": digest,
        "bytes": output.stat().st_size,
        "cloned": cloned,
        "bytes_written": changed,
    }


def _pin_offset(header):
    marker = _metadata_string(PIN, "")[:-8] + struct.pack("<Q", 64)
    if header.count(marker) != 1 or _metadata_string("rotquant.qwen4.format", MODE) not in header:
        raise ValueError("Missing or ambiguous RotQuant n-gram pin")
    start = header.index(marker) + len(marker)
    _valid(header[start : start + 64].decode("ascii"))
    return start


def retarget(source: Path, output: Path, ngram: str, digest: str):
    """Create an independent sibling and replace only the 64-byte table manifest pin."""
    _valid(ngram)
    source, output = Path(source), Path(output)
    _fresh(output)
    _check(source, digest)
    with source.open("rb") as src:
        header = src.read(12 << 20)
    start = _pin_offset(header)
    replacement = header[:start] + ngram.encode() + header[start + 64 :]
    size = source.stat().st_size
    tail = _Tensor("payload", (), 0, len(header), size - len(header))
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "backbone.gguf"
        cloned = _clone(source, stage)
        if cloned:
            with stage.open("r+b") as out:
                out.seek(start)
                out.write(ngram.encode())
        else:
            with source.open("rb") as src, stage.open("wb") as out:
                out.write(replacement)
                for chunk in _blocks(src, tail.start, tail.size):
                    out.write(chunk)
        result = _verify(source, stage, replacement, [tail])
        os.link(stage, output)
    return {
        "format": MODE,
        "source_sha256": digest,
        "ngram_sha256": ngram,
        "sha256": result,
        "bytes": size,
        "cloned": cloned,
        "bytes_written": 64 if cloned else size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "output", "receipt"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--ngram", required=True)
    parser.add_argument(
        "--digest", help="Retarget a previously verified backbone with this SHA-256"
    )
    args = vars(parser.parse_args())
    receipt = args.pop("receipt")
    _fresh(receipt)
    if args["digest"] is None:
        del args["digest"]
        info = extract(**args)
    else:
        info = retarget(**args)
    with receipt.open("x") as report:
        report.write(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print(json.dumps(info))
