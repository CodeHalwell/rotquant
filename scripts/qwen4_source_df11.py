"""Bit-exact transport of a verified direct Qwen4 model directory.

Only contiguous BF16 tensor data enters DFloat11. Version 1 keeps the rest
literal. Version 2 optionally applies rANS to selected non-BF16 streams. The archive
contains no paths. Its version fixes the order of the direct model's files.
Packing replays the saved archive into hashes, without a second model copy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

from safetensors import safe_open

from rotquant import dfloat11 as df
from rotquant import entropy
from scripts import qwen4_source_train as tr

FORMAT = "qwen4-source-df11-v1"
MAGIC = b"RQQ4DF11\x01"
ANS_MAGIC = b"RQQ4DF11\x02"
ANS_FORMAT = "qwen4-source-df11-rans-v2"
ANS_KINDS = {2: "bytes", 3: "five_bit", 4: "half_high", 5: "row_last"}
FILE = struct.Struct("<Q32s")  # original file length and SHA-256
BLOCK = struct.Struct("<BI")  # 0 for literal, 1 for DF11, then stored length


def _paths():
    return [
        "manifest.json",
        "tokenizer.json",
        "body/manifest.json",
        f"body/{tr.PAYLOAD}",
        "ple/manifest.json",
        *(f"ple/{i:03}.safetensors" for i in range(tr.ple.PARTS)),
        *(f"layer{i:02}.safetensors" for i in range(40)),
    ]


def _inventory(model, pin):
    manifest = tr.verify(model, pin)
    body = tr._read(model / "body/manifest.json")
    ple = tr._read(model / "ple/manifest.json")
    hashes = [
        pin,
        manifest["tokenizer_sha256"],
        manifest["body"]["manifest_sha256"],
        body["payload_sha256"],
        manifest["ple"]["manifest_sha256"],
        *(part["sha256"] for part in ple["parts"]),
        *(layer["sha256"] for layer in manifest["layers"]),
    ]
    return {
        name: ((model / name).stat().st_size, bytes.fromhex(digest))
        for name, digest in zip(_paths(), hashes, strict=True)
    }


def _spans(path, size):
    """Yield (BF16, bytes) in physical order. Never infer dtype from tensor names."""
    if path.suffix != ".safetensors":
        yield False, size
        return
    with path.open("rb") as src:
        n = int.from_bytes(src.read(8), "little")
        if not 0 < n <= min(size - 8, df.MAX_BYTES):
            raise ValueError("Invalid safetensors header length")
        header = json.loads(src.read(n), object_pairs_hook=tr.budgeter.audit_model._unique)
    header.pop("__metadata__", None)
    cursor = 0
    bf16 = []
    # The reader validates complete, non-overlapping coverage and dtypes.
    # get_slice reads metadata only, even for the largest packed tensors.
    with safe_open(path, framework="pt", device="cpu") as tensors:
        if set(tensors.keys()) != set(header):
            raise ValueError("Inconsistent safetensors inventory")
        for name, item in header.items():
            if item["dtype"] != "BF16":
                continue
            view = tensors.get_slice(name)
            start, stop = item["data_offsets"]
            if view.get_dtype() != "BF16" or stop - start != 2 * math.prod(view.get_shape()):
                raise ValueError("Invalid BF16 range")
            if stop > start:
                bf16.append((8 + n + start, 8 + n + stop))
    first = 0
    for start, stop in sorted(bf16):
        if not cursor <= start < stop <= size:
            raise ValueError("Overlapping or out-of-bounds BF16 range")
        if start > cursor:
            if cursor > first:
                yield True, cursor - first
            yield False, start - cursor
            first = start
        cursor = stop
    if cursor > first:
        yield True, cursor - first
    if cursor < size:
        yield False, size - cursor


def _blocks(reader, kind, remaining, lib):
    """Preserve the caller's aligned rows, including on the last partial block."""
    limit = df.MAX_BYTES
    if kind in ANS_KINDS:
        from rotquant import qwen4_ans

        width = {4: 2, 5: 17}.get(kind, 1)
        if remaining % width:
            raise ValueError("Unaligned rANS span")
        limit = min(limit, entropy._CHUNK)
        period = {2: 8, 3: 5, 4: 16, 5: 136}[kind]
        limit -= limit % period
        if not limit:
            raise ValueError("Block too small for the selected code")
    while remaining:
        n = min(remaining, limit)
        data = reader.read(n)
        if len(data) != n:
            raise ValueError("Truncated model input")
        if kind == 1:
            yield 1, df.pack(data)
        elif kind in ANS_KINDS:
            payload = qwen4_ans.encode(data, kind, lib)
            yield (kind, payload) if payload is not None else (0, data)
        elif kind == 0:
            yield 0, data
        else:
            raise ValueError("Unexpected archive coding")
        remaining -= n


def _encode(model, inventory, path, *, lib=None):
    segments = _spans
    if lib is not None:
        from scripts.qwen4_ans_spans import spans

        segments = spans
    with path.open("xb") as out:
        out.write(MAGIC if lib is None else ANS_MAGIC)
        for name, (size, digest) in inventory.items():
            src = model / name
            if src.is_symlink() or not src.is_file() or not size:
                raise ValueError("Invalid source file")
            out.write(FILE.pack(size, digest))
            with src.open("rb") as reader:
                for kind, span in segments(src, size):
                    for code, payload in _blocks(reader, kind, span, lib):
                        out.write(BLOCK.pack(code, len(payload)))
                        out.write(payload)
                if reader.tell() != size or reader.read(1):
                    raise ValueError("Changed source length")


def _replay(path, pin, *, expected=None, dest=None, lib=None):
    """Verify the whole archive in bounded chunks, optionally restoring its files."""
    archive = hashlib.sha256()
    source_bytes = bf16_bytes = encoded_bytes = 0
    savings = dict.fromkeys(ANS_KINDS.values(), 0)
    with path.open("rb") as stream, ExitStack() as stack:

        def take(n):
            raw = stream.read(n)
            if len(raw) != n:
                raise ValueError("Truncated archive")
            archive.update(raw)
            return raw

        magic = take(len(MAGIC))
        if magic == ANS_MAGIC:
            from rotquant import qwen4_ans

            if lib is None:
                lib = stack.enter_context(entropy._compiled())
        elif magic != MAGIC:
            raise ValueError("Invalid RotQuant DFloat11 archive")
        for name in _paths():
            size, digest = FILE.unpack(take(FILE.size))
            if (
                not size
                or (name == "manifest.json" and digest.hex() != pin)
                or (expected is not None and expected[name] != (size, digest))
            ):
                raise ValueError(f"Unexpected source identity for {name}")
            if dest is not None:
                (dest / name).parent.mkdir(exist_ok=True)
            restored = hashlib.sha256()
            remaining = size
            with nullcontext() if dest is None else (dest / name).open("xb") as output:
                while remaining:
                    kind, n = BLOCK.unpack(take(BLOCK.size))
                    if kind in ANS_KINDS and magic == ANS_MAGIC:
                        limit = min(entropy._CHUNK, df.MAX_BYTES)
                    elif kind in (0, 1):
                        limit = df.MAX_BYTES + kind * (df.HEAD.size + df.DIGEST)
                    else:
                        raise ValueError("Invalid archive coding")
                    if not 0 < n <= limit:
                        raise ValueError("Invalid archive block")
                    raw = take(n)
                    if kind == 1:
                        raw = df.unpack(raw)
                        bf16_bytes += len(raw)
                        encoded_bytes += n
                    elif kind in ANS_KINDS:
                        raw = qwen4_ans.decode(raw, kind, lib)
                        if not n < len(raw) <= limit:
                            raise ValueError("Invalid rANS decoded length")
                        savings[ANS_KINDS[kind]] += len(raw) - n
                    if not 0 < len(raw) <= remaining:
                        raise ValueError("Invalid restored file length")
                    remaining -= len(raw)
                    restored.update(raw)
                    if output is not None:
                        output.write(raw)
            if restored.digest() != digest:
                raise ValueError(f"Restored file digest mismatch for {name}")
            source_bytes += size
        if stream.read(1) or not bf16_bytes:
            raise ValueError("Unexpected trailing bytes or no BF16 spans")
        length = stream.tell()
    return {
        "format": FORMAT if magic == MAGIC else ANS_FORMAT,
        "manifest_sha256": pin,
        "source_bytes": source_bytes,
        "artifact_bytes": length,
        "archive_sha256": archive.hexdigest(),
        "bf16_bytes": bf16_bytes,
        "bf16_encoded_bytes": encoded_bytes,
        "framing_bytes": length
        - encoded_bytes
        - (source_bytes - bf16_bytes)
        + sum(savings.values()),
        **({"rans_saved_bytes": savings} if magic == ANS_MAGIC else {}),
        "bit_exact": True,
    }


@contextmanager
def _stage(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "verified"
        stage.mkdir()
        yield stage
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)


def pack(model, manifest_sha256, output, *, rans=False):
    """Archive a direct model to a new directory. Return the SHA-256 of receipt.json."""
    model, output = Path(model), Path(output)
    if model.is_symlink() or output.resolve().is_relative_to(model.resolve()):
        raise ValueError("Choose a separate output and a direct model directory")
    if type(rans) is not bool:
        raise ValueError("Expected a boolean rANS setting")
    with _stage(output) as stage, entropy._compiled() if rans else nullcontext() as lib:
        inventory = _inventory(model, manifest_sha256)
        path = stage / "model.rqdf"
        _encode(model, inventory, path, lib=lib)
        receipt = _replay(path, manifest_sha256, expected=inventory, lib=lib)
        if receipt["source_bytes"] != tr._bytes(model):
            raise ValueError("Unexpected source package length")
        digest = tr.write(stage / "receipt.json", receipt)
    return digest


def unpack(archive, archive_sha256, manifest_sha256, output):
    """Restore a fresh direct model directory, checking both external SHA-256 pins."""
    archive, output = Path(archive), Path(output)
    if archive.is_symlink() or not archive.is_file() or tr.sha(archive) != archive_sha256:
        raise ValueError("Unexpected archive digest")
    with _stage(output) as stage:
        receipt = _replay(archive, manifest_sha256, dest=stage)
        if receipt["archive_sha256"] != archive_sha256:
            raise ValueError("Archive changed during restore")
        tr.verify(stage, manifest_sha256)
    return manifest_sha256


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--unpack", type=Path, metavar="ARCHIVE")
    cli.add_argument("--archive-sha256")
    cli.add_argument("--rans", action="store_true", help="Apply rANS to selected non-BF16 data")
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    if (args.unpack is None) != (args.archive_sha256 is None):
        cli.error("Use --unpack together with --archive-sha256")
    if args.unpack is None:
        print(pack(args.model, args.manifest_sha256, args.output, rans=args.rans))
    else:
        if args.rans:
            cli.error("Unpacking detects the archive version automatically")
        print(unpack(args.unpack, args.archive_sha256, args.manifest_sha256, args.output))
