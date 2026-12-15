import errno
import hashlib
import json
import struct
import zlib

import numpy as np
import pytest

from rotquant import auxiliary
from rotquant.auxiliary import compress_auxiliary, restore_auxiliary


def round_trip(tmp_path, raw):
    original = tmp_path / "auxiliary.safetensors"
    packed = tmp_path / "auxiliary.rqa"
    restored = tmp_path / "restored.safetensors"
    original.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    assert compress_auxiliary(original, packed) == digest
    assert restore_auxiliary(packed, restored) == digest
    assert restored.read_bytes() == original.read_bytes() == raw
    return packed


@pytest.mark.parametrize("size", [0, 1, 2, 3, 127, 128, 129, 130, 389])
def test_exact_round_trip_at_block_edges(tmp_path, monkeypatch, size):
    monkeypatch.setattr(auxiliary, "_BLOCK_BYTES", 128)
    round_trip(tmp_path, np.random.default_rng(14).bytes(size))


def test_every_binary16_pattern_including_nan_payloads(tmp_path):
    round_trip(tmp_path, np.arange(65536, dtype="<u2").tobytes())


def test_bf16_derived_sidecar_compresses_across_real_blocks(tmp_path):
    # FP16 representations of BF16-derived values have three zero mantissa bits.
    rng = np.random.default_rng(45)
    values = rng.normal(size=(1 << 21) + 2).astype("<f2")
    values.view("<u2")[:] &= 0xFFF8
    meta = {
        "visual": {"dtype": "F16", "shape": list(values.shape), "data_offsets": [0, values.nbytes]}
    }
    header = json.dumps(meta).encode()
    header += b" " * (-len(header) % 8)
    raw = struct.pack("<Q", len(header)) + header + values.tobytes()
    packed = round_trip(tmp_path, raw)
    assert packed.stat().st_size < 0.85 * len(raw)


def test_refuses_existing_destinations_and_aliases(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"do not replace")
    packed = tmp_path / "package"
    compress_auxiliary(source, packed)
    before = packed.read_bytes()
    for operation, src, dst in [
        (compress_auxiliary, source, packed),
        (restore_auxiliary, packed, source),
        (compress_auxiliary, source, source),
        (restore_auxiliary, packed, packed),
    ]:
        with pytest.raises(FileExistsError):
            operation(src, dst)
    assert packed.read_bytes() == before
    assert source.read_bytes() == b"do not replace"


@pytest.mark.parametrize("hardlinks", [True, False])
def test_concurrent_destination_is_preserved(tmp_path, monkeypatch, hardlinks):
    link = auxiliary.os.link

    def racing_writer(staging, destination):
        destination.write_bytes(b"another writer")
        if hardlinks:
            return link(staging, destination)
        raise OSError(errno.ENOTSUP, "no hard links")

    monkeypatch.setattr(auxiliary.os, "link", racing_writer)
    source, packed = tmp_path / "src", tmp_path / "packed"
    source.write_bytes(b"sidecar")
    with pytest.raises(FileExistsError):
        compress_auxiliary(source, packed)
    assert packed.read_bytes() == b"another writer"


def test_rejects_truncated_modified_and_extended_packages(tmp_path):
    src, packed, restored = [tmp_path / name for name in ("src", "packed", "restored")]
    src.write_bytes(b"\x01\x23\x45\x67\x89")
    compress_auxiliary(src, packed)
    valid = packed.read_bytes()
    for i in range(len(valid)):
        changed = valid[:i] + bytes([valid[i] ^ 1]) + valid[i + 1 :]
        for invalid in (valid[:i], changed):
            packed.write_bytes(invalid)
            with pytest.raises(ValueError):
                restore_auxiliary(packed, restored)
            assert not restored.exists()
    packed.write_bytes(valid + b"!")
    with pytest.raises(ValueError, match="trailing"):
        restore_auxiliary(packed, restored)
    assert set(tmp_path.iterdir()) == {src, packed}


def test_untrusted_claimed_lengths_are_bounded(tmp_path):
    packed, restored = tmp_path / "packed", tmp_path / "restored"
    packed.write_bytes(
        auxiliary._HEADER.pack(auxiliary._MAGIC, 2**64 - 1) + auxiliary._BLOCK.pack(2**32 - 1, 1, 0)
    )
    with pytest.raises(ValueError, match="block length"):
        restore_auxiliary(packed, restored)
    assert not restored.exists()


@pytest.mark.parametrize("kind", ["overflow", "short", "broken", "suffix", "high", "low"])
def test_checks_compressed_streams_even_with_matching_crc(tmp_path, kind):
    count = 1024
    zero = zlib.compress(bytes(count))
    high = {
        "overflow": zlib.compress(bytes(1 << 20)),
        "short": zlib.compress(bytes(count - 1)),
        "broken": b"invalid",
        "suffix": zero + zero,
        "high": zlib.compress(b"\x20" * count),
    }.get(kind, zero)
    low = zlib.compress(b"\x08" * count) if kind == "low" else zero
    packed, restored = tmp_path / "packed", tmp_path / "restored"
    packed.write_bytes(
        auxiliary._HEADER.pack(auxiliary._MAGIC, 2 * count)
        + auxiliary._BLOCK.pack(len(high), len(low), zlib.crc32(high + low))
        + bytes(count)
        + high
        + low
        + hashlib.sha256(bytes(count * 2)).digest()
    )
    with pytest.raises(ValueError, match="stream|bit plane"):
        restore_auxiliary(packed, restored)
    assert not restored.exists()


def test_filesystem_without_hardlinks(tmp_path, monkeypatch):
    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "no hard links")

    monkeypatch.setattr(auxiliary.os, "link", unsupported)
    packed = round_trip(tmp_path, bytes(range(255)))

    def interrupted(src, dst, length):
        dst.write(src.read(2))
        raise OSError("interrupted")

    monkeypatch.setattr(auxiliary.shutil, "copyfileobj", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        restore_auxiliary(packed, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()
