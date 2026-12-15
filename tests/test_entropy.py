"""Lossless scalar archive invariants and GGUF byte-order integration."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from rotquant import entropy
from rotquant.native_v3 import NativeV3Layout

pytestmark = pytest.mark.skipif(
    not shutil.which(os.environ.get("CXX", "c++")), reason="optional C++17 codec"
)


@pytest.fixture(scope="module")
def lib():
    with entropy._compiled() as codec:
        yield codec


@pytest.mark.parametrize("bits", range(1, 9))
def test_odd_width_codes_and_no_gain_fallback(bits, lib):
    rng = np.random.default_rng(bits)
    ids = np.zeros(8192, dtype=np.uint8)
    ids[::8] = rng.integers(0, 1 << bits, size=len(ids) // 8)
    ids[1] = (1 << bits) - 1
    raw = np.packbits((ids[:, None] >> np.arange(bits)) & 1, bitorder="little").tobytes()
    tag, data = entropy._encode(raw, bits, lib)
    assert tag == entropy._ANS + bits and len(data) < len(raw)
    assert entropy._decode(tag, data, len(raw), lib) == raw
    for broken in (data[:-1], data + b"x", b"\xff\xff" + data[2:]):
        with pytest.raises(ValueError, match="invalid entropy record"):
            entropy._decode(tag, broken, len(raw), lib)
    noise = rng.bytes(2048 * bits)
    tag, data = entropy._encode(noise, bits, lib)
    assert len(data) <= len(noise)
    assert entropy._decode(tag, data, len(noise), lib) == noise


def test_real_gguf_roundtrip_and_integrity(monkeypatch, tmp_path, lib):
    root = Path(__file__).resolve().parents[1] / "third_party" / "llama.cpp"
    if not (root / "gguf-py").is_dir():
        pytest.skip("llama.cpp checkout absent")
    monkeypatch.syspath_prepend(str(root / "gguf-py"))
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "model.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen35")
    writer.add_string("description", "duplicate metadata " * 100)
    # Odd dimensions exercise packed-word tail bytes and GGUF alignment.
    for bits in (3, 4, 5, 6):
        spec = NativeV3Layout(bits, 128, 65, 129, 16)
        payload = spec.header() + bytes(spec.payload_bytes)
        writer.add_tensor(f"layer-{bits}.rqv3", np.frombuffer(payload, dtype=np.int8))
    writer.add_tensor("other", np.arange(65, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    original = path.read_bytes()
    archive = tmp_path / "model.rqans"
    report = entropy.pack_gguf(path, archive, llama_cpp=root)
    assert report["matrices"] == 4 and report["archive_bytes"] < len(original)
    assert report["sha256"] == hashlib.sha256(original).hexdigest()
    restored = tmp_path / "restored"
    entropy.unpack_gguf(archive, restored, expected_sha256=report["sha256"])
    assert restored.read_bytes() == original
    with pytest.raises(FileExistsError):
        entropy.unpack_gguf(archive, restored)
    failure = tmp_path / "bad"
    with pytest.raises(ValueError, match="limit"):
        entropy.unpack_gguf(archive, failure, max_bytes=1)
    with pytest.raises(ValueError, match="SHA-256"):
        entropy.unpack_gguf(archive, failure, expected_sha256="ab" * 32)
    archive.write_bytes(archive.read_bytes() + b"trailing")
    with pytest.raises(ValueError, match="trailing"):
        entropy.unpack_gguf(archive, failure)
    assert not failure.exists()
