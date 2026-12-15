"""Integrity and accounting checks for sealed vector PLE tables."""

import numpy as np
import pytest
from safetensors.numpy import load_file

from scripts import qwen4_dense17 as d
from scripts.qwen4_dense17 import hybrid


def test_total_bytes():
    assert d.ROWS * d.PARTS == 160_003_584
    for width in (16, 17):
        size = (
            hybrid.BACKBONE_BYTES + 2_000_000 + d.PARTS * d.ROWS * width + d.hot_quota(width) * 76
        )
        assert d.LIMIT - 76 < size <= d.LIMIT
    for bits in range(4, 8):
        high = d.mixed_quota(bits)
        low = d.PARTS * d.ROWS - high
        size = (
            hybrid.BACKBONE_BYTES
            + d.MASK_BYTES * d.PARTS
            + 1_100_000
            + high * 33
            + low * (2 * bits + 1)
        )
        assert d.LIMIT - (32 - 2 * bits) < size <= d.LIMIT


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "ROWS", 128)
    monkeypatch.setattr(d, "PARTS", 2)
    monkeypatch.setattr(d, "MASK_BYTES", 16)
    folder = tmp_path / "ngram"
    folder.mkdir()
    recipe = {"method": "sign", "gain": 1.0, "row_bytes": 17, "center": True}
    raw = np.arange(128 * 72, dtype=np.uint8).reshape(-1, 72)
    raw.reshape(-1, 18)[:, :2] = [0, 28]
    parts = [
        d._pack_part(folder, i, raw, np.array([1, 37, 127], dtype="<u4"), recipe, None)
        for i in range(2)
    ]
    index = hybrid._encode({"config": {"layout": d._layout(17)}, "parts": parts})
    (folder / hybrid.MANIFEST).write_bytes(index)
    body = tmp_path / hybrid.GGUF
    body.write_bytes(b"fixture")
    monkeypatch.setattr(hybrid, "BACKBONE_BYTES", body.stat().st_size)

    def check(path, digest, binding):
        assert path == body and digest == d.prior._digest(body)
        assert binding == hybrid._sha(index)

    monkeypatch.setattr(hybrid, "_backbone", check)

    def seal():
        data = d._manifest(
            d.prior._digest(body),
            hybrid._sha(index),
            sum(p.stat().st_size for p in folder.iterdir()),
        )
        (tmp_path / hybrid.MANIFEST).write_bytes(data)
        return hybrid._sha(data)

    return tmp_path, seal


def test_verify_and_runtime_guard(model, monkeypatch):
    root, seal = model
    pin = seal()
    env = hybrid.verify(root, pin)
    assert env["RQ4_DENSE17"] == "1"
    assert env["RQ4_NGRAM_DIR"] == str((root / "ngram").resolve())
    with pytest.raises(ValueError, match="checksum"):
        hybrid.verify(root, "a" * 64)
    # Freeze the decimal width of the budget before measuring a one-byte overrun.
    monkeypatch.setattr(d, "LIMIT", 99999)
    seal()
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    assert 10001 <= size <= 99999
    monkeypatch.setattr(d, "LIMIT", size - 1)
    with pytest.raises(ValueError, match="size"):
        hybrid.verify(root, seal())
    lib = root / "libllama.dylib"
    lib.write_bytes(d.LAYOUT.encode())
    hybrid.check_runtime(root / "score", env)
    with pytest.raises(ValueError, match="Rebuild"):
        hybrid.check_runtime(root / "score", {"RQ4_DENSE17": "mixed"})
    lib.write_bytes(d.MIXED.encode())
    hybrid.check_runtime(root / "score", {"RQ4_DENSE17": "mixed"})


@pytest.mark.parametrize("change", ["extra", "bytes", "index"])
def test_tamper(model, change):
    root, seal = model
    pin = seal()
    folder = root / "ngram"
    shard = next(folder.glob("000-*"))
    if change == "extra":
        (folder / "x").touch()
    elif change == "bytes":
        shard.write_bytes(shard.read_bytes()[:-1] + b"X")
    else:
        (folder / hybrid.MANIFEST).write_text("{}")
    with pytest.raises(ValueError):
        hybrid.verify(root, pin)


def test_iq4_override_integrity(model):
    root, _ = model
    part = load_file(next((root / "ngram").glob("000-*")))
    part["hot"][0, 0] = 37
    with pytest.raises(ValueError, match="IDs"):
        d._check(part, 17, 3)
    part["hot"][0, 0] = 1
    part["hot"][0, 5] = 0xFF
    with pytest.raises(ValueError, match="IQ4_NL"):
        d._check(part, 17, 3)
    part["hot"][0, 5] = 0
    part["lut"][3, 4] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        d._check(part, 17, 3)


def test_mixed_file_and_mask(model, monkeypatch):
    root, _ = model
    monkeypatch.setattr(d, "SAMPLE_STRIDE", 2)
    raw = np.arange(128 * 72, dtype=np.uint8).reshape(-1, 72)
    raw.reshape(-1, 18)[:, :2] = [0, 28]
    ids = np.array([0, 63, 64, 73, 127], dtype="<u4")
    entry = d._pack_mixed(root, 0, raw, ids, {"cold_bits": 5, "gain": 1.0})
    data = load_file(root / f"000-{entry['sha256']}.safetensors")
    np.testing.assert_array_equal(
        np.flatnonzero(np.unpackbits(data["mask"], bitorder="little")), ids
    )
    d._check_mixed(data, 5, 5)
    data["mask"][0] = 0
    with pytest.raises(ValueError, match="mask"):
        d._check_mixed(data, 5, 5)
