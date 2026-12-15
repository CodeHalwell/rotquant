"""Standalone byte accounting, binary coding and sparse PLE integrity."""

import numpy as np
import pytest
import torch

pytest.importorskip("safetensors")

from scripts import qwen4_sparse_ple as ple
from scripts.qwen4_sparse_ple import hybrid, table


@pytest.mark.parametrize("bits", [1, 2, 3])
def test_binary_reconstruction_in_rotated_space(bits):
    book = table._book(bits) if bits != 1 else None
    gen = torch.Generator().manual_seed(113)
    z = torch.randn((32, 128), generator=gen)
    rms = z.square().mean(1, keepdim=True).sqrt()
    if bits == 1:
        packed = table._trits(z, rms)
        codes, scales = table.trits._decode(packed)
        y = codes.float() * scales.float()[:, None]
    else:
        packed = table._scalar(z, rms, bits, book)
        codes = table._unpack_words(packed[:, :-2].contiguous().view(torch.int32).flatten(), bits)
        scales = packed[:, -2:].contiguous().view(torch.float16)
        y = book[codes].reshape(-1, 128) * scales.float()
    encoded = ple._binary(packed.numpy(), bits, book)
    assert encoded.shape == (32, 18)
    signs = np.unpackbits(encoded[:, :16], axis=1, bitorder="little")
    np.testing.assert_array_equal(signs, y.numpy() >= 0)
    np.testing.assert_allclose(
        encoded[:, -2:].copy().view("<f2").ravel(), y.abs().mean(1).numpy(), rtol=5e-4
    )


def test_ranking_and_budget():
    demand = np.array([8, 2, 2, 2], np.float32)
    scales = np.array([1, 1, 1, 4], np.float32)
    np.testing.assert_array_equal(ple._choose(demand, scales, 2, 0), [True, True, False, False])
    np.testing.assert_array_equal(ple._choose(demand, scales, 1, 2), [False, False, False, True])
    with pytest.raises(ValueError):
        ple._choose(demand, scales, 0, 1)
    for share in (0.335, 0.48, 0.65):
        bits = [0, 1, 2, 3] * 32
        plan = ple._quotas(bits, share)
        payload = sum(n * ple.STRIDES[b] + ple.MASK_BYTES for n, b in zip(plan, bits, strict=True))
        assert hybrid.BACKBONE_BYTES + payload + ple.RESERVE <= ple.LIMIT
        assert all(0 < n <= ple.ROWS and n % 4 == 0 for n in plan)
    with pytest.raises(ValueError):
        ple._quotas([0] * ple.PARTS, 1)


@pytest.fixture()
def shard(monkeypatch):
    monkeypatch.setattr(ple, "ROWS", 67)
    monkeypatch.setattr(ple, "PARTS", 2)
    monkeypatch.setattr(ple, "MASK_BYTES", 16)
    mask = ple._pack_mask(np.isin(np.arange(67), [0, 63, 64, 66]))
    assert mask.tolist() == [1] + [0] * 6 + [128, 5] + [0] * 7
    rows = np.ones((4, 18), np.uint8)
    rows[:, -2:] = [0, 60]
    return {
        "rows": rows,
        "mask": mask,
        "signs": np.ones(128, np.int8),
        "fallback": np.zeros(128, np.float32),
    }


@pytest.mark.parametrize(
    "field,idx,bad",
    [
        ("mask", 0, 0),
        ("mask", 15, 255),
        ("fallback", 22, float("nan")),
        ("signs", 25, 0),
        ("rows", (1, 17), 0),
        ("rows", (1, 17), 124),
        ("rows", (1, 17), 128),
    ],
)
def test_invalid_data(shard, field, idx, bad):
    ple._check_shard(shard, 4, 0)
    shard[field][idx] = bad
    with pytest.raises(ValueError):
        ple._check_shard(shard, 4, 0)


def test_seal_verifies_all_bytes_and_fails_closed(shard, tmp_path, monkeypatch):
    folder = tmp_path / "ngram"
    folder.mkdir()
    parts = []
    for i in range(2):
        path = folder / "new"
        ple.save_file(shard, path)
        pin = ple._digest(path)
        parts.append({"part": i, "sha256": pin, "bytes": path.stat().st_size, "kept": 4})
        path = path.rename(folder / f"{i:03d}-{pin}.safetensors")
    manifest = hybrid._encode({"config": {"layout": ple._layout([0, 0])}, "parts": parts})
    (folder / hybrid.MANIFEST).write_bytes(manifest)
    binding = hybrid._sha(manifest)
    size = sum(p.stat().st_size for p in folder.iterdir())
    body = tmp_path / hybrid.GGUF
    body.write_bytes(b"test")
    checked = []
    monkeypatch.setattr(hybrid, "_backbone", lambda *args: checked.append(args))
    monkeypatch.setattr(hybrid, "BACKBONE_BYTES", body.stat().st_size)

    def seal():
        raw = ple._package(ple._digest(body), binding, size)
        (tmp_path / hybrid.MANIFEST).write_bytes(raw)
        return hybrid._sha(raw)

    pin = seal()
    env = hybrid.verify(tmp_path, pin)
    assert checked == [(body, ple._digest(body), binding)]
    assert env["RQ4_NGRAM_SHA256"] == binding
    assert env["RQ4_SPARSE_PLE"] == "1"
    lib = tmp_path / "libllama.dylib"
    lib.write_bytes(b"old")
    with pytest.raises(ValueError, match="Rebuild"):
        hybrid.check_runtime(tmp_path / "score", env)
    lib.write_bytes(ple.LAYOUT.encode())
    hybrid.check_runtime(tmp_path / "score", env)
    lib.unlink()
    with pytest.raises(ValueError, match="checksum"):
        hybrid.verify(tmp_path, "0" * 64)
    with monkeypatch.context() as m:
        m.setattr(ple, "LIMIT", size + body.stat().st_size)
        with pytest.raises(ValueError, match="size"):
            hybrid.verify(tmp_path, seal())
    assert seal() == pin
    extra = folder / "unused"
    extra.touch()
    with pytest.raises(ValueError, match="contents"):
        hybrid.verify(tmp_path, pin)
    extra.unlink()
    path.write_bytes(path.read_bytes()[:-1] + b"\x9a")
    with pytest.raises(ValueError, match="shard"):
        hybrid.verify(tmp_path, pin)


def test_v2_layout_and_compatibility(tmp_path):
    assert ple._layout([0] * 128)["format"] == ple.LAYOUT
    assert ple._layout([0] * 128, amplitude=0.1)["cold_bits"] == 0
    assert ple._layout([0] * 128, 2)["format"] == ple.LAYOUT_V2
    for invalid in (float("nan"), True, -1, "0.1", 1.1):
        with pytest.raises(ValueError):
            ple._layout([0] * 128, 2, invalid)
    with pytest.raises(ValueError):
        ple._layout([0] * 128, 1, 0.1)
    lib = tmp_path / "libllama.dylib"
    lib.write_bytes(ple.LAYOUT.encode())
    env = {"RQ4_SPARSE_PLE": "2"}
    with pytest.raises(ValueError, match="Rebuild"):
        hybrid.check_runtime(tmp_path / "score", env)
    lib.write_bytes(ple.LAYOUT_V2.encode())
    hybrid.check_runtime(tmp_path / "score", env)


def test_projection_codes_are_only_for_missing_rows(shard):
    shard["fallback"] = np.zeros((4, 128), np.float32)
    codes = np.zeros(17, np.uint8)
    shard["cold_codes"] = codes
    codes[0] = 0b11111000
    codes[16] = 0b00001100
    ple._check_shard(shard, 4, 0, 2)
    for extra in (0b00010000, 0b00000001, 0b01000000):
        codes[16] = extra
        with pytest.raises(ValueError, match="cold codes"):
            ple._check_shard(shard, 4, 0, 2)
    with pytest.raises(ValueError):
        ple._check_shard(shard, 4, 0)
