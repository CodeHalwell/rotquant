"""Reference streams, bounded decoding and bit-exact QAT after staging."""

import hashlib
import shutil

import numpy as np
import pytest
import torch

from rotquant import dfloat11 as df
from rotquant import qwen4_qat as qat
from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_df11_cache as cache

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="C++17 compiler required")


def test_author_stream_digest():
    # LeanModels/DFloat11 4577338, dahuffman 0.4.2, 8 bytes x 512 threads.
    # Concatenation order is LUTs, exponents, sign/mantissa, offsets, gaps.
    i = np.arange(100003, dtype=np.uint32)
    raw = (
        ((((i * 53) % 255) << 8 & 0x8000) | ((112 + i % 7) << 7) | ((11 * i) & 127))
        .astype("<u2")
        .tobytes()
    )
    frame = df.pack(raw)
    payload = frame[df.HEAD.size : -df.DIGEST]
    assert (
        hashlib.sha256(payload).hexdigest()
        == "95cdf369f9f58b327e4afb6ee90eab1702c66621b3d0f4205122ffd58eda6dad"
    )
    assert df.unpack(frame) == raw


@pytest.mark.parametrize("n", [1, 1023, 32767, 32768, 32769, 65539, 131071])
def test_lanes_and_last_byte(n):
    rnd = np.random.default_rng(n)
    for samples in [np.zeros(n, "<u2"), rnd.normal(size=n).astype("<f4").view("<u2")[1::2]]:
        raw = samples.tobytes()
        frame = df.pack(raw)
        assert df.unpack(frame) == raw
        if n > 32768:
            assert len(frame) < len(raw) * 0.73


def test_every_bf16_bit_pattern_literal_fallback():
    raw = np.arange(65536, dtype="<u2").tobytes()
    frame = df.pack(raw)
    assert df.HEAD.unpack_from(frame)[3] == 0
    assert df.unpack(frame) == raw
    for bad in (b"", b"\0", b"\0" * (df.MAX_BYTES + 2)):
        with pytest.raises(ValueError):
            df.pack(bad)


def test_resume_rechecks_archive_after_releasing_raw_range(tmp_path):
    raw = bytes(128)
    spec = {
        "shape": [64],
        "dtype": "BF16",
        "start": 8,
        "stop": 8 + len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    src, dest = tmp_path / "stage", tmp_path / "saved.rqdf"
    src.write_bytes(raw)
    size = cache.convert(src, dest, spec)
    src.unlink()
    assert cache.convert(src, dest, spec) == size
    with pytest.raises(ValueError, match="pinned BF16"):
        cache.convert(src, dest, {**spec, "sha256": "0" * 64})
    dest.write_bytes(dest.read_bytes()[:-1])
    with pytest.raises(ValueError):
        cache.convert(src, dest, spec)


def test_corruption_is_detected_even_if_outer_digest_is_recomputed():
    raw = np.random.default_rng(42).normal(size=200000).astype("<f4").view("<u2")[1::2].tobytes()
    frame = df.pack(raw)
    _, n, size, tables, _ = df.HEAD.unpack_from(frame)
    start = df.HEAD.size + 256 * (tables + 1)
    offsets = start + size + n
    for index in (0, 10, start, start + size, offsets, offsets + 4 * ((size + 4095) // 4096 + 1)):
        data = bytearray(frame[: -df.DIGEST])
        data[index] ^= 0x80
        with pytest.raises(ValueError):
            df.unpack(bytes(data) + hashlib.sha256(data).digest())
    for bad in (frame[:-1], frame + bytes(1), b""):
        with pytest.raises(ValueError):
            df.unpack(bad)


def test_direct_and_df11_produce_identical_quantised_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(df, "MAX_BYTES", 4096)
    gen = torch.Generator().manual_seed(1105)
    other = tmp_path / "compressed"
    other.mkdir()

    def bank(shape, name):
        orig = torch.randn(*shape, generator=gen).bfloat16()
        raw = orig.view(torch.uint16).numpy().tobytes()
        spec = {
            "shape": shape,
            "dtype": "BF16",
            "start": 0,
            "stop": len(raw),
            "shard": name,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        src = prep._file(tmp_path, spec)
        src.write_bytes(raw)
        dst = prep._file(other, spec).with_suffix(".rqdf")
        assert cache.convert(src, dst, spec) < len(raw)
        assert cache.convert(src, dst, spec) == dst.stat().st_size
        recovered = prep.tensor(other, spec)
        assert torch.equal(orig.view(torch.int16), recovered.view(torch.int16))
        with pytest.raises(ValueError, match="pinned BF16"):
            prep.tensor(other, {**spec, "sha256": "0" * 64}, verify=False)
        dst.write_bytes(dst.read_bytes() + b"!")
        with pytest.raises(ValueError, match="Trailing"):
            prep.tensor(other, spec)
        return orig, recovered

    gate = bank((2, 128, 64), "gate")
    down = bank((2, 64, 64), "down")
    x = torch.randn(2, 12, 64, generator=gen)
    for learn in (False, True):
        runs = [
            qat.fit_pair(g, d, x, steps=2, seed=7, group_size=16, learn_rotation=learn)
            for g, d in zip(gate, down, strict=True)
        ]
        assert runs[0] == runs[1]
