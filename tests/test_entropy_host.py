"""Compare native and portable Huffman pages, including damaged streams."""

import numpy as np
import pytest
import torch

from rotquant import entropy_pages as codec
from rotquant.entropy_linear import _indices, _words
from rotquant.pack import PackedTensor, pack_indices


def _require_host():
    if codec._compile_host() is None:
        pytest.skip("requires a POSIX C++17 compiler")


def _arrays(encoded):
    return tuple(encoded[k].numpy() for k in ("payload", "offsets", "table"))


@pytest.mark.parametrize("bits", range(1, 9))
def test_host_scalar_conversion_matches_portable_and_checkpoint_words(bits, monkeypatch):
    _require_host()
    rng = np.random.default_rng(109)
    # Cover all byte and word endings, including rows with skipped tail columns.
    for n in (*range(32), 4097):
        src = rng.integers(0, 1 << bits, (3, n + 2), dtype=np.uint8)[:, :n]
        expected = pack_indices(torch.from_numpy(src), bits)
        storage = torch.empty(expected.data.numel() * 2, dtype=torch.int32)
        storage[::2] = expected.data
        view = PackedTensor(storage[::2], expected.shape, bits, src.size)
        for disable in ("0", "1"):
            monkeypatch.setenv("ROTQUANT_DISABLE_HUFFMAN_CPP", disable)
            packed = _words(src, bits, src.shape)
            assert torch.equal(packed.data, expected.data)
            np.testing.assert_array_equal(_indices(view), src.ravel(), strict=True)


@pytest.mark.parametrize("native", [True, False])
def test_scalar_conversion_checks_word_padding_and_large_stripes(native, monkeypatch):
    if native:
        _require_host()
    monkeypatch.setenv("ROTQUANT_DISABLE_HUFFMAN_CPP", "0" if native else "1")
    src = np.random.default_rng(715).integers(32, size=(1 << 20) + 5, dtype=np.uint8)
    packed = _words(src, 5, src.shape)
    np.testing.assert_array_equal(_indices(packed), src, strict=True)
    packed.data[-1] |= 1 << 30
    with pytest.raises(ValueError, match="word padding"):
        _indices(packed)


def test_native_conversion_requires_exact_buffer_size(monkeypatch):
    _require_host()
    monkeypatch.delenv("ROTQUANT_DISABLE_HUFFMAN_CPP", raising=False)
    src = np.zeros(32, dtype=np.uint8)
    with pytest.raises(ValueError, match="size"):
        codec.convert_scalar(src, np.empty(15, dtype=np.uint8), 4, pack=True)
    with pytest.raises(ValueError, match="layout"):
        codec.convert_scalar(src[::2], np.empty(8, dtype=np.uint8), 4, pack=True)
    with pytest.raises(ValueError, match="layout"):
        codec.convert_scalar(src, src[:16], 4, pack=True)


@pytest.mark.parametrize("trits", [False, True])
@pytest.mark.parametrize("constant", [False, True])
def test_codec_interoperability(trits, constant, monkeypatch):
    _require_host()
    width = 27 if trits else 128
    rng = np.random.default_rng(20)
    # Different group strides and many superblocks with incomplete final pages.
    src = rng.integers(0, 256, size=(145, 17, width * 2), dtype=np.uint8)[:, :, ::2]
    src[: 145 if constant else 93] = 0
    monkeypatch.setenv("ROTQUANT_DISABLE_HUFFMAN_CPP", "1")
    slow = _arrays(codec.encode(src, trits))
    monkeypatch.delenv("ROTQUANT_DISABLE_HUFFMAN_CPP")
    fast = _arrays(codec.encode(src, trits))
    for a, b in zip(slow, fast, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
    # Use a strided payload in case the underlying storage is a slice.
    raw = np.empty(fast[0].size * 2, dtype=np.uint8)
    raw[::2] = slow[0]
    np.testing.assert_array_equal(codec.decode(raw[::2], *slow[1:], 145, 17, trits), src)
    monkeypatch.setenv("ROTQUANT_DISABLE_HUFFMAN_CPP", "1")
    np.testing.assert_array_equal(codec.decode(*fast, 145, 17, trits), src)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("damage", ["offset", "prefix", "padding", "truncated", "extra", "dtype"])
def test_codec_rejects_damage(native, damage, monkeypatch):
    if native:
        _require_host()
    monkeypatch.setenv("ROTQUANT_DISABLE_HUFFMAN_CPP", "0" if native else "1")
    trits = damage != "truncated"
    src = (
        np.zeros((1, 1, 27), dtype=np.uint8)
        if trits
        else np.arange(128, dtype=np.uint8).reshape(1, 1, 128)
    )
    data, offsets, table = _arrays(codec.encode(src, trits))
    match = None
    if damage == "offset":
        offsets[1] = -1
    elif damage == "prefix":
        table[0] = -1
    elif damage == "padding":
        data[-1] |= 1
        match = "padding"
    elif damage == "extra":
        data = np.pad(data, (0, 1))
        offsets[-1] += 1
        match = "padding"
    elif damage == "dtype":
        data = data.astype(np.int32)
    else:
        data = data[:-7]
        offsets[-1] -= 7
        match = "truncated"
    with pytest.raises(ValueError, match=match):
        codec.decode(data, offsets, table, 1, 1, trits)


def test_missing_compiler_uses_reference(monkeypatch, tmp_path):
    monkeypatch.setenv("CXX", str(tmp_path / "does-not-exist"))
    monkeypatch.delenv("ROTQUANT_DISABLE_HUFFMAN_CPP", raising=False)
    codec._compile_host.cache_clear()
    try:
        assert codec._host() is None
        src = np.zeros((1, 1, 27), dtype=np.uint8)
        encoded = codec.encode(src, True)
        np.testing.assert_array_equal(codec.decode(*_arrays(encoded), 1, 1, True), src)
    finally:
        codec._compile_host.cache_clear()
