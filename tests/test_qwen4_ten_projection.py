"""Independent decoded-space checks for the two-bit PLE fallback."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rotquant import trits
from rotquant.pack import pack_indices
from rotquant.rotate import fwht
from scripts import qwen4_ten_projection as proj


def test_read_raw_bf16_preserves_sign_and_layout():
    expected = np.array([[1.0, -0.75, 0.125], [2.0, 0.0, -8.0]], dtype="<f4")
    packed = (expected.view("<u4") >> 16).astype("<u2")
    tensor = SimpleNamespace(
        tensor_type=SimpleNamespace(name="BF16"), shape=[3, 2], data=packed.view(np.uint8)
    )
    by_name = {"blk.1.ple_key.weight": tensor}
    np.testing.assert_array_equal(proj._weight(by_name, "key", (2, 3), "BF16"), expected)
    with pytest.raises(ValueError, match="BF16"):
        proj._weight(by_name, "key", (3, 2), "BF16")


def test_each_head_normalizes_value_and_weighted_key_separately(monkeypatch):
    rng = np.random.default_rng(1)
    value = rng.normal(size=(4, 2048))
    key = rng.normal(size=(3, 2048))
    gamma = np.array([0.1, -2.0, 0.0])
    tensors = {"value": value, "key": key, "norm_key": gamma}
    monkeypatch.setattr(proj, "_reader", lambda _: SimpleNamespace(tensors=[]))
    monkeypatch.setattr(proj, "_weight", lambda _, name, shape, kind: tensors[name])
    result = proj.metrics("fake.gguf")
    assert result.shape == (16, 128, 128)
    for h in range(16):
        sl = slice(h * 128, h * 128 + 128)
        k = key[:, sl] * gamma[:, None]
        v = value[:, sl]
        ref = 0.5 * (v.T @ v / (v**2).sum() + k.T @ k / (k**2).sum())
        np.testing.assert_allclose(result[h], ref, atol=1e-13)
    with pytest.raises(ValueError, match="energy"):
        proj._normalized_gram(np.zeros((3, 128)))


def _fixture(bits, n=515):
    rng = np.random.default_rng(12)
    scale = rng.uniform(0.1, 0.8, (n, 1)).astype("<f2")
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), 128)
    if bits == 1:
        values = rng.integers(-1, 2, (n, 128), dtype=np.int8)
        raw = trits.pack_trits(torch.from_numpy(values), torch.from_numpy(scale))
        rows = raw.reshape(n, 28).numpy()
        book = None
    else:
        indices = rng.integers(0, 1 << bits, (n, 128), dtype=np.int64)
        words = pack_indices(torch.from_numpy(indices), bits).data.numpy()
        rows = np.column_stack((words.view(np.uint8).reshape(n, -1), scale.view(np.uint8)))
        book = np.linspace(-1.5, 1.5, 1 << bits, dtype=np.float32)
        values = book[indices]
    decoded = fwht(torch.from_numpy(values * scale.astype(np.float32))).numpy() * signs
    selected = rng.random(n) < 0.2
    return rows, signs, book, decoded, selected


def _unpack(codes):
    return ((codes[:, None] >> np.array([0, 2, 4, 6])) & 3).ravel()


@pytest.mark.parametrize("bits", [1, 2, 3])
def test_two_bits_match_full_decoded_space_principal_components(bits):
    rows, signs, book, decoded, selected = _fixture(bits)
    metric = np.diag([60.0, 25.0] + [1.0] * 126)
    codes, fallback = proj.encode(0, metric, rows, signs, bits, book, selected)
    assert codes.shape == ((len(rows) + 3) // 4,) and codes.dtype == np.uint8
    assert fallback.shape == (4, 128) and fallback.dtype == np.float32
    unpacked = _unpack(codes)
    assert unpacked[len(rows) :].sum() == 0
    assert unpacked[: len(rows)][selected].sum() == 0

    # SVD of weighted, fully decoded cold rows is independent of the packed
    # dot-product path. Eigenvector signs can differ, so compare reconstructions.
    x = decoded[~selected].astype(np.float64)
    mu = x.mean(0)
    root = np.sqrt(np.diag(metric))
    centered = (x - mu) * root
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vh[:2].T
    approx = np.empty_like(coords)
    for j, col in enumerate(coords.T):
        split = 0.0
        for _ in range(12):
            hi = col > split
            lo_val, hi_val = col[~hi].mean(), col[hi].mean()
            split = (lo_val + hi_val) / 2
        approx[:, j] = np.where(col > split, hi_val, lo_val)
    expected = mu + (approx @ vh[:2]) / root
    actual = fallback[unpacked[: len(rows)][~selected]]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-6)

    rows[selected] = rows[0]
    other_codes, other_fallback = proj.encode(0, metric, rows, signs, bits, book, selected)
    np.testing.assert_array_equal(codes, other_codes)
    np.testing.assert_array_equal(fallback, other_fallback)


def test_constant_rows_and_all_selected_are_safe():
    rows, signs, book, decoded, mask = _fixture(2, 17)
    rows[:] = rows[0]
    metric = np.diag([1.0] + [0.0] * 127)
    codes, fallback = proj.encode(2, metric, rows, signs, 2, book, mask)
    assert not codes.any()
    np.testing.assert_allclose(fallback, np.tile(decoded[0], (4, 1)), atol=1e-6)
    codes, fallback = proj.encode(2, metric, rows, signs, 2, book, np.ones_like(mask))
    assert not codes.any() and not fallback.any()


def test_rejects_bad_metrics_and_masks():
    rows, signs, book, _, mask = _fixture(3, 7)
    with pytest.raises(ValueError, match="metric"):
        proj.encode(1, -np.eye(128), rows, signs, 3, book, mask)
    with pytest.raises(ValueError, match="boolean"):
        proj.encode(1, np.eye(128), rows, signs, 3, book, mask.astype(np.uint8))
    with pytest.raises(ValueError, match="signs"):
        proj.encode(1, np.eye(128), rows, signs * 0, 3, book, mask)
    rows[0, -2:] = 255
    with pytest.raises(ValueError, match="scales"):
        proj.encode(1, np.eye(128), rows, signs, 3, book, mask)
