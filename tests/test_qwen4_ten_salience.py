"""Check direct PLE projections against the existing packers."""

import numpy as np
import pytest
import torch

from rotquant import trits
from rotquant.pack import pack_indices
from scripts import qwen4_ten_salience as sal


def _rows(bits, n=137):
    rng = np.random.default_rng(11)
    scale = rng.uniform(0.1, 0.75, (n, 1)).astype(np.float16)
    if bits == 1:
        codes = rng.integers(-1, 2, (n, 128), dtype=np.int8)
        raw = trits.pack_trits(torch.from_numpy(codes), torch.from_numpy(scale))
        rows = raw.reshape(n, -1).numpy()
        values = codes
        book = None
    else:
        codes = rng.integers(0, 1 << bits, (n, 128), dtype=np.int64)
        words = pack_indices(torch.from_numpy(codes), bits).data.numpy()
        packed = words.view(np.uint8).reshape(n, -1)
        rows = np.column_stack((packed, scale.view(np.uint8)))
        book = np.linspace(-2, 2, 1 << bits, dtype=np.float32).tolist()
        values = np.asarray(book, dtype=np.float32)[codes]
    return rows, scale.ravel().astype(np.float32), book, values * scale.astype(np.float32)


@pytest.mark.parametrize("bits", [1, 2, 3])
def test_rotated_samples_and_dot_products_match_unpacked_rows(bits):
    rows, scales, book, expected = _rows(bits)
    words, coords = sal._groups(bits, book)
    ids = np.array([136, 0, 42, 111, 42])
    x = sal._sample(rows, scales, ids, bits, words, coords)
    np.testing.assert_array_equal(x, expected[ids])
    direction = np.random.default_rng(9).standard_normal(128).astype(np.float32)
    dots = sal._project(rows, scales, bits, words, coords, direction)
    np.testing.assert_allclose(dots, expected @ direction, atol=5e-6, rtol=2e-6)


@pytest.mark.parametrize("bits", [1, 2, 3])
def test_ranker_uses_only_current_shard_and_keeps_input_immutable(bits):
    rows, scales, book, _ = _rows(bits)
    signs = np.ones(128, dtype=np.int8)
    counts = np.random.default_rng(7).poisson(0.4, (128, len(rows))).astype("<u4")
    counts[12, 3] = 80000
    for array in rows, signs, counts:
        array.flags.writeable = False
    local = sal.scores(12, rows, signs, bits, book, counts[12])
    whole = sal.scores(12, rows, -signs, bits, book, counts.ravel())
    assert local.shape == (len(rows),) and local.dtype == np.float32
    assert local.argmax() == 3 and np.isfinite(local).all()
    np.testing.assert_array_equal(local, whole)
    empty = sal.scores(12, rows, signs, bits, book, np.zeros_like(counts[12]))
    np.testing.assert_array_equal(empty, scales)


def test_ranker_transfers_demand_to_unseen_vectors_with_identical_scale():
    # Two equally sized clusters with an eightfold difference in demand.
    # Half of each cluster is completely unseen during training.
    n = 2048
    rows = np.zeros((2 * n, 34), dtype=np.uint8)
    rows[n:, :-2] = 255
    rows[:, -2:] = np.asarray([0.25], dtype="<f2").view(np.uint8)
    freq = np.zeros(2 * n, dtype="<u4")
    freq[: n // 16] = 1
    freq[n : n + n // 2] = 1
    result = sal.scores(0, rows, np.ones(128, dtype=np.int8), 2, [-2, -1, 1, 2], freq)
    assert result[-1] > result[n - 1]
    assert result[n] > result[-1]


def test_invalid_layout_and_nonfinite_inputs_are_rejected():
    rows, _, book, _ = _rows(2)
    signs = np.ones(128, dtype=np.int8)
    counts = np.zeros(len(rows), dtype="<u4")
    with pytest.raises(ValueError, match="frequency"):
        sal.scores(0, rows, signs, 2, book, counts[:-1])
    with pytest.raises(ValueError, match="codebook"):
        sal.scores(0, rows, signs, 2, [np.inf] * 4, counts)
    with pytest.raises(ValueError, match="signs"):
        sal.scores(0, rows, signs * 0, 2, book, counts)
    with pytest.raises(ValueError, match="packed"):
        sal.scores(0, rows[:, 1:], signs, 2, book, counts)
    rows[1, -2:] = 255
    with pytest.raises(ValueError, match="scale"):
        sal.scores(0, rows, signs, 2, book, counts)
