"""Regression checks for the finite E8-root-plus-axes encoder."""

import numpy as np
import pytest

from scripts.qwen4_dense_e8 import book, encode


def test_codebook_layout():
    b = book()
    assert b.shape == (256, 8) and b.dtype == np.float32
    assert len(np.unique(b, axis=0)) == 256
    np.testing.assert_allclose((b**2).sum(axis=1), 8, rtol=1e-7)
    np.testing.assert_array_equal(np.count_nonzero(b[:112], axis=1), 2)
    assert set(np.unique(b[:112])) == {-2, 0, 2}
    np.testing.assert_array_equal(abs(b[112:240]), 1)
    np.testing.assert_array_equal((b[112:240] < 0).sum(axis=1) % 2, 0)
    np.testing.assert_allclose(b[240::2], np.eye(8) * np.sqrt(8))
    np.testing.assert_array_equal(b[241::2], -b[240::2])
    # Pin index order, including sign-mask bit order, for the on-disk rows.
    np.testing.assert_array_equal(b[1], [-2, 2, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(b[109], [0, 0, 0, 0, 0, 0, -2, 2])
    np.testing.assert_array_equal(b[113], [-1, 1, 1, 1, 1, 1, 1, -1])


def test_every_code_round_trips_with_shared_scale():
    b = book()
    scales = np.linspace(0.125, 2, 16, dtype=np.float32)
    x = b.reshape(16, 128) * scales[:, None]
    codes, fitted = encode(x)
    assert codes.shape == (16, 16) and codes.dtype == np.uint8
    assert fitted.shape == (16,) and fitted.dtype == np.float32
    np.testing.assert_array_equal(codes.ravel(), np.arange(256))
    np.testing.assert_allclose(fitted, scales, rtol=1e-7)


def test_matches_brute_force_and_least_squares_for_noncontiguous_rows():
    rng = np.random.default_rng(44)
    x = rng.standard_normal((173, 256), dtype=np.float32)[:, ::2]
    x.setflags(write=False)
    codes, scales = encode(x)
    b = book().astype(np.float64)
    scores = x.reshape(-1, 8).astype(np.float64) @ b.T
    np.testing.assert_array_equal(codes.ravel(), scores.argmax(axis=1))
    y = b[codes].reshape(x.shape)
    expected = (x * y).sum(axis=1) / (y * y).sum(axis=1)
    np.testing.assert_allclose(scales, expected, rtol=1e-7)


def test_odd_sign_parity_and_tied_candidates():
    groups = np.array(
        [
            [-1, 1, 1, 1, 1, 1, 0.25, 1],
            [-1, 1, 1, 1, 1, 1, 1, 1],
            [-1, 1, -1, 1, -1, -1, -1, 0],
            [0, 1, 0, -1, 0, 1, 0, 1],
        ],
        dtype=np.float32,
    )
    x = np.tile(groups, (4, 1)).reshape(1, 128)
    codes, _ = encode(x)
    b = book().astype(np.float64)
    np.testing.assert_array_equal(b[codes[0, 0]], [-1, 1, 1, 1, 1, 1, -1, 1])
    # Multiple roots can be equally close. Compare the achieved objective.
    scores = groups @ b.T
    np.testing.assert_array_equal(scores[np.arange(4), codes[0, :4]], scores.max(axis=1))


def test_zero_and_tail_rows_across_block_boundary():
    x = np.zeros((2049, 128), dtype=np.float32)
    x[-1] = -3
    codes, scales = encode(x)
    np.testing.assert_array_equal(codes[:-1], 0)
    np.testing.assert_array_equal(scales[:-1], 0)
    np.testing.assert_array_equal(codes[-1], 239)
    assert scales[-1] == 3
    empty_codes, empty_scales = encode(x[:0])
    assert empty_codes.shape == (0, 16) and empty_scales.shape == (0,)


@pytest.mark.parametrize("shape", [(128,), (16, 8), (0, 129), (3, 128, 1)])
def test_malformed_shape(shape):
    with pytest.raises(ValueError, match="128"):
        encode(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_rows(bad):
    x = np.zeros((2, 128), dtype=np.float32)
    x[-1, -1] = bad
    with pytest.raises(ValueError, match="finite"):
        encode(x)
