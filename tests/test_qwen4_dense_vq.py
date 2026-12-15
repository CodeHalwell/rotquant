"""CPU checks of the learned 8D PLE codes and shared least-squares scales."""

import numpy as np
import pytest

from scripts import qwen4_dense_vq as vq


def _centered(n):
    x = np.random.default_rng(269).standard_normal((n, 128), dtype=np.float32)
    x -= x.mean(axis=1, keepdims=True)
    return x


def test_fit_deterministic_unit_rms_and_generalizes():
    x = _centered(3072)
    x.flags.writeable = False
    book = vq.fit(x[:2048])
    assert book.shape == (256, 8) and book.dtype == np.float32
    assert book.flags.c_contiguous and np.mean(book**2) == pytest.approx(1, abs=2e-6)
    np.testing.assert_array_equal(vq.fit(x[:2048]), book)
    held = x[2048:]
    codes, scales = vq.encode(held, book)
    predicted = book[codes].reshape(-1, 128) * scales[:, None]
    sign = np.sign(held) * np.abs(held).mean(axis=1, keepdims=True)
    assert np.mean((predicted - held) ** 2) < np.mean((sign - held) ** 2)


@pytest.mark.parametrize("levels", [16, 32, 64, 128, 256])
def test_mixed_rate_books_infer_size_and_codes_fit_the_bit_budget(levels):
    x = _centered(512)
    book = vq.fit(x, levels=levels, iterations=3)
    assert book.shape == (levels, 8)
    assert np.mean(book**2) == pytest.approx(1, abs=2e-6)
    codes, scales = vq.encode(x, book, refine=False)
    assert codes.max() == levels - 1
    decoded = book[codes].reshape(-1, 128)
    expected = (x * decoded).sum(1) / (decoded**2).sum(1)
    np.testing.assert_allclose(scales, expected, rtol=1e-6)
    assert vq.fit(np.zeros_like(x), levels=levels).shape == book.shape
    if levels == 256:
        np.testing.assert_array_equal(book, vq.fit(x, iterations=3))


@pytest.mark.parametrize("levels", [8, 17, 255, 257, 512])
def test_rejects_unsupported_book_sizes(levels):
    x = _centered(4)
    with pytest.raises(ValueError, match="levels"):
        vq.fit(x, levels=levels)
    with pytest.raises(ValueError, match="levels"):
        vq.encode(x, np.zeros((levels, 8), np.float32))


@pytest.mark.parametrize("refine", [True, False])
def test_codes_match_explicit_search_and_scales_match_least_squares(refine):
    x = _centered(5) * np.array([[0.001], [0.01], [1], [2], [100]], dtype=np.float32)
    book = vq.fit(_centered(512), iterations=3)
    codes, scales = vq.encode(x, book, refine=refine)
    assert codes.shape == (5, 16) and codes.flags.c_contiguous and codes.dtype == np.uint8
    assert scales.shape == (5,) and scales.flags.c_contiguous and scales.dtype == np.float32
    # Independent dense FP64 distances on a few rows, with no augmented GEMM.
    for i, row in enumerate(x.astype(np.float64)):
        scale = 0.82 * np.sqrt(np.mean(row**2))
        for _ in range(1 + int(refine)):
            error = row.reshape(-1, 1, 8) - scale * book.astype(np.float64)
            expected = np.argmin((error**2).sum(axis=2), axis=1)
            vector = book[expected].ravel().astype(np.float64)
            scale = np.dot(row, vector) / np.dot(vector, vector)
        np.testing.assert_array_equal(codes[i], expected)
        assert scales[i] == pytest.approx(scale, rel=1e-6)


def test_batch_tail_noncontiguous_and_no_distortion_regression():
    data = _centered(2 * vq._ROWS + 14)[::2]
    book = vq.fit(data, iterations=3)
    book.flags.writeable = False
    codes, scales = vq.encode(data, book)
    tail, tail_scales = vq.encode(data[-7:], book)
    np.testing.assert_array_equal(codes[-7:], tail)
    np.testing.assert_allclose(scales[-7:], tail_scales)
    single, initial = vq.encode(data, book, refine=False)
    improved = book[codes].reshape(-1, 128) * scales[:, None]
    baseline = book[single].reshape(-1, 128) * initial[:, None]
    assert np.all(((improved - data) ** 2).mean(1) <= ((baseline - data) ** 2).mean(1) + 1e-6)


def test_degenerate_rows_zero_scale_and_last_code():
    rows = np.zeros((2, 128), dtype=np.float32)
    book = vq.fit(rows)
    assert np.isfinite(book).all()
    assert np.all(vq.encode(rows, book)[1] == 0)
    assert np.all(vq.encode(rows, np.zeros_like(book))[1] == 0)
    assert vq.encode(rows[:0], book)[0].shape == (0, 16)
    book = np.full_like(book, -1)
    book[-1] = 1
    rows[1] = 0.125
    codes, scales = vq.encode(rows, book)
    np.testing.assert_array_equal(codes[1], np.full(16, 255))
    np.testing.assert_array_equal(scales, [0, 0.125])
    one = vq.fit(rows, iterations=2)
    assert np.isfinite(one).all() and np.mean(one**2) == pytest.approx(1)


def test_invalid_training_or_codebook_rejected():
    x = _centered(4)
    book = np.zeros((256, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="training"):
        vq.fit(x[:0])
    with pytest.raises(ValueError, match="iteration"):
        vq.fit(x, iterations=0)
    with pytest.raises(ValueError, match="128"):
        vq.encode(x[:, :-1], book)
    with pytest.raises(ValueError, match="book"):
        vq.encode(x, book[:-1])
    x[0, 3] = np.inf
    with pytest.raises(ValueError, match="finite"):
        vq.fit(x)
    with pytest.raises(ValueError, match="finite"):
        vq.encode(x, book)
