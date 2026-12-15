"""One 4–8 bit index per eight centered PLE coordinates, with one shared scale per row.

The caller handles centering and packing the scale. Reconstruct the centered
FP32 rows as book[codes].reshape(-1, 128) * scales[:, None].
"""

from __future__ import annotations

import numpy as np

_ROWS = 1024  # A 16 MiB score buffer even for a whole 1.25M-row shard.
_INITIAL_SCALE = {16: 0.63, 32: 0.69, 64: 0.74, 128: 0.78, 256: 0.82}
_WIDTH = 128
_DIM = 8
_GROUPS = _WIDTH // _DIM


def _rows(x):
    x = np.asarray(x)
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != _WIDTH:
        raise ValueError("Expected float32 rows with shape [N, 128]")
    return x


def _rms(x):
    if not np.isfinite(x).all():
        raise ValueError("Expected finite PLE rows")
    return np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float64) / _WIDTH).astype(np.float32)


def _seed(vectors, rng, levels):
    # k-means++ on a bounded pool keeps initialization cheap and deterministic.
    pool = vectors[rng.choice(len(vectors), min(4096, len(vectors)), replace=False)]
    centers = np.empty((levels, _DIM), dtype=np.float32)
    nearest = np.full(len(pool), np.inf, dtype=np.float32)
    index = 0
    for i in range(levels):
        centers[i] = pool[index]
        delta = pool - centers[i]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        cumulative = nearest.cumsum(dtype=np.float64)
        if cumulative[-1] == 0:
            centers[i + 1 :] = centers[np.arange(levels - i - 1) % (i + 1)]
            break
        index = cumulative.searchsorted(cumulative[-1] * rng.random(), side="right")
    return centers


def _encode(x, book, refine):
    # For positive s, minimizing ||v - s*c||^2 is equivalent to maximizing
    # v.c - s*||c||^2/2. Append that bias as a ninth coordinate so BLAS
    # produces final scores directly, without a second pass over the matrix.
    levels = len(book)
    table = np.empty((_DIM + 1, levels), dtype=np.float32)
    table[:_DIM] = book.T
    table[-1] = -0.5 * np.einsum("ij,ij->i", book, book)
    n = min(_ROWS, len(x)) * _GROUPS
    q = np.empty((n, _DIM + 1), dtype=np.float32)
    scores = np.empty((n, levels), dtype=np.float32)
    codes = np.empty((len(x), _GROUPS), dtype=np.uint8)
    scales = np.empty(len(x), dtype=np.float32)
    for start in range(0, len(x), _ROWS):
        sl = slice(start, start + _ROWS)
        block, code, scale = x[sl], codes[sl], scales[sl]
        query = q[: code.size]
        query[:, :_DIM] = block.reshape(-1, _DIM)
        # Start near the projected RMS for a unit-RMS, 8D book at this rate.
        scale[:] = _INITIAL_SCALE[levels] * _rms(block)
        for step in range(1 + int(refine)):
            if step and (scale < 0).any():
                query.reshape(-1, _GROUPS, _DIM + 1)[scale < 0, :, :_DIM] *= -1
            query[:, -1].reshape(-1, _GROUPS)[:] = np.abs(scale[:, None])
            np.matmul(query, table, out=scores[: code.size])
            np.argmax(scores[: code.size], axis=1, out=code.ravel())
            decoded = book[code].reshape(-1, _WIDTH)
            num = np.einsum("ij,ij->i", block, decoded)
            den = np.einsum("ij,ij->i", decoded, decoded)
            scale.fill(0)
            np.divide(num, den, out=scale, where=den > 0)
    return codes, scales


def fit(x, *, levels=256, iterations=10, seed=0):
    """Fit a shared [levels, 8] FP32 codebook with unit RMS on up to 8192 centered rows."""
    x = _rows(x)
    if type(levels) is not int or levels not in _INITIAL_SCALE:
        raise ValueError("Expected 16, 32, 64, 128 or 256 levels")
    if not len(x) or type(iterations) is not int or iterations < 1:
        raise ValueError("Expected training rows and a positive iteration count")
    rng = np.random.default_rng(seed)
    if len(x) > 8192:
        x = x[rng.choice(len(x), 8192, replace=False)]
    rms = _rms(x)
    if not rms.any():
        # Any book reconstructs zero with a zero scale.
        return (2 * ((np.arange(levels)[:, None] >> np.arange(_DIM)) & 1) - 1).astype(np.float32)
    rows = x[rms > 0] / rms[rms > 0, None]
    vectors = rows.reshape(-1, _DIM)
    book = _seed(vectors, rng, levels)
    book /= np.sqrt(np.mean(book * book))
    for _ in range(iterations):
        codes, scales = _encode(rows, book, False)
        indices = codes.ravel().astype(np.intp)
        weight = scales.repeat(_GROUPS)
        # For a fixed code and row scale, the least-squares centroid is
        # sum(s*v)/sum(s^2). Keep unoccupied centers unchanged.
        denom = np.bincount(indices, weights=weight * weight, minlength=levels)
        for j in range(_DIM):
            num = np.bincount(indices, weights=weight * vectors[:, j], minlength=levels)
            np.divide(num, denom, out=book[:, j], where=denom > 0)
        book /= np.sqrt(np.mean(book * book))
    return book


def encode(x, book, *, refine=True):
    """Encode rows to contiguous uint8 [N,16] codes and least-squares FP32 [N] scales.

    Set refine=False to skip the second nearest-neighbor search. Both paths
    always solve the final row scale against the actual selected centroids.
    """
    x = _rows(x)
    book = np.asarray(book)
    if (
        book.dtype != np.float32
        or book.ndim != 2
        or len(book) not in _INITIAL_SCALE
        or book.shape[1] != _DIM
        or not np.isfinite(book).all()
    ):
        raise ValueError(
            "Expected a finite float32 [levels, 8] book with 16 to 256 power-of-two levels"
        )
    if type(refine) is not bool:
        raise ValueError("Expected a boolean refine flag")
    return _encode(x, book, refine)
