"""Encode a centered 128D PLE row as sixteen E8 indices and one shared scale.

All 256 vectors have squared norm eight. The nearest neighbor in each group
therefore maximizes the dot product, independently of the positive row scale.
The caller handles centering and the storage precision of the fitted scale.
"""

from __future__ import annotations

from itertools import combinations
from math import sqrt

import numpy as np

_AXIS = np.float32(sqrt(8))
_PAIRS = tuple(combinations(range(8), 2))


def _tables():
    # Bit j of the sign mask is one for a negative j-th coordinate.
    mask = np.arange(256)
    bits = ((mask[:, None] >> np.arange(8)) & 1).astype(np.uint8)
    odd = bits.sum(axis=1, dtype=np.uint8) & 1
    pairs = np.zeros((8, 8, 256), dtype=np.uint8)
    for p, (i, j) in enumerate(_PAIRS):
        pairs[i, j] = pairs[j, i] = 4 * p + bits[:, i] + 2 * bits[:, j]
    # An odd number of negatives requires reversing the least costly sign.
    corrected = mask ^ ((1 << np.arange(8))[:, None] * odd)
    dense = (112 + (corrected & 127)).astype(np.uint8)
    axes = (240 + 2 * np.arange(8)[:, None] + bits.T).astype(np.uint8)
    return odd, pairs, dense, axes


_ODD, _PAIR_CODES, _DENSE_CODES, _AXIS_CODES = _tables()


def book() -> np.ndarray:
    """Return the float32 [256, 8] codebook of scaled E8 roots and signed axes."""
    vectors = np.zeros((256, 8), dtype=np.float32)
    for p, (i, j) in enumerate(_PAIRS):
        vectors[4 * p : 4 * p + 4, i] = (2, -2, 2, -2)
        vectors[4 * p : 4 * p + 4, j] = (2, 2, -2, -2)
    masks = np.arange(128) + 128 * _ODD[:128]
    vectors[112:240] = 1 - 2 * ((masks[:, None] >> np.arange(8)) & 1)
    vectors[240::2] = _AXIS * np.eye(8, dtype=np.float32)
    vectors[241::2] = -vectors[240::2]
    return vectors


def _top_two(a, b, c, d):
    """Top two of four arrays, elementwise."""
    left = np.maximum(a, b)
    right = np.maximum(c, d)
    runners = np.maximum(np.minimum(a, b), np.minimum(c, d))
    return np.maximum(left, right), np.maximum(np.minimum(left, right), runners)


def _block(rows):
    x = np.ascontiguousarray(rows.reshape(-1, 8).T)
    signs = np.packbits(x < 0, axis=0, bitorder="little")[0]
    a = np.abs(x)
    # Nonnegative float32 bit patterns sort in magnitude order. Append three
    # lane bits so a single comparison network carries both value and index.
    # Larger keys win ties at the lower index for the sparse pair and axis.
    keys = a.view(np.uint32).astype(np.uint64)
    keys <<= 3
    keys |= np.arange(7, -1, -1, dtype=np.uint64)[:, None]
    first, second = _top_two(*_top_two(*keys[:4]), *_top_two(*keys[4:]))
    least = keys.min(axis=0)
    i, j, k = (7 - (key & 7) for key in (first, second, least))
    hi, mid, low = ((key >> 3).astype(np.uint32).view(np.float32) for key in (first, second, least))

    sparse = 2 * (hi.astype(np.float64) + mid)
    dense = a.sum(axis=0, dtype=np.float64) - 2 * _ODD[signs].astype(np.float64) * low
    axis = hi.astype(np.float64) * _AXIS
    best = np.maximum(sparse, dense)
    code = np.where(sparse >= dense, _PAIR_CODES[i, j, signs], _DENSE_CODES[k, signs])
    code = np.where(axis > best, _AXIS_CODES[i, signs], code)
    # The concatenation of sixteen vectors has squared norm 16 * 8.
    scales = np.maximum(axis, best).reshape(-1, 16).sum(axis=1) / 128
    return code.reshape(-1, 16), scales


def encode(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return uint8 [N, 16] codes and float32 [N] least-squares row scales."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 128:
        raise ValueError("Expected centered rows of shape [N, 128]")
    codes = np.empty((len(x), 16), dtype=np.uint8)
    scales = np.empty(len(x), dtype=np.float32)
    for start in range(0, len(x), 2048):
        sl = slice(start, start + 2048)
        if not np.isfinite(x[sl]).all():
            raise ValueError("Expected finite centered rows")
        codes[sl], scales[sl] = _block(x[sl])
    return codes, scales
