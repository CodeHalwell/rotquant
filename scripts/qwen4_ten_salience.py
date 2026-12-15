"""Rank original Qwen4 PLE rows for a sparse table, using training counts alone.

In each shard, learn a Fisher direction from training lookups versus a uniform
sample. The signed Hadamard transform is orthogonal and common to the shard,
so both fitting and scoring can use the packed coordinates directly. A byte
lookup table evaluates the dot product without expanding the full shard.

For low counts, estimate repeat demand from the count histogram conditional
on the projection and row scale. Under Poisson sampling E[rate | k] equals
(k + 1) P(k + 1) / P(k). This gives an estimate even for unobserved rows.
The return value is a ranking proxy, not a probability or an estimate of PPL.
"""

from __future__ import annotations

import numpy as np

_WIDTH = 128
_STRIDE = {1: 28, 2: 34, 3: 50}
_PARTS = 128
_SAMPLE = 8192


def _groups(bits, book):
    """Return codeword vectors and their coordinate indices in each packed group."""
    if bits == 1:
        # ggml PTQ1_0 interleaves 16, then 8, then 2 lanes. The last two
        # bytes each hold only four useful digits. Map their fifth to zero.
        q = np.arange(256, dtype=np.int32)
        digits = []
        for _ in range(5):
            q *= 3
            digits.append((q >> 8) - 1)
            q &= 255
        coordinates = np.vstack(
            [
                np.arange(80).reshape(5, 16).T,
                np.arange(80, 120).reshape(5, 8).T,
                np.pad(np.arange(120, 128).reshape(4, 2).T, ((0, 0), (0, 1)), constant_values=128),
            ]
        )
        return np.stack(digits, axis=1).astype(np.float32), coordinates
    values = np.asarray(book, dtype=np.float32)
    if values.shape != (1 << bits,) or not np.isfinite(values).all():
        raise ValueError("Invalid scalar PLE codebook")
    words = np.arange(1 << (4 * bits))[:, None]
    codes = (words >> (bits * np.arange(4))) & ((1 << bits) - 1)
    return values[codes], np.arange(_WIDTH).reshape(-1, 4)


def _indices(rows, bits):
    if bits != 3:
        return rows[:, :-2]
    # Two consecutive 12-bit groups share the middle byte.
    lanes = rows[:, :-2].reshape(-1, 16, 3)
    middle = lanes[:, :, 1].astype(np.uint16)
    out = np.empty((len(rows), 32), dtype=np.uint16)
    out[:, ::2] = lanes[:, :, 0] | ((middle & 15) << 8)
    out[:, 1::2] = (middle >> 4) | (lanes[:, :, 2].astype(np.uint16) << 4)
    return out


def _sample(rows, scales, indices, bits, words, coordinates):
    """Materialise just the small training sample in the rotated basis."""
    x = words[_indices(rows[indices], bits)].reshape(len(indices), -1)
    if bits == 1:
        x = x[:, coordinates.ravel().argsort()[:_WIDTH]]
    return x * scales[indices, None]


def _project(rows, scales, bits, words, coordinates, direction):
    coefficients = np.append(direction, np.float32(0))[coordinates]
    lookup = np.ascontiguousarray(coefficients @ words.T)
    result = np.zeros(len(rows), dtype=np.float32)
    for lo in range(0, len(rows), 32768):
        sl = slice(lo, lo + 32768)
        packed = _indices(rows[sl], bits)
        dst = result[sl]
        for column, lut in enumerate(lookup):
            dst += lut[packed[:, column]]
    return result * scales


def _standardize(x):
    return (x - x.mean()) / max(float(x.std()), 1e-8)


def _predict(freq, projection, scale):
    # Half-standard-deviation bins. Pool very rare regions with a global
    # prior worth 64 samples to avoid rewarding a single rare coincidence.
    def cell(z):
        return np.clip(np.rint(2 * z) + 8, 0, 16).astype(np.int32)

    bins = 17 * 17
    bucket = 17 * cell(projection) + cell(scale)
    count = np.minimum(freq, 5).astype(np.int32)
    hist = np.bincount(count * bins + bucket, minlength=6 * bins).reshape(6, bins)
    prior = hist.sum(axis=1)
    # Only k=0..3 use the ratio. Keep k>=4 on the empirical count scale.
    ratio = prior[1:5] / np.maximum(prior[:4], 1)
    rates = (hist[1:5] + 64 * ratio[:, None]) / (hist[:4] + 64)
    rates *= np.arange(1, 5)[:, None]
    # For a degenerate histogram without the next count level the ratio
    # cannot distinguish even an observed singleton from a zero.
    for k in range(1, 4):
        if not prior[k + 1]:
            rates[k] = k
    out = freq.astype(np.float32)
    low = count < 4
    out[low] = np.minimum(rates[count[low], bucket[low]], 4)
    # Preserve a continuous preference within the same histogram cell.
    out *= 1 + 0.01 * np.clip(projection, -5, 5)
    return out


def scores(i, rows, signs, bits, book, freq):
    """Return one float32 score per original row. Higher scores win.

    freq is a uint32 training histogram, either one shard or all 128 in order.
    No corpus records or evaluation labels are loaded by this routine.
    """
    if not 0 <= i < _PARTS or bits not in _STRIDE:
        raise ValueError("Invalid PLE shard index or precision")
    rows, signs, freq = map(np.asarray, (rows, signs, freq))
    if rows.ndim != 2 or rows.dtype != np.uint8 or not len(rows) or rows.shape[1] != _STRIDE[bits]:
        raise ValueError("Invalid packed PLE rows")
    if signs.shape != (_WIDTH,) or not ((signs == 1) | (signs == -1)).all():
        raise ValueError("Invalid PLE rotation signs")
    n = len(rows)
    if freq.shape == (_PARTS * n,):
        freq = freq[i * n : (i + 1) * n]
    if freq.shape != (n,) or freq.dtype != np.uint32:
        raise ValueError("Expected one uint32 frequency per PLE row")
    scales = rows[:, -2:].copy().view("<f2").ravel().astype(np.float32)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid PLE row scales")
    words, coordinates = _groups(bits, book)
    if not freq.any():
        return scales

    # Deterministic stratified samples with bounded influence from the
    # most common phrases. Only the supplied training histogram is used.
    size = min(n, _SAMPLE)
    points = (np.arange(size) + 0.5) / size
    cdf = np.cumsum(np.minimum(freq, 32), dtype=np.uint64)
    hits = np.searchsorted(cdf, points * cdf[-1], side="right")
    uniform = (points * n).astype(np.intp)
    x = _sample(rows, scales, uniform, bits, words, coordinates).astype(np.float64)
    y = _sample(rows, scales, hits, bits, words, coordinates)
    center = x.mean(axis=0)
    x -= center
    cov = x.T @ x
    cov.flat[:: _WIDTH + 1] += max(0.05 * np.trace(cov) / _WIDTH, 1e-12)
    direction = np.linalg.solve(cov, y.mean(axis=0, dtype=np.float64) - center)
    direction /= max(np.linalg.norm(direction), 1e-12)
    proj = _project(rows, scales, bits, words, coordinates, direction.astype(np.float32))
    return _predict(freq, _standardize(proj), _standardize(scales))
