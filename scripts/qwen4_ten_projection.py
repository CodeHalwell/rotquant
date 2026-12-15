"""Two-bit reconstructions for PLE rows omitted from a sparse Qwen4 shard.

Fit two principal components under a joint value and weighted-key error
metric. Only a sample of omitted vectors is expanded. The full pass uses
packed dot products in the shard's original signed Hadamard basis.
"""

from __future__ import annotations

import numpy as np

from scripts import qwen4_ten_salience as sal
from scripts.qwen4_hybrid_backbone import _reader

_HEADS = 16
_WIDTH = 128
_SAMPLE = 8192


def _weight(tensors, name, shape, kind):
    key = f"blk.1.ple_{name}.weight"
    t = tensors.get(key)
    if t is None or t.tensor_type.name != kind or tuple(t.shape[::-1]) != shape:
        raise ValueError(f"Expected {kind} {key} with shape {shape}")
    raw = np.ascontiguousarray(t.data).ravel()
    if kind == "BF16":
        raw = (raw.view("<u2").astype("<u4") << 16).view("<f4")
    values = raw.reshape(shape)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {key}")
    return values


def _normalized_gram(x):
    gram = x.T @ x
    trace = np.trace(gram)
    if not np.isfinite(trace) or trace <= 0:
        raise ValueError("Expected positive finite projection energy")
    return gram / trace


def metrics(backbone_path):
    """Return 16 joint metrics, each with equal trace for its two terms."""
    reader = _reader(backbone_path)
    tensors = {t.name: t for t in reader.tensors}
    value = _weight(tensors, "value", (2048, 2048), "BF16")
    key = _weight(tensors, "key", (8192, 2048), "BF16")
    gamma = _weight(tensors, "norm_key", (8192,), "F32")
    result = np.empty((_HEADS, _WIDTH, _WIDTH), dtype=np.float64)
    for h in range(_HEADS):
        sl = slice(h * _WIDTH, (h + 1) * _WIDTH)
        v = value[:, sl].astype(np.float64)
        k = key[:, sl].astype(np.float64) * gamma[:, None]
        result[h] = 0.5 * (_normalized_gram(v) + _normalized_gram(k))
    return result


def _basis(metric, signs):
    # For a rotated row z, x = z @ transform and x M x.T = ||z @ basis||².
    if metric.shape != (_WIDTH, _WIDTH) or not np.isfinite(metric).all():
        raise ValueError("Expected a finite 128 by 128 PLE metric")
    if not np.allclose(metric, metric.T):
        raise ValueError("Expected a symmetric PLE metric")
    eigen, axes = np.linalg.eigh(metric)
    if eigen[-1] <= 0 or eigen[0] < -1e-8 * eigen[-1]:
        raise ValueError("Expected a nonzero positive semidefinite PLE metric")
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < _WIDTH:
        h = np.block([[h, h], [h, -h]])
    transform = h * signs[None, :] / np.sqrt(_WIDTH)
    return transform, transform @ (axes * np.sqrt(np.maximum(eigen, 0)))


def _centers(values):
    """One-dimensional two-level Lloyd fit on each centered component."""
    levels = np.zeros((2, 2), dtype=np.float64)
    for j, column in enumerate(values.T):
        boundary = 0.0
        for _ in range(12):
            high = column > boundary
            if not high.any() or high.all():
                break
            levels[j] = [column[~high].mean(), column[high].mean()]
            boundary = levels[j].mean()
    return levels


def _fit(sample, transform, basis):
    mean = sample.mean(axis=0, dtype=np.float64)
    x = sample - mean
    cov = x.T @ x
    energy, axes = np.linalg.eigh(basis.T @ cov @ basis)
    principal_axes = axes[:, -2:][:, ::-1]
    directions = basis @ principal_axes
    # Remove the eigenvector sign ambiguity before assigning bits.
    for d in directions.T:
        if d[np.argmax(np.abs(d))] < 0:
            d *= -1
    # Map projected coefficients back to the rotated rows by least squares.
    # This also handles singular metrics and tiny or constant shards.
    decode = directions.T @ cov
    for j, strength in enumerate(energy[-2:][::-1]):
        if strength <= max(energy[-1] * 1e-12, 1e-20):
            directions[:, j] = 0
            decode[j] = 0
        else:
            decode[j] /= strength
    levels = _centers(x @ directions)
    thresholds = mean @ directions + levels.mean(axis=1)
    codes = np.arange(4)
    values = np.column_stack((levels[0, codes & 1], levels[1, codes >> 1]))
    fallback = (mean + values @ decode) @ transform
    return directions.astype(np.float32), thresholds, fallback.astype(np.float32)


def encode(i, metric, rows, signs, bits, book, selected):
    """Return little-endian two-bit row codes and four decoded 128-float vectors.

    The caller supplies metrics(backbone_path)[i // 8]. Bit zero selects the
    first component, bit one the second. Retained rows and padding are zero.
    """
    if not 0 <= i < 128 or bits not in sal._STRIDE:
        raise ValueError("Invalid PLE shard index or precision")
    rows, signs, selected = map(np.asarray, (rows, signs, selected))
    n = len(rows)
    if not n or rows.shape != (n, sal._STRIDE[bits]) or rows.dtype != np.uint8:
        raise ValueError("Invalid packed PLE rows")
    if signs.shape != (_WIDTH,) or not ((signs == 1) | (signs == -1)).all():
        raise ValueError("Invalid PLE rotation signs")
    if selected.shape != (n,) or selected.dtype != np.bool_:
        raise ValueError("Expected one boolean selection per PLE row")
    words, coords = sal._groups(bits, book)
    scales = rows[:, -2:].copy().view("<f2").ravel().astype(np.float32)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid PLE row scales")
    transform, basis = _basis(np.asarray(metric, dtype=np.float64), signs)
    cold = np.flatnonzero(~selected)
    if not len(cold):
        return np.zeros((n + 3) // 4, dtype=np.uint8), np.zeros((4, _WIDTH), dtype=np.float32)
    size = min(_SAMPLE, len(cold))
    sample_ids = cold[((2 * np.arange(size) + 1) * len(cold)) // (2 * size)]
    sample = sal._sample(rows, scales, sample_ids, bits, words, coords)
    directions, thresholds, fallback = _fit(sample, transform, basis)
    encoded = np.empty((n, 2), dtype=np.bool_)
    for j, d in enumerate(directions.T):
        dots = sal._project(rows, scales, bits, words, coords, d)
        encoded[:, j] = dots > thresholds[j]
    encoded[selected] = False
    return np.packbits(encoded, bitorder="little"), fallback
