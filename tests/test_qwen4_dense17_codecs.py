"""Synthetic CPU checks for the Qwen4 dense and mixed PLE codecs."""

import struct

import numpy as np
import pytest
from safetensors.numpy import load_file

from scripts import qwen4_dense17 as dense


def _iq4_fixture(n=5):
    levels = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    raw = bytearray()
    expected = []
    for row in range(n):
        for block, scale in enumerate([1 / 256, -1 / 512, 0, 1 / 128]):
            indices = [(j + row + block) % 16 for j in range(16)]
            indices += [(15 - j + row) % 16 for j in range(16)]
            raw.extend(struct.pack("<e", scale))
            raw.extend(indices[j] | (indices[j + 16] << 4) for j in range(16))
            expected.extend(scale * levels[j] for j in indices)
    return np.frombuffer(raw, np.uint8).reshape(n, 72), np.array(expected, np.float32).reshape(
        n, 128
    )


def test_decode_iq4_separates_nibble_planes_and_per_block_scales():
    raw, expected = _iq4_fixture()
    actual = dense.decode_iq4(raw[::2])
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected[::2])
    for bad in (raw[:, :-1], raw.astype(np.int8)):
        with pytest.raises(ValueError, match="IQ4_NL"):
            dense.decode_iq4(bad)


def test_scalar2_matches_two_explicit_least_squares_refinements():
    x = np.random.default_rng(9).standard_normal((5, 128), dtype=np.float32)
    x[0] = 0
    x[-1] *= 0.001
    codes, scales = dense.scalar2(x)
    assert codes.shape == x.shape and codes.dtype == np.uint8
    assert scales.shape == (len(x),) and scales.dtype == np.float32
    assert scales[0] == 0
    np.testing.assert_array_equal(codes[0], 2)
    levels = np.array([-1.510418, -0.45278, 0.45278, 1.510418])
    for i, row in enumerate(x[1:].astype(np.float64), 1):
        scale = np.sqrt(np.mean(row**2))
        for _ in range(2):
            q = levels[np.abs(row[:, None] - scale * levels).argmin(axis=1)]
            scale = (row @ q) / (q @ q)
        expected = np.abs(row[:, None] - scale * levels).argmin(axis=1)
        np.testing.assert_array_equal(codes[i], expected)
        assert scales[i] == pytest.approx(scale, rel=1e-6)


@pytest.mark.parametrize("count", [0, 1, 4, 8, 12])
def test_hot_ids_rank_globally_and_prefer_first_address_for_ties(count):
    counts = np.array([[2, 0, 8, 2], [9, 2, 0, 2], [2, 8, 0, 0]], dtype=np.uint32)
    expected = np.argsort(-counts.ravel().astype(np.int64), kind="stable")[:count]
    selected = dense.hot_ids(counts, count)
    assert len(selected) == len(counts)
    for shard, ids in enumerate(selected):
        assert ids.dtype == np.dtype("<u4")
        np.testing.assert_array_equal(ids, np.sort(expected[expected // 4 == shard] % 4))


def test_mixed_ids_spread_threshold_ties_across_shards(monkeypatch):
    counts = np.array([[0, 0, 8, 0, 0, 0], [0, 7, 0, 8, 0, 4], [0] * 6], dtype=np.uint32)
    monkeypatch.setattr(dense, "mixed_quota", lambda bits: {5: 10}[bits])
    # Four strictly positive rows, then two, one and three of the tied zeros.
    selected = dense.mixed_ids(counts, 5)
    assert [ids.tolist() for ids in selected] == [[1, 2, 4], [1, 2, 3, 5], [1, 3, 5]]
    assert all(ids.dtype == np.dtype("<u4") for ids in selected)


@pytest.mark.parametrize("bits", [4, 5, 6, 7])
def test_mixed_cold_groups_match_little_endian_bitstream(bits):
    codes = np.random.default_rng(2).integers(0, 1 << bits, size=(3, 16), dtype=np.uint8)
    codes[0, 7:9] = (1 << bits) - 1
    scales = np.array([0, 0.25, 1.5], np.float32)
    packed = dense.pack_codes(codes, bits, scales)
    assert packed.shape == (3, 2 * bits + 1) and packed.dtype == np.uint8
    for source, row in zip(codes, packed, strict=True):
        word = sum(int(index) << (i * bits) for i, index in enumerate(source))
        assert row[:-1].tobytes() == word.to_bytes(2 * bits, "little")
    np.testing.assert_array_equal(packed[:, -1], [0, 100, 255])
    codes[1, -1] = 1 << bits
    with pytest.raises(ValueError, match="indices"):
        dense.pack_codes(codes, bits, scales)


@pytest.mark.parametrize("kind", ["sign", "e8", "vq"])
def test_centered_codec_round_trip_and_row_scales(kind):
    sample = np.random.default_rng(13).uniform(-0.2, 0.3, size=(37, 128)).astype(np.float32)
    params = dense.fit(sample, kind)
    bias = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
    np.testing.assert_array_equal(params["bias"], bias)
    assert params["lut"].shape == (256, 8)
    x = sample[:6]
    codes, scales = dense.quantize(x, params, kind)
    assert codes.shape == (len(x), 16) and codes.dtype == np.uint8
    values = params["lut"][codes].reshape(x.shape).astype(np.float64)
    expected = ((x - bias) * values).sum(axis=1) / (values**2).sum(axis=1)
    np.testing.assert_allclose(scales, expected, rtol=1e-6)
    rows, table = dense.rows_and_scales(codes, scales, gain=1.25)
    assert rows.shape == (len(x), 17) and rows.dtype == np.uint8
    np.testing.assert_array_equal(rows[:, :16], codes)
    np.testing.assert_array_equal(rows[:, 16], np.rint(expected * 400))
    reconstructed = dense.reconstruct({**params, "rows": rows, "scales": table})
    reference = bias + values * (rows[:, 16:] * (1.25 / 400))
    np.testing.assert_allclose(reconstructed, reference, atol=1e-7)
    assert np.mean((reconstructed - x) ** 2) < np.mean((x - bias) ** 2)


def test_gain_changes_only_the_table_and_scale_bytes_saturate():
    codes = np.zeros((4, 16), np.uint8)
    scales = np.array([0, 0.123, 0.6375, 2], np.float32)
    low, a = dense.rows_and_scales(codes, scales, 0.5)
    high, b = dense.rows_and_scales(codes, scales, 2.0)
    np.testing.assert_array_equal(low, high)
    np.testing.assert_array_equal(low[:, 16], [0, 49, 255, 255])
    np.testing.assert_array_equal(a * 4, b)


def test_fixed_16_bytes_preserve_all_groups_and_share_sample_scale(monkeypatch, tmp_path):
    raw, x = _iq4_fixture(9)
    monkeypatch.setattr(dense, "ROWS", len(raw))
    monkeypatch.setattr(dense, "SAMPLE_STRIDE", 3)
    recipe = {"row_bytes": 16, "method": "sign", "center": False, "gain": 0.75}
    dense._pack_part(tmp_path, 0, raw, np.empty(0, np.uint32), recipe, None)
    data = load_file(next(tmp_path.glob("*.safetensors")))
    assert data["rows"].shape == (len(x), 16)
    np.testing.assert_array_equal(data["bias"], 0)
    expected = (np.where(x >= 0, 1, 0).reshape(-1, 16, 8) * (1 << np.arange(8))).sum(axis=2)
    np.testing.assert_array_equal(data["rows"], expected)
    shared = np.abs(x[::3]).mean(dtype=np.float64) * 0.75
    np.testing.assert_allclose(data["scales"], shared, rtol=1e-7)
    np.testing.assert_allclose(dense.reconstruct(data), np.where(x >= 0, shared, -shared))


def test_compensation_cancels_remaining_gradient_and_improves_correlated_error():
    metric = np.eye(128)
    metric[:8, 8:16] = metric[8:16, :8] = 0.75 * np.eye(8)
    feedback = dense.compensation(metric, 0.25)
    assert len(feedback) == 15
    h = metric + 0.25 * np.eye(128)
    for j, block in enumerate(feedback):
        k = 8 * (j + 1)
        np.testing.assert_allclose(block @ h[k:, k:], h[k - 8 : k, k:], atol=1e-7)
    x = np.ones((1, 128), np.float32)
    x[:, :8], x[:, 8:16] = 0.25, 0.125
    params = dense.fit(x, "sign", center=False)
    shaped = dense.shape_codes(x, params, "sign", np.ones(1, np.float32), feedback)
    np.testing.assert_array_equal(shaped[0], [255, 0] + [255] * 14)
    before = x[0] - 1
    after = x[0] - params["lut"][shaped].ravel()
    assert after @ h @ after < before @ h @ before


@pytest.mark.parametrize("kind", ["e8", "vq"])
def test_groupwise_feedback_matches_explicit_distances_on_partial_batch(kind):
    rng = np.random.default_rng(307)
    x = rng.standard_normal((19, 128), dtype=np.float32)
    params = dense.fit(x, kind)
    scales = np.linspace(0.6, 1.1, len(x), dtype=np.float32)
    u = rng.standard_normal((3, 128))
    feedback = dense.compensation(u.T @ u, 1.0)
    shaped = dense.shape_codes(x, params, kind, scales, feedback)
    y = x - params["bias"]
    centroids = scales[:, None, None] * params["lut"]
    for j in range(16):
        k = j * 8
        distances = ((y[:, None, k : k + 8] - centroids) ** 2).sum(axis=-1)
        nearest = distances.argmin(axis=1)
        np.testing.assert_array_equal(shaped[:, j], nearest)
        if j < 15:
            residual = y[:, k : k + 8] - centroids[np.arange(len(x)), nearest]
            y[:, k + 8 :] += residual @ feedback[j]


@pytest.mark.parametrize("damping", [0.0, -1.0, np.inf, np.nan])
def test_compensation_rejects_invalid_damping(damping):
    with pytest.raises(ValueError, match="damping"):
        dense.compensation(np.eye(128), damping)
