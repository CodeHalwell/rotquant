"""Integrity and size accounting for trellis calibration and the native runtime."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import load_file

from scripts import qwen4_dense17 as dense
from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_hybrid_backbone as bb
from scripts import qwen4_trellis_recover as recovery


def test_prior_protects_reserved_ids(monkeypatch):
    monkeypatch.setattr(recovery, "VOCAB", 5)
    monkeypatch.setattr(recovery, "FIRST_SPECIAL", 3)
    bias = recovery.english_bias(np.array([0, 1, 100, 0, 9]))
    assert bias[0] < bias[1] < bias[2]
    assert bias.dtype == np.float32
    assert np.array_equal(bias[3:], [0, 0])
    for invalid in ([1], [-1] * 5, [0.5] * 5):
        with pytest.raises(ValueError, match="counts"):
            recovery.english_bias(np.array(invalid))


def test_recovery_size():
    for mode, extra in [
        (recovery.ENGLISH, 993280),
        (recovery.BALANCED, 993280),
        (recovery.CONFIDENCE, 7946240),
        (recovery.ROUTER, 0),
    ]:
        state = json.loads(dense._manifest("a" * 64, "c" * 64, 1234, mode))
        assert state["profile"] == mode
        assert state["backbone"]["bytes"] == hybrid.BACKBONE_BYTES + extra
        assert state["budget"] == 12_000_000_000
    with pytest.raises(ValueError, match="profile"):
        dense._manifest("a" * 64, "c" * 64, 1234, "bad")


@pytest.mark.parametrize(
    "fmt,width,count", [("IQ2_XXS", 66, 1), ("IQ2_XS", 74, 1), ("Q5_K", 176, 2)]
)
def test_superblock_gains_preserve_codes(fmt, width, count):
    raw = np.random.default_rng(13).integers(0, 256, size=(6, width), dtype="u1")
    scales = raw[:, : 2 * count].view("<f2")
    scales[:] = np.linspace(0, 0.5, scales.size).reshape(scales.shape)
    source = raw.copy()
    gain = recovery.SHARED_GAIN if fmt == "Q5_K" else recovery.ROUTED_GAIN
    new = recovery._rescale(raw.reshape(2, 3, width), fmt, gain)
    expected = (scales.astype(np.float32) * np.float32(gain)).astype("<f2")
    assert np.array_equal(new[:, : 2 * count].view("<f2"), expected)
    assert np.array_equal(new[:, 2 * count :], source[:, 2 * count :])
    assert np.array_equal(raw, source)
    with pytest.raises(ValueError, match="Incomplete"):
        recovery._rescale(raw[:, 1:], fmt, gain)
    scales[0, 0] = np.inf
    with pytest.raises(ValueError, match="scale"):
        recovery._rescale(raw, fmt, gain)


def test_balance_rejects_unverified_inputs(tmp_path):
    with pytest.raises(ValueError, match="English"):
        recovery.build(tmp_path / "source", "a" * 64, tmp_path / "out", balance_experts=True)
    with pytest.raises(ValueError, match="rescaling"):
        recovery._rescale(np.zeros(66, dtype=np.uint8), "IQ1_S", 1.0)
    with pytest.raises(ValueError, match="rescaling"):
        recovery._rescale(np.zeros(66, dtype=np.uint8), "IQ2_XXS", float("nan"))
    assert not (tmp_path / "out").exists()


def test_reject_short_metadata_padding():
    reader = SimpleNamespace(
        data_offset=128,
        fields={
            "rotquant.qwen4.padding": SimpleNamespace(
                name="rotquant.qwen4.padding", contents=lambda: "    ", offset=24
            )
        },
        tensors=[SimpleNamespace(field=SimpleNamespace(offset=68))],
    )
    with pytest.raises(ValueError, match="padding"):
        recovery._header(reader, 512)


def test_trellis_runtime_capabilities(tmp_path):
    binary = tmp_path / "libllama.dylib"
    exe = tmp_path / "score"
    env = {"RQ4_DENSE17": "trellis10"}
    binary.write_bytes(dense.LAYOUT.encode())
    with pytest.raises(ValueError, match="Rebuild"):
        hybrid.check_runtime(exe, env)
    binary.write_bytes(dense.TRELLIS.encode())
    hybrid.check_runtime(exe, env)
    with pytest.raises(ValueError, match="bias"):
        hybrid.check_runtime(exe, dict(env, RQ4_OUTPUT_BIAS="1"))
    binary.write_bytes(dense.TRELLIS.encode() + b"rq4_output_bias")
    hybrid.check_runtime(exe, dict(env, RQ4_OUTPUT_BIAS="1"))
    profile = dict(env, RQ4_OUTPUT_BIAS="1", RQ4_CONFIDENCE="1")
    with pytest.raises(ValueError, match="confidence"):
        hybrid.check_runtime(exe, profile)
    binary.write_bytes(binary.read_bytes() + b"rq4_output_confidence_v1")
    hybrid.check_runtime(exe, profile)
    for arg in ({"RQ4_DENSE17": "trellis10x"}, {"RQ4_HOT_FILE": "foo"}, {"RQ4_SPARSE_PLE": "1"}):
        with pytest.raises(ValueError, match="trellis"):
            hybrid.check_runtime(exe, {**env, **arg})


def test_pack_manifest_and_reject_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(dense, "ROWS", 64)
    monkeypatch.setattr(dense, "PARTS", 1)
    folder = tmp_path / "ngram"
    folder.mkdir()
    raw = np.zeros((64, 72), dtype=np.uint8)
    raw.reshape(-1, 18)[:, :2] = [0, 28]
    part = dense._pack_trellis(folder, 0, raw, 10, 2)
    path = next(folder.glob("*.safetensors"))
    data = load_file(path)
    assert data["rows"].shape == (64, 17)
    dense._check_trellis(data, 10)
    for k in (7, 9, True, 10.0):
        with pytest.raises(ValueError, match="state"):
            dense._trellis_layout(k)
    for bad in [
        dict(data, book=data["book"][:-1]),
        dict(data, rows=data["rows"].astype("i1")),
        dict(data, bias=data["bias"] + np.nan),
        dict(data, hot=data["rows"]),
    ]:
        with pytest.raises(ValueError):
            dense._check_trellis(bad, 10)
    body = tmp_path / hybrid.GGUF
    dummy = bb._metadata_string("rotquant.qwen4.format", bb.MODE) + bb._metadata_string(
        bb.PIN, hybrid.BASE_TABLE
    )
    monkeypatch.setattr(hybrid, "BACKBONE_BYTES", len(dummy))
    monkeypatch.setattr(hybrid, "FITTED_BACKBONE", hybrid._sha(dummy))
    config = {"layout": dense._trellis_layout(10)}

    def seal():
        index = hybrid._encode({"config": config, "parts": [part]})
        (folder / hybrid.MANIFEST).write_bytes(index)
        binding = hybrid._sha(index)
        body.write_bytes(dummy.replace(hybrid.BASE_TABLE.encode(), binding.encode()))
        top = dense._manifest(
            hybrid._sha(body.read_bytes()), binding, len(index) + path.stat().st_size
        )
        (tmp_path / hybrid.MANIFEST).write_bytes(top)
        return hybrid._sha(top)

    assert hybrid.verify(tmp_path, seal())["RQ4_DENSE17"] == "trellis10"
    part["hot"] = 1
    with pytest.raises(ValueError, match="metadata"):
        hybrid.verify(tmp_path, seal())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "vq", "state_bits": 10},
        {"method": "trellis", "row_bytes": 16},
        {"method": "trellis", "gain": 0.8},
        {"method": "trellis", "center": False},
        {"method": "trellis", "damping": 0.1},
        {"method": "trellis", "cold_bits": 5},
        {"method": "trellis", "state_bits": 7},
    ],
)
def test_bad_options_before_build(tmp_path, kwargs):
    with pytest.raises(ValueError):
        dense.build(tmp_path / "source", tmp_path / "raw", tmp_path / "result", **kwargs)
    assert not (tmp_path / "result").exists()


def test_calibration_draws_are_paired_and_repeatable():
    import io

    import torch

    from scripts import qwen4_trellis_prior as prior

    logits = np.array([[-1.0, 2.0, 3.0], [0.0, 3.0, -2.0]], np.float32)
    ids = torch.tensor([[0, 2, 1]], dtype=torch.int64)
    raw = logits.tobytes()
    lp, chosen = prior.collect(io.BytesIO(raw), ids, 3)
    assert chosen.shape == (2, prior.DRAWS + 1)
    assert chosen[:, 0].tolist() == [2, 1]
    assert np.array_equal(chosen, prior.collect(io.BytesIO(raw), ids, 3)[1])
    assert np.allclose(lp[:, 0], torch.from_numpy(logits).log_softmax(1)[[0, 1], [2, 1]].numpy())
    assert np.isfinite(prior.estimate(lp, chosen, np.array([1, 9, 0]))).all()
    with pytest.raises(ValueError, match="statistics"):
        prior.estimate(lp, chosen, np.array([0, 1]))
    for bad in [raw[:-4], raw + b"!"]:
        with pytest.raises(ValueError, match="calibration"):
            prior.collect(io.BytesIO(bad), ids, 3)
