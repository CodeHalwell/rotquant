"""Tiny CPU checks for training-only Qwen4 temperature calibration."""

import hashlib
import io
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import qwen4_recovery_calibrate as cal


def test_streaming_temperature_matches_next_token_autograd():
    ids = torch.tensor([[0, 2, 1, 1], [2, 0, 1, 0]])
    logits = torch.randn((2, 3, 3), generator=torch.Generator().manual_seed(21))
    stream = io.BytesIO(logits.numpy().tobytes())
    fit = cal._fit(stream, ids, 3)
    alpha = torch.tensor(1.0, requires_grad=True)
    loss = torch.nn.functional.cross_entropy(alpha * logits.reshape(-1, 3), ids[:, 1:].flatten())
    (grad,) = torch.autograd.grad(loss, alpha, create_graph=True)
    (curvature,) = torch.autograd.grad(grad, alpha)
    assert fit["targets"] == 6
    assert fit["nll"] == pytest.approx(loss.item())
    assert fit["gradient"] == pytest.approx(grad.item(), abs=1e-6)
    assert fit["curvature"] == pytest.approx(curvature.item())
    assert fit["logit_multiplier"] == pytest.approx((1 - grad / curvature).clamp(0.9, 1.1).item())


def test_stream_errors_and_uninformative_logits():
    ids = torch.tensor([[1, 0, 1]])
    raw = bytes(2 * 2 * 4)
    for item in (raw[:-1], raw + b"!"):
        with pytest.raises(RuntimeError, match="logits"):
            cal._fit(io.BytesIO(item), ids, 2)
    with pytest.raises(ValueError, match="temperature"):
        cal._fit(io.BytesIO(raw), ids, 2)
    with pytest.raises(ValueError, match="Non-finite"):
        cal._fit(io.BytesIO(struct.pack("4f", 0.0, float("nan"), 0.1, 0.2)), ids, 2)


@pytest.mark.parametrize("clone", [True, False])
def test_fresh_q4_k_head_changes_only_half_scales(tmp_path, monkeypatch, clone):
    base = tmp_path / "input.gguf"
    dest = tmp_path / "new.gguf"
    binding = "a" * 64
    header = cal.gguf._metadata_string(cal.gguf.PIN, binding)
    header += cal.gguf._metadata_string("rotquant.qwen4.format", cal.gguf.MODE)
    head = b"".join(struct.pack("<ee", d, m) + bytes(range(140)) for d, m in [(0.25, 1), (1, 0.5)])
    initial = header + head + b"tail"
    base.write_bytes(initial)

    def copy(source, target):
        target.write_bytes(source.read_bytes() if clone else b"")
        return clone

    monkeypatch.setattr(cal.gguf, "_clone", copy)
    monkeypatch.setattr(cal, "_head", lambda source: (len(header), len(head)))
    pin = hashlib.sha256(initial).hexdigest()
    with pytest.raises(ValueError, match="Source"):
        cal._rewrite(base, dest, "a" * 64, 1.05)
    assert not dest.exists()
    result = cal._rewrite(base, dest, pin, 1.05)
    expected = (
        header
        + b"".join(
            struct.pack("<ee", d * 1.05, m * 1.05) + bytes(range(140))
            for d, m in [(0.25, 1), (1, 0.5)]
        )
        + b"tail"
    )
    assert base.read_bytes() == initial
    assert dest.read_bytes() == expected
    assert result["cloned"] == clone
    assert result["sha256"] == hashlib.sha256(expected).hexdigest()
    canon = expected.replace(binding.encode(), cal.hybrid.BASE_TABLE.encode())
    assert result["canonical_sha256"] == hashlib.sha256(canon).hexdigest()
    with pytest.raises(FileExistsError):
        cal._rewrite(base, dest, pin, 1.05)


def test_reject_non_q4_k_or_incomplete_head(tmp_path, monkeypatch):
    src = tmp_path / "tiny"
    src.touch()
    head = SimpleNamespace(name="output.weight", tensor_type=SimpleNamespace(name="IQ4_NL"))
    monkeypatch.setattr(cal.gguf, "_reader", lambda path: SimpleNamespace(tensors=[head]))
    with pytest.raises(ValueError, match="Q4_K"):
        cal._head(src)


def test_calibrate_only_loads_train_and_freezes_before_writing(tmp_path, monkeypatch):
    out = tmp_path / "fit"
    seen = []

    def inputs(root, split):
        seen.append(split)
        return torch.tensor([[0, 1, 2]])

    monkeypatch.setattr(cal.evaluation, "_inputs", inputs)
    identity = {"gpu_layers": 99, "threads": 8, "body_sha256": "a" * 64}
    monkeypatch.setattr(
        cal.evaluation, "_identity", lambda *args: (identity, {}, tmp_path / "backbone.gguf")
    )
    monkeypatch.setattr(cal.evaluation.stock, "_token_map", lambda *args: None)
    monkeypatch.setattr(cal.evaluation.stock, "VOCAB", 3)

    class Process:
        stdout = io.BytesIO(np.arange(6, dtype=np.float32).tobytes())

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(cal.subprocess, "Popen", lambda *args, **kwargs: Process())

    def rewrite(source, dst, digest, multiplier):
        fit = json.loads((out / "fit.json").read_bytes())
        assert fit["split"] == "train"
        assert fit["logit_multiplier"] == multiplier
        assert fit["records_sha256"] == cal.evaluation.data.RECORDS["train"]
        return {}

    monkeypatch.setattr(cal, "_rewrite", rewrite)
    args = (tmp_path / "model", "a" * 64, tmp_path / "records", "bridge", "tokenizer", out)
    cal.calibrate(*args)
    assert seen == ["train"]
    receipt = json.loads((out / "receipt.json").read_bytes())
    assert receipt["fit_sha256"] == cal.sha(out / "fit.json")
    with pytest.raises(FileExistsError):
        cal.calibrate(*args)
