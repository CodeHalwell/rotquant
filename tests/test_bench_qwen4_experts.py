"""Control parity and timing coverage for the CUDA routed-only microbenchmark."""

import json
from types import SimpleNamespace

import pytest
import torch

from rotquant.linear import QuantLinear
from rotquant.quantize import QuantConfig
from rotquant.rotate import RandomizedHadamard
from scripts import bench_qwen4_experts as bench


@torch.inference_mode()
def test_grouped_and_tiled_dense_match_portable_mixed_weights():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(14)
        packed = []
        for i in range(10):
            config = QuantConfig(bits=3 + i % 2, group_size=128, scale_bits=8)
            packed.append(
                [
                    QuantLinear.from_linear(
                        torch.nn.Linear(width, rows, bias=False),
                        config,
                        RandomizedHadamard(width, 128, i + width),
                    )
                    for width, rows in [(256, 256), (128, 256)]
                ]
            )
        x = torch.randn(5, 256)
        scores, ids = torch.randn(5, 9).topk(8)
        scores = scores.softmax(-1)
    copies = [[bench._portable_copy(layer, "cpu") for layer in pair] for pair in packed]
    weights = bench._dense(copies)
    assert copies[0][0].qweight is not packed[0][0].qweight
    assert copies[0][0].qweight.packed is not packed[0][0].qweight.packed
    assert copies[0][0].act_rotation is not packed[0][0].act_rotation
    for n in (1, 5):
        args = x[:n], ids[:n], scores[:n]
        expected = bench._portable(packed, *args)
        for control in (bench._grouped, bench._bmm):
            actual = control(weights, *args)
            metrics = bench._errors(actual, expected)
            assert metrics["rows"] == n
            assert metrics["relative_rmse"] < 1e-5
            json.dumps(metrics, allow_nan=False)


def test_errors_guard_even_a_single_drifting_row():
    expected = torch.ones(128, 4)
    actual = expected.clone()
    actual[31] += 0.0003
    with pytest.raises(RuntimeError, match="worst row"):
        bench._errors(actual, expected)
    actual[31] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        bench._errors(actual, expected)


def test_timing_rotates_modes_and_varies_windows(monkeypatch):
    event = SimpleNamespace(
        record=lambda: None, synchronize=lambda: None, elapsed_time=lambda _: 1.5
    )
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    order = []

    def mode(name):
        def call(x):
            order.append((name, len(x), int(x[0])))
            return x

        return call

    for n in (1, 16):
        order.clear()
        timing = bench._measure({"a": mode("a"), "b": mode("b")}, (torch.arange(128),), n)
        assert len(order) == 2 * (2 + 16)
        assert order[4][0] == "a" and order[6][0] == "b"
        assert len(set(timing["token_starts"])) == (16 if n == 1 else 8)
        assert timing["a"]["median_cuda_ms"] == 1.5
        assert all(length == n for _, length, _ in order)
        json.dumps(timing, allow_nan=False)
