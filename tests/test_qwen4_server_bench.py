"""Validate the cold-prompt prefill, decode and wall-clock comparison."""

import json

import pytest
import torch

from scripts import qwen4_server_bench as bench


@pytest.mark.parametrize("length", [32, 128])
def test_no_cached_prefix_and_discard_warmup(tmp_path, monkeypatch, length):
    calls = []
    speeds = [1, 20, 30]
    replies = []
    monkeypatch.setattr(bench, "_prompt", lambda _: torch.arange(128))

    def fake(port, route, body=None):
        assert port == 8096
        if route == "health":
            return {"status": "ok"}
        if route == "v1/models":
            return {"data": [{"id": "test"}]}
        assert route == "completion"
        assert len(body["prompt"]) == 128 and body["cache_prompt"] is False
        assert body["n_predict"] == length and body["ignore_eos"]
        calls.append(body)
        reply = {
            "truncated": False,
            "tokens": list(range(length)),
            "timings": {
                "cache_n": 0,
                "prompt_n": 128,
                "predicted_n": length,
                "prompt_per_second": 200,
                "predicted_per_second": speeds.pop(0),
            },
        }
        replies.append(reply)
        return reply

    monkeypatch.setattr(bench, "_request", fake)
    out = tmp_path / "run"
    summary = bench.benchmark(8096, "test", None, out, 2, n_predict=length)
    assert len(calls) == 3 and summary["median_tg"] == 25
    assert len(summary["rounds"]) == 2
    assert (
        summary["median_e2e"] == sum(length / row["wall_seconds"] for row in summary["rounds"]) / 2
    )
    assert json.loads((out / "summary.json").read_bytes()) == summary
    with pytest.raises(FileExistsError):
        bench.benchmark(8096, "test", None, out, 2, n_predict=length)
    for key, value in (("cache_n", 1), ("predicted_n", 31), ("prompt_n", 127)):
        speeds.append(1)

        def invalid(port, route, body=None, key=key, value=value):
            result = fake(port, route, body)
            if route == "completion":
                result["timings"][key] = value
            return result

        monkeypatch.setattr(bench, "_request", invalid)
        with pytest.raises(RuntimeError, match="cached"):
            bench.benchmark(8096, "test", None, tmp_path / key, 2, n_predict=length)
        assert not (tmp_path / key / "summary.json").exists()
