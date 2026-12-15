"""Offline checks for the exact-checkpoint Metal comparison."""

import hashlib
import json
import sys

import pytest
import torch

from scripts import qwen4_metal_compare as check
from scripts import qwen4_recovery_eval as ev


def _bench(path, rate, *, alias="hybrid", n=32):
    path.mkdir()
    settings = {
        "temperature": 0,
        "seed": 0,
        "n_predict": n,
        "ignore_eos": True,
        "cache_prompt": False,
        "return_tokens": True,
    }
    for i, speed in enumerate((2, rate)):
        timing = {
            "cache_n": 0,
            "prompt_n": 128,
            "prompt_ms": 256,
            "prompt_per_second": 500,
            "prompt_per_token_ms": 2,
            "predicted_n": n,
            "predicted_ms": 1000 * (n - 1) / speed,
            "predicted_per_second": speed,
            "predicted_per_token_ms": 1000 / speed,
            "wall_seconds": n / speed + 0.3,
        }
        row = {
            "model": alias,
            "prompt": "test",
            "truncated": False,
            "stop_type": "limit",
            "tokens_evaluated": 128,
            "tokens_predicted": n,
            "tokens": list(range(n)),
            "generation_settings": settings,
            "timings": timing,
        }
        (path / f"round{i}.json").write_text(json.dumps(row))
    (path / "summary.json").write_text(
        json.dumps(
            {
                "alias": alias,
                "prompt_sha256": check.PROMPT_SHA,
                "settings": settings,
                "median_pp": 500,
                "median_tg": rate,
                "median_e2e": n / timing["wall_seconds"],
                "rounds": [timing],
            }
        )
    )
    return path


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "PROMPT_TEXT", hashlib.sha256(b"test").hexdigest())
    return _bench(tmp_path / "before", 20), _bench(tmp_path / "after", 40)


def test_exact_target_and_no_overwrite(runs, tmp_path, monkeypatch):
    a, b = runs
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare", "bench", "--baseline", str(a), "--candidate", str(b), "--output", str(output)],
    )
    check.main()
    result = json.loads(output.read_bytes())
    assert result["decode_speedup"] == 2 and result["met_target_with_identical_tokens"]
    assert result["candidate"]["timed_rounds"] == 1
    assert result["candidate"]["median_e2e"] == pytest.approx(32 / 1.1)
    with pytest.raises(FileExistsError):
        check.main()


@pytest.mark.parametrize("index", [0, 1])
def test_changed_tokens_disqualify_target(runs, index):
    a, b = runs
    p = b / f"round{index}.json"
    row = json.loads(p.read_bytes())
    row["tokens"][-1] += 1
    p.write_text(json.dumps(row))
    r = check.bench(a, b)
    assert r["mismatched_rounds_including_warmup"] == [index]
    assert not r["tokens_identical"] and not r["met_target_with_identical_tokens"]
    with pytest.raises(ValueError, match="baseline"):
        check.bench(b, a)


@pytest.mark.parametrize(
    "change", ["prompt", "seed", "cache", "summary", "wall", "rate", "count", "extra", "missing"]
)
def test_round_integrity(runs, change):
    a, b = runs
    s, r = b / "summary.json", b / "round1.json"
    data, row = json.loads(s.read_bytes()), json.loads(r.read_bytes())
    if change == "prompt":
        row["prompt"] = "different"
    elif change == "seed":
        row["generation_settings"]["seed"] = 42
    elif change == "summary":
        data["median_e2e"] = 500
    elif change == "count":
        data["rounds"][0]["prompt_n"] -= 1
    elif change == "extra":
        (b / "round2.json").touch()
    elif change == "missing":
        (b / "round0.json").unlink()
    else:
        k = {"wall": "wall_seconds", "rate": "predicted_ms", "cache": "cache_n"}[change]
        row["timings"][k] = data["rounds"][0][k] = 0.1
    s.write_text(json.dumps(data))
    r.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        check.bench(a, b)


@pytest.mark.parametrize("options", [{"alias": "stock"}, {"n": 128}])
def test_incompatible_runs(runs, tmp_path, options):
    with pytest.raises(ValueError, match="alias or generation length"):
        check.bench(runs[0], _bench(tmp_path / "other", 44, **options))


@pytest.mark.parametrize("change", ["none", "nll", "signed_zero", "ids", "manifest", "body"])
def test_new_engine_same_package(tmp_path, monkeypatch, change):
    monkeypatch.setattr(ev.data, "DOCUMENTS", {"dev": 2})
    monkeypatch.setattr(ev.data, "WIDTH", 4)
    ids = torch.arange(8).reshape(2, 4)
    monkeypatch.setattr(ev, "_inputs", lambda root, split: ids)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    metadata = {
        "role": "candidate",
        "kind": "hybrid",
        "artifact_bytes": 14_998_010_288,
        "manifest_sha256": check.PACKAGE,
        "body_sha256": check.BACKBONE,
        "tokenizer_sha256": ev.stock.TOKENIZER,
        "token_map_sha256": ev.stock.VOCAB_MAP,
        "gpu_layers": 99,
        "threads": 8,
        "selection_sha256": None,
        "metal_graph": False,
        "bridge_sha256": "1" * 64,
        "libraries": {name: "2" * 64 for name in ev.LIBRARIES},
    }
    losses = torch.zeros((2, 3))
    ev.save_scores(a, "dev", ids, losses, metadata)
    metadata["libraries"]["llama"] = "3" * 64
    if change in {"manifest", "body"}:
        metadata[f"{change}_sha256"] = "4" * 64
    elif change == "nll":
        losses[0, 0] = 0.125
    elif change == "signed_zero":
        losses[0, 0] = -0.0
    ev.save_scores(b, "dev", ids.flip(0) if change == "ids" else ids, losses, metadata)
    if change in {"manifest", "body", "ids"}:
        with pytest.raises(ValueError):
            check.dev(a, b, tmp_path)
        return
    result = check.dev(a, b, tmp_path)
    assert result["nll_bit_exact"] == (change == "none")
    assert result["delta_nll"] == pytest.approx(0.125 / 6 if change == "nll" else 0.0)
    assert result["max_abs_token_nll_delta"] == (0.125 if change == "nll" else 0.0)


def test_cached_logits_require_complete_finite_documents(tmp_path, monkeypatch):
    import struct

    monkeypatch.setattr(check, "VOCAB", 3)
    monkeypatch.setattr(check, "CACHED_ROWS", 2)
    ref, new = tmp_path / "baseline", tmp_path / "candidate"
    x = struct.pack("<3f", 0, 2, 1)
    ref.write_bytes(x + x)
    for invalid in (b"", x, x + struct.pack("<3f", 0, 2, float("nan"))):
        new.write_bytes(invalid)
        with pytest.raises(ValueError):
            check.cached(ref, new)
    new.write_bytes(x + x)
    comparison = check.cached(ref, new)
    assert comparison["bit_exact"] and comparison["positions"] == 2
    assert comparison["baseline_sha256"] == hashlib.sha256(x + x).hexdigest()
    new.write_bytes(x + struct.pack("<3f", -0.0, 2, 3))
    result = check.cached(ref, new)
    assert result["differing_logits"] == 2 and result["greedy_changes"] == 1
    assert result["max_abs_delta"] == 2.0 and not result["bit_exact"]


@pytest.mark.parametrize("enabled", [False, True])
def test_hybrid_backend_opt_in(tmp_path, monkeypatch, enabled):
    from scripts import build_qwen4_server as build

    commands = []
    monkeypatch.setattr(build.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(build.platform, "machine", lambda: "arm64")

    def prepare(checkout, output, *, metal_hybrid, metal_experts):
        assert metal_hybrid is enabled and not metal_experts
        return output / "src", {}

    monkeypatch.setattr(build, "prepare", prepare)
    monkeypatch.setattr(build, "digest", lambda path: "0" * 64)
    monkeypatch.setattr(
        build.subprocess, "run", lambda cmd, check: commands.append(list(map(str, cmd)))
    )
    build.build(tmp_path, tmp_path, 2, metal_hybrid=enabled)
    assert ("-DGGML_METAL=ON" in commands[0]) is enabled
    assert ("-DRQ4_METAL_EXPERTS=ON" in commands[0]) is enabled
    assert (commands[-1][0] == "clang++") is enabled
    if enabled:
        assert commands[-1][-1] == str(tmp_path / "build/bin/score")
        assert any(p.endswith("/qwen4_recovery_score.cpp") for p in commands[-1])
    else:
        assert "-DGGML_METAL=OFF" in commands[0]
