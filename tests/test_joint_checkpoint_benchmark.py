"""Benchmark controls, graph cache ownership and single-token continuation parity."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from scripts import bench_joint_checkpoint as bench


def _hybrid():
    tf = pytest.importorskip("transformers.models.qwen3_5")
    config = tf.Qwen3_5TextConfig(
        vocab_size=257,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=256,
        tie_word_embeddings=True,
        eos_token_id=256,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = tf.Qwen3_5ForCausalLM(config).eval()
    model._rotquant_cache_policy = "fp16"
    return model


def _cpu_capture(part, x, cache):
    # Keep the original cache reference for every later request, as the
    # recorded CUDA kernels keep their original tensor addresses.
    part.input = x.clone()

    def replay():
        part.output = part._forward(part.input, cache)

    part.graph = SimpleNamespace(replay=replay)


@torch.inference_mode()
def test_graph_cross_request_cache_rebinding_and_cleanup(monkeypatch):
    model = _hybrid()
    graphs = bench._DecoderGraphs(model)
    assert len(graphs.parts) == 2
    monkeypatch.setattr(bench._GraphPart, "_capture", _cpu_capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: None)
    for offset in (0, 97):
        ids = (torch.arange(bench.PROMPT + bench.UPDATES)[None, :] + offset) % 256
        _, reference = bench._run(model, ids, [], "tuned")
        stats, values = bench._run(model, ids, [], "graphs", graphs=graphs)
        assert values.shape == (1 + bench.UPDATES, 257)
        assert bench._difference(values, reference)["bitwise_equal"]
        assert stats["graph_replays"] == len(graphs.parts) * bench.UPDATES
        assert all(part.module.forward == part.eager for part in graphs.parts)
        assert all(part.request_cache is None for part in graphs.parts)
    with pytest.raises(RuntimeError, match="test failure"), graphs.active():
        raise RuntimeError("test failure")
    assert all(part.module.forward == part.eager for part in graphs.parts)


def test_graph_checks_legacy_recurrent_length_via_current_hybrid_cache():
    graphs = bench._DecoderGraphs(_hybrid())
    layer = SimpleNamespace(
        record_past=False, number_of_states=1, has_previous_state={0: True},
        conv_states={0: torch.ones(1)}, recurrent_states={0: torch.ones(1)},
    )
    cache = SimpleNamespace(layers=[layer], get_seq_length=lambda: 7)
    with graphs.active():
        for part in graphs.parts:
            if part.index is not None:
                part._bind(cache)
            part.replays = 1
        assert graphs.check(prompt=6, updates=1) == len(graphs.parts)
        with pytest.raises(RuntimeError, match="cache did not advance"):
            graphs.check(prompt=7, updates=1)


def test_optional_comparisons_and_unchanged_defaults(monkeypatch):
    assert bench._modes(False, False, None, False) == ["baseline", "tuned", "replay"]
    with pytest.raises(ValueError, match="--previous"):
        bench._modes(False, True, None, False)
    monkeypatch.delitem(bench.entropy_cuda.VARIANTS, "previous", raising=False)
    with pytest.raises(ValueError, match="previous entropy"):
        bench._modes(True, False, None, False)
    monkeypatch.setitem(bench.entropy_cuda.VARIANTS, "previous", -2)
    modes = bench._modes(True, True, "w6", True)
    assert modes == ["previous", "tuned", "head", "graphs", "replay"]
    reports, logits = {}, {}
    for i, mode in enumerate(modes, 1):
        reports[mode] = {
            "rounds": [
                {"prefill_tokens_per_second": 100, "decode_tokens_per_second": i * k}
                for k in (1, 3, 8)
            ]
        }
        logits[mode] = [torch.zeros((9, 5)) for _ in range(3)]
    logits["graphs"][0][1, 4] = 1
    report = bench._summarize(SimpleNamespace(_rotquant_cache_policy="fp16"), [], reports, logits)
    assert report["graphs_speedup_over_previous"]["decode"] == 4
    assert report["graphs_speedup_over_head"]["decode"] == pytest.approx(4 / 3)
    comparison = report["comparisons"]["graphs_vs_tuned"]
    assert comparison["prefill"]["bitwise_equal"]
    assert comparison["decode"]["top1_agreement"] == pytest.approx(23 / 24)
    assert comparison["all"]["max_abs"] == 1
    assert comparison["all"]["mean_abs"] == pytest.approx(1 / 135)
    assert not comparison["all"]["bitwise_equal"]
    json.dumps(report, allow_nan=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
@pytest.mark.parametrize("extended", [False, True])
@torch.inference_mode()
def test_cuda_whole_hybrid_graph_replay(monkeypatch, extended):
    if not bench.entropy_cuda._nvcc() or torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("requires nvcc and SM75")
    from rotquant.rate_gptq import fit_rate_gptq

    monkeypatch.setenv("ROTQUANT_DISABLE_FAST_HADAMARD", "1")
    model = _hybrid().half()
    calibration = torch.randn(48, 128, generator=torch.Generator().manual_seed(8))
    for layer in model.model.layers:
        raw = fit_rate_gptq(layer.mlp.gate_proj, calibration, bits=4, seed=13)
        layer.mlp.gate_proj = bench.EntropyLinear.from_linear(raw)
    model.cuda().eval()
    ids = torch.arange(bench.PROMPT + bench.UPDATES, device="cuda")[None, :]
    layers = [m for m in model.modules() if isinstance(m, bench.EntropyLinear)]
    graphs = bench._DecoderGraphs(model, projections=extended, precompute_pairs=extended)
    prep = bench._prepare_graphs(model, ids, layers, graphs, None)
    assert prep["recurrent_blocks"] == 1
    _, expected = bench._run(model, ids + 7, layers, "tuned")
    measured, actual = bench._run(model, ids + 7, layers, "graphs", graphs=graphs)
    assert measured["graph_replays"] == (6 if extended else 2) * bench.UPDATES
    assert bench._difference(actual, expected)["bitwise_equal"]


@torch.inference_mode()
def test_fused_probe_rebinds_for_different_prompt_and_update_count(monkeypatch):
    model = _hybrid()
    graphs = bench._DecoderGraphs(model)
    monkeypatch.setattr(bench._GraphPart, "_capture", _cpu_capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: None)
    ids = torch.arange(bench.PROMPT + bench.UPDATES)[None, :]
    bench._run(model, ids, [], "graphs", graphs=graphs)
    check = bench._fused_check(model, (ids[:, :64], 265.0), graphs, None)
    assert check["graph_replays"] == 16 * len(graphs.parts)
    assert check["prompt_tokens"] == 48
    assert check["bitwise_equal_to_previous"]
    assert check["increase"] == check["perplexity"] / 265.0 - 1
    with pytest.raises(RuntimeError, match="incomplete"):
        graphs.check()


def test_locked_continuation_rejects_mismatched_checkpoint(tmp_path):
    args = SimpleNamespace(model=tmp_path / "model", data=tmp_path / "data.json")
    report = {
        "export": {"manifest_sha256": "first"},
        "runtime": {"policy": "fp16"},
        "reference_probe": {"prompt_tokens": 2032, "decode_tokens": 16, "perplexity": 5},
    }
    (tmp_path / "report.json").write_text(json.dumps(report))
    args.data.write_text(
        json.dumps({"documents": {"long_test": [{"input_ids": list(range(2048))}]}})
    )
    with pytest.raises(ValueError, match="locked"):
        bench._locked_continuation(args, "second")
    tokens, reference = bench._locked_continuation(args, "first")
    assert tokens.shape == (1, 2048) and reference == 5


@torch.inference_mode()
def test_greedy_uses_logits_instead_of_supplied_suffix(monkeypatch):
    model = _hybrid()
    graphs = bench._DecoderGraphs(model, projections=True)
    monkeypatch.setattr(bench._GraphPart, "_capture", _cpu_capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: None)
    ids = torch.arange(bench.PROMPT + bench.UPDATES)[None, :]
    calls = []
    hook = model.register_forward_pre_hook(
        lambda m, args, kw: calls.append(kw["input_ids"].tolist()), with_kwargs=True
    )
    result = bench._greedy(model, ids, graphs, None, 10, 2)
    hook.remove()
    assert len(calls) == 44
    for request in range(4):
        idx = request * 11
        assert calls[idx] == ids[:, : bench.PROMPT].tolist()
        assert [item[0][0] for item in calls[idx + 1 : idx + 11]] == result["generated_ids"]
    assert result["all_logits_bitwise_equal"]
    assert result["rounds"]["graphs"][1]["graph_replays"] == 60
