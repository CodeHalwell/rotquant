"""Decode diagnostics using real tiny Qwen4 caches and synthetic CUDA timestamps."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("safetensors")

from scripts import qwen4_speed_profile as speed


def _event(name, kind, start, duration, device=0):
    types = torch.autograd.DeviceType
    return SimpleNamespace(
        name=lambda: name,
        activity_type=lambda: kind,
        start_ns=lambda: start,
        duration_ns=lambda: duration,
        device_index=lambda: device,
        device_type=lambda: types.CPU if kind == "cuda_runtime" else types.CUDA,
    )


def test_overlapping_streams_separate_gpu_idle_and_cpu_launch_gaps():
    events = [
        _event("cudaLaunchKernel", "cuda_runtime", 0, 10_000),
        _event("cudaLaunchKernelExC", "cuda_runtime", 310_000, 30_000),
        _event("cudaStreamSynchronize", "cuda_runtime", 10_000, 20_000),
        _event("routed", "kernel", 500_000, 100_000),
        _event("routed", "concurrent_kernel", 100_000, 100_000),
        _event("copy", "gpu_memcpy", 160_000, 140_000),
        _event("other_gpu", "kernel", 0, 500_000, device=1),
        _event("annotation", "gpu_user_annotation", 0, 1_000_000),
    ]
    result = speed._summary(events, 0, 2)
    json.dumps(result, allow_nan=False)
    assert result["available"] and result["kernel_launches_per_token"] == 1
    assert result["top_kernels"] == [
        {"name": "routed", "calls": 2, "ms_per_token": 0.1, "mean_us": 100}
    ]
    assert result["launch_api_calls"] == 2
    assert result["cpu_launches"]["gap_ms_per_token"] == 0.15
    assert result["gpu"]["busy_ms_per_token"] == 0.15
    assert result["gpu"]["gap_ms_per_token"] == 0.1
    assert result["gpu"]["longest_gap_us"] == 200
    assert result["gpu"]["gaps_over_100us"] == 1
    assert speed._summary([], 0, 2)["available"] is False


def test_custom_fusion_counts_include_short_kernels_only_on_the_current_device():
    events = [_event(f"slow{i}", "kernel", 500 * i, 400) for i in range(20)]
    events.extend(
        [
            _event("_safe_products", "kernel", 11_000, 10),
            _event("_safe_products", "kernel", 12_000, 10, device=1),
            _event("_safe_sum", "concurrent_kernel", 12_000, 10),
            _event("_safe_sum", "gpu_user_annotation", 13_000, 10),
            _event("_stage_selected", "kernel", 14_000, 10),
        ]
    )
    report = speed._summary(events, 0, 1)
    assert report["pointwise_fusion_calls"] == {"_safe_products": 1, "_safe_sum": 1}
    assert report["staging_calls"] == 1
    assert all(k["name"].startswith("slow") for k in report["top_kernels"])


def test_cupti_unavailable_keeps_module_results_but_model_errors_propagate(monkeypatch):
    monkeypatch.setattr(torch.profiler, "kineto_available", lambda: False)
    assert not speed._trace(None, None, 4, [])["available"]
    monkeypatch.setattr(torch.profiler, "kineto_available", lambda: True)
    monkeypatch.setattr(
        torch.profiler, "supported_activities", lambda: [torch.profiler.ProfilerActivity.CUDA]
    )
    monkeypatch.setattr(torch.profiler, "profile", lambda **kw: nullcontext())

    def fail(*a):
        raise RuntimeError("CUPTI unavailable")

    monkeypatch.setattr(speed, "_decode", fail)
    assert speed._trace(None, None, 4, []) == {"available": False, "reason": "CUPTI unavailable"}

    def bad_model(*a):
        raise RuntimeError("cache failed")

    monkeypatch.setattr(speed, "_decode", bad_model)
    with pytest.raises(RuntimeError, match="cache failed"):
        speed._trace(None, None, 4, [])


@pytest.fixture
def example(monkeypatch):
    from test_qwen4_full_context import CONFIG, IDS, qwen

    from scripts.optimise_qwen4_full import _Adapter
    from scripts.qwen4_full_context import _TextLM

    monkeypatch.setattr(speed.metrics, "_LAYERS", 4)
    monkeypatch.setattr(speed.metrics, "_VOCAB", CONFIG["vocab_size"])
    cfg = qwen.Qwen4MoeTextConfig(**CONFIG, attn_implementation="eager")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(26)
        base = qwen.Qwen4MoeForCausalLM(cfg)
    model = _TextLM(base.model, base.lm_head)
    for layer in model.text.layers:
        layer.mlp = _Adapter(layer.mlp)
    return model.eval(), IDS[0]


@pytest.fixture
def fake_clock(monkeypatch):
    ticks = iter(range(10_000))
    stream = SimpleNamespace(synchronize=lambda: None)

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self, current):
            assert current is stream
            self.tick = next(ticks)

        def elapsed_time(self, other):
            return float(other.tick - self.tick)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)


@torch.inference_mode()
def test_real_cache_updates_exclude_prefill_and_do_not_double_count_ple(example, fake_clock):
    model, prompt = example
    original = speed._decode(model, prompt, 4, nullcontext())
    spans = []
    observed = speed._decode(model, prompt, 4, speed._record(model, 4, spans))
    assert observed["generated_ids"] == original["generated_ids"]
    assert observed["cache"] == original["cache"]
    assert observed["cache"]["length"] == len(prompt) + 4
    result = speed._groups(spans, 4)
    groups = result["groups"]
    assert groups["recurrent_attention"]["calls"] == 12
    assert groups["dense_attention"]["calls"] == groups["output_head"]["calls"] == 4
    assert groups["routed_and_shared"]["calls"] == 16
    assert groups["hyper_connections"]["calls"] == 36
    assert groups["ple_table"]["ms_per_token"] == 1
    assert groups["ple_other"]["ms_per_token"] == 2
    assert sum(group["percent"] for group in groups.values()) == pytest.approx(100)
    assert all(not m._forward_hooks and not m._forward_pre_hooks for _, m in speed._modules(model))


def test_failed_decode_removes_all_hooks(example, fake_clock):
    model, prompt = example
    with pytest.raises(RuntimeError, match="synthetic"), speed._record(model, 4, []):
        raise RuntimeError("synthetic")
    assert all(not m._forward_hooks and not m._forward_pre_hooks for _, m in speed._modules(model))
    with pytest.raises(ValueError, match="CUDA"):
        speed.profile(model, prompt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_decode_profile(example):
    model, prompt = example
    result = speed.profile(model.cuda(), prompt.cuda(), updates=4)
    json.dumps(result, allow_nan=False)
    assert result["unhooked"]["cache"]["length"] == len(prompt) + 4
    assert result["cuda_events"]["groups"]["output_head"]["calls"] == 4
    if result["profiler"]["available"]:
        assert result["profiler"]["kernel_launches_per_token"] > 0
