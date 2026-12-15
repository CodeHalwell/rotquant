"""Diagnostic CUDA decode attribution, independent of the Qwen4 throughput benchmark."""

from __future__ import annotations

import time
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext

import torch

from scripts import qwen4_full_metrics as metrics


def _modules(model):
    text = model.text
    yield "embedding", text.embed_tokens
    yield "rotary", text.rotary_emb
    for layer in text.layers:
        # The adapter owns the router, packed expert dispatch and shared branch.
        yield "routed_and_shared", layer.mlp
        if layer.layer_type == "linear_attention":
            yield "recurrent_attention", layer.linear_attn
        else:
            yield "dense_attention", layer.self_attn
        yield "hyper_connections", layer.attn_hyper_connection
        yield "hyper_connections", layer.mlp_hyper_connection
        if layer.ple is not None:
            yield "ple_other", layer.ple
            yield "ple_table", layer.ple.ple_embedding.ngram_embedding
    yield "hyper_connections", text.hyper_connection_mixer
    yield "output_head", model.lm_head


@contextmanager
def _record(model, updates, spans):
    modules = list(_modules(model))
    stream = torch.cuda.current_stream()
    # Force lazy CUDA event allocation *before* recording decode latency.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2 + 2 * len(modules) * updates)]
    for event in events:
        event.record(stream)
    pool = iter(events)
    pending = []

    def before(module, args):
        start = next(pool)
        start.record(stream)
        pending.append((module, start))

    def after(module, args, output):
        end = next(pool)
        end.record(stream)
        owner, start = pending.pop()
        if owner is not module:
            raise RuntimeError("Unexpected nested module calls")
        spans.append((labels[module], start, end))

    labels = {module: name for name, module in modules}
    with ExitStack() as stack:
        for module in labels:
            stack.callback(module.register_forward_pre_hook(before).remove)
            stack.callback(module.register_forward_hook(after).remove)
        start, end = next(pool), next(pool)
        stream.synchronize()
        start.record(stream)
        yield
        end.record(stream)
        if pending or len(spans) != updates * len(modules):
            raise RuntimeError("Incomplete Qwen4 module trace")
        spans.append(("total", start, end))


def _groups(spans, updates):
    duration, calls = Counter(), Counter()
    for name, start, end in spans:
        duration[name] += start.elapsed_time(end)
        calls[name] += 1
    total = duration.pop("total")
    # The table is nested under PLE. All other timed modules are disjoint.
    if "ple_other" in duration:
        duration["ple_other"] -= duration["ple_table"]
    duration["other"] = total - sum(duration.values())
    return {
        "scope": "Stream elapsed time includes host dispatch stalls and event overhead. "
        "Other includes greedy sampling, masks, residual additions and gaps between modules.",
        "ms_per_token": total / updates,
        "groups": {
            key: {"calls": calls[key], "ms_per_token": ms / updates, "percent": 100 * ms / total}
            for key, ms in duration.most_common()
        },
    }


def _decode(model, prompt, updates, scope):
    logits, cache = metrics._forward(model, prompt, use_cache=True)
    tokens = []
    torch.cuda.synchronize()
    with scope:
        start = time.perf_counter()
        for _ in range(updates):
            token = logits[-1].argmax().reshape(1)
            tokens.append(token)
            del logits
            logits, cache = metrics._forward(model, token, cache, use_cache=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    generated = torch.cat(tokens)
    if not torch.isfinite(logits).all():
        raise RuntimeError("Nonfinite decode output")
    state = metrics._check_cache(cache, torch.cat([prompt, generated]))
    return {
        "ms_per_token": elapsed * 1000 / updates,
        "tokens_per_second": updates / elapsed,
        "generated_ids": generated.tolist(),
        "cache": state,
    }


def _timeline(intervals, updates):
    """Use the union of activity intervals so concurrent streams count once."""
    if not intervals:
        return None
    intervals.sort()
    first, last = intervals[0]
    gaps = []
    for start, end in intervals[1:]:
        if start > last:
            gaps.append(start - last)
        last = max(last, end)
    span = last - first
    idle = sum(gaps)
    return {
        "span_ms_per_token": span / (updates * 1e6),
        "busy_ms_per_token": (span - idle) / (updates * 1e6),
        "gap_ms_per_token": idle / (updates * 1e6),
        "longest_gap_us": max(gaps, default=0) / 1000,
        "gaps_over_100us": sum(gap > 100_000 for gap in gaps),
    }


def _top(duration, count, updates):
    return [
        {
            "name": name[:250],
            "calls": count[name],
            "ms_per_token": ns / (updates * 1e6),
            "mean_us": ns / (count[name] * 1000),
        }
        for name, ns in duration.most_common(20)
    ]


def _gpu_kind(event, device_index):
    if event.device_index() != device_index:
        return None
    kind = event.activity_type().lower()
    if "kernel" in kind:
        return "kernel"
    if "memcpy" in kind or "memset" in kind:
        return "memory"
    return None


def _summary(events, device_index, updates):
    gpu, launches = [], []
    kernels, counts, runtime, calls = Counter(), Counter(), Counter(), Counter()
    for event in events:
        name = event.name()
        start, duration = event.start_ns(), event.duration_ns()
        window = (start, start + duration)
        if event.device_type() == torch.autograd.DeviceType.CUDA:
            kind = _gpu_kind(event, device_index)
            if kind == "kernel":
                kernels[name] += duration
                counts[name] += 1
            if kind:
                gpu.append(window)
        elif name.startswith(("cuda", "cuLaunch")):
            runtime[name] += duration
            calls[name] += 1
            if "LaunchKernel" in name:
                launches.append(window)
    if not kernels:
        return {"available": False, "reason": "No CUDA kernel activity from CUPTI"}
    return {
        "available": True,
        "scope": "Separate Kineto pass. GPU gaps are between kernels or memory operations. "
        "CPU gaps are between launch API calls and can include other work or synchronization.",
        "kernel_launches": counts.total(),
        "kernel_launches_per_token": counts.total() / updates,
        "single_token_kernels": {
            name: n
            for name, n in counts.items()
            if name.startswith(("_update", "_read_rows"))
            or "delta<" in name
            or "joint_update<" in name
            or "normalize(" in name
            or "products<" in name
        },
        # These small kernels rarely appear in the top twenty by duration.
        "pointwise_fusion_calls": {
            name: n
            for name, n in counts.items()
            if name.startswith(("_safe_products", "_safe_sum"))
        },
        "staging_calls": sum(n for name, n in counts.items() if name.startswith("_stage_selected")),
        "launch_api_calls": len(launches),
        "gpu": _timeline(gpu, updates),
        "cpu_launches": _timeline(launches, updates),
        "top_kernels": _top(kernels, counts, updates),
        "top_cuda_api": _top(runtime, calls, updates),
    }


def _trace(model, prompt, updates, expected):
    # CUDA-only Kineto includes CUDA runtime calls without materializing a large
    # PyTorch operator tree. Read raw events to include external packed kernels.
    activity = torch.profiler.ProfilerActivity.CUDA
    if (
        not torch.profiler.kineto_available()
        or activity not in torch.profiler.supported_activities()
    ):
        return {"available": False, "reason": "CUDA profiling unsupported in this PyTorch build"}
    try:
        profiler = torch.profiler.profile(activities=[activity])
        result = _decode(model, prompt, updates, profiler)
        trace = getattr(profiler.profiler, "kineto_results", None)
        if trace is None:
            return {"available": False, "reason": "No Kineto trace"}
        summary = _summary(trace.events(), prompt.device.index, updates)
    except (RuntimeError, AssertionError, AttributeError) as exc:
        if not any(s in str(exc).lower() for s in ("profiler", "kineto", "cupti", "activity_type")):
            raise
        return {"available": False, "reason": str(exc)[:250]}
    if result["generated_ids"] != expected:
        raise RuntimeError("Profiler changed greedy tokens")
    return summary


@torch.inference_mode()
def profile(model, prompt, updates=8):
    """Diagnose batch-one greedy generation on a fresh cache for each pass."""
    if model.training or type(updates) is not int or not 1 <= updates <= 8:
        raise ValueError("Expected an evaluation model and 1 to 8 decode steps")
    if not prompt.is_cuda or prompt.dtype != torch.long or prompt.ndim != 1 or not prompt.numel():
        raise ValueError("Expected a nonempty 1-D CUDA int64 prompt")
    with torch.cuda.device(prompt.device), torch.autocast("cuda", enabled=False):
        _decode(model, prompt, updates, nullcontext())
        normal = _decode(model, prompt, updates, nullcontext())
        spans = []
        timed = _decode(model, prompt, updates, _record(model, updates, spans))
        if timed["generated_ids"] != normal["generated_ids"]:
            raise RuntimeError("Event hooks changed greedy tokens")
        return {
            "diagnostic_only": True,
            "device": torch.cuda.get_device_name(),
            "prompt_tokens": len(prompt),
            "updates": updates,
            "unhooked": normal,
            "cuda_events": _groups(spans, updates),
            "profiler": _trace(model, prompt, updates, normal["generated_ids"]),
        }
