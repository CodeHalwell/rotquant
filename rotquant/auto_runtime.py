"""Batch-one cache planning and bounded, teacher-forced runtime measurements."""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable
from contextlib import nullcontext

import torch

from .eval.kv_cache import _decode_parameters, _iter_cache_tensors, _iter_tensors, _output_cache
from .kv_adaptive import AdaptiveKVConfig
from .kv_cache import KVQuantConfig

_PACKED = KVQuantConfig(bits=4, group_size=64, sink_tokens=4, recent_window=32)
_ADAPTIVE = AdaptiveKVConfig(target_bits=3.0, group_size=64, sink_tokens=4, recent_window=32)
_QWEN = ("qwen3_5", "qwen3_5_text")


def _get(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def _positive(value):
    return type(value) is int and value > 0


def _dtype(config):
    if hasattr(config, "dtype"):  # Avoid Transformers' deprecated torch_dtype property.
        return config.dtype
    return _get(config, "dtype") or _get(config, "torch_dtype")


def _context_limit(text):
    return _get(text, "max_position_embeddings", _get(text, "n_positions"))


def _gdn_bytes(config, scalar_bytes):
    keys = _get(config, "linear_num_key_heads")
    values = _get(config, "linear_num_value_heads")
    k = _get(config, "linear_key_head_dim")
    v = _get(config, "linear_value_head_dim")
    kernel = _get(config, "linear_conv_kernel_dim")
    if not all(map(_positive, (keys, values, k, v, kernel))):
        return None
    # Qwen3.5 Gated DeltaNet uses FP32 recurrent state, a convolution ring
    # in the execution dtype and (on recent Transformers) an int64 counter.
    conv = (2 * keys * k + values * v) * kernel * scalar_bytes
    return values * k * v * max(4, scalar_bytes) + conv + 8


def estimate_cache(config, context_length: int, kv_cache: str) -> dict:
    """Conservative resident tensor bytes for one sequence after decode.

    The fp16 policy means the model's default dense cache. Budget wider
    activations if explicitly declared. Unknown layouts have no size estimate.
    """
    if not _positive(context_length):
        raise ValueError("context_length must be a positive integer")
    if kv_cache not in ("auto", "fp16", "k4v4", "adaptive"):
        raise ValueError("kv_cache must be auto, fp16, k4v4 or adaptive")
    text = _get(config, "text_config") or config
    kind = _get(text, "model_type", _get(config, "model_type"))
    qwen = kind in _QWEN
    caveats = ["Retained batch-one cache only. Excludes model, activations and allocator overhead."]
    result = {
        "policy": "fp16",
        "estimated": True,
        "context_length": context_length,
        "cache_bytes": None,
        "kv_bytes": None,
        "recurrent_bytes": None,
        "fp16_cache_bytes": None,
        "k4v4_cache_bytes": None,
        "caveats": caveats,
    }

    def unknown(reason):
        if kv_cache in ("k4v4", "adaptive"):
            raise ValueError(f"{kv_cache} unavailable: {reason}")
        return dict(result, reason=reason, capacity_known=False)

    limit = _context_limit(text)
    if _positive(limit) and context_length > limit:
        return unknown(f"context_length exceeds the configured {limit} positions")
    # Gemma 4 changes the head dimensions between local and global attention.
    # HF rejects global reads of per-layer fields. Some layers also reuse KV.
    if kind in ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"):
        return unknown("Gemma 4 requires a per-layer estimate for global, sliding and shared KV")
    layers = _get(text, "num_hidden_layers", _get(text, "n_layer"))
    heads = _get(text, "num_attention_heads", _get(text, "n_head"))
    kv_heads = _get(text, "num_key_value_heads", heads)
    if not all(map(_positive, (layers, heads, kv_heads))) or heads % kv_heads:
        return unknown("Missing or inconsistent attention layer/head counts")
    dim = _get(text, "head_dim")
    hidden = _get(text, "hidden_size", _get(text, "n_embd"))
    if dim is None and _positive(hidden) and hidden % heads == 0:
        dim = hidden // heads
    if (
        not _positive(dim)
        or _get(text, "kv_lora_rank") is not None
        or _get(text, "global_head_dim", dim) not in (dim, None)
        or _get(config, "is_encoder_decoder", False)
    ):
        return unknown("Unsupported cache dimensions or architecture")

    types = _get(text, "layer_types")
    if types is None:
        if qwen:
            interval = _get(text, "full_attention_interval", 4)
            if not _positive(interval):
                return unknown("Invalid full-attention interval")
            full = layers // interval
        else:
            full = layers
    else:
        supported = ("full_attention", "sliding_attention", "chunked_attention")
        if qwen:
            supported += ("linear_attention",)
        if (
            not isinstance(types, (list, tuple))
            or len(types) != layers
            or any(t not in supported for t in types)
        ):
            return unknown("Unsupported or incomplete cache layer types")
        full = layers - types.count("linear_attention")
    if not full:
        return unknown("No KV attention layers")
    windowed = (
        sum(t in ("sliding_attention", "chunked_attention") for t in types)
        if types
        else full
        if _get(text, "sliding_window")
        else 0
    )
    if windowed:
        caveats.append(
            "Windowed layers budget the full prefix, including potentially pinned views."
        )
    dtype = _dtype(text) or _dtype(config)
    if dtype is None:
        caveats.append("No execution dtype declared. Assumes 16-bit KV and convolution state.")
    scalar = {"float32": 4, "float64": 8}.get(str(dtype).removeprefix("torch."), 2)
    recurrent = 0
    if layers > full:
        per_layer = _gdn_bytes(text, scalar)
        if per_layer is None:
            return unknown("Incomplete recurrent cache dimensions")
        recurrent = (layers - full) * per_layer

    dense_token = 2 * kv_heads * dim * scalar
    # Each sliding window also retains an int64 length tensor.
    dense = full * context_length * dense_token + windowed * 8
    packed = None
    backend = _get(text, "_attn_implementation", _get(config, "_attn_implementation"))
    if qwen and not windowed and backend in (None, "sdpa", "eager") and kv_heads * dim % 8 == 0:
        exact = min(context_length, _PACKED.sink_tokens + _PACKED.recent_window)
        # Two four-bit codes per channel, two FP16 scales per group.
        groups = (dim + _PACKED.group_size - 1) // _PACKED.group_size
        middle = (context_length - exact) * kv_heads * (dim + 4 * groups)
        # Two int8 diagonals and separate FP32 Gaussian grids + thresholds.
        # CPU grids may share backing storage.
        metadata = 2 * dim + 2 * (16 + 15) * 4
        packed = full * (exact * dense_token + middle + metadata)
    elif kv_cache == "k4v4":
        raise ValueError("k4v4 requires supported Qwen3.5 full attention with SDPA or eager")

    adaptive = kv_cache == "adaptive"
    use_packed = kv_cache in ("k4v4", "adaptive") or (
        kv_cache == "auto" and packed is not None and packed < dense
    )
    chosen = packed if use_packed else dense
    settings = _ADAPTIVE if adaptive else _PACKED
    params = {
        "bits": settings.bits,
        "group_size": settings.group_size,
        "sink_tokens": settings.sink_tokens,
        "recent_window": settings.recent_window,
    }
    if adaptive:
        if packed is None or kv_heads * dim % 32:
            raise ValueError("adaptive requires Qwen3.5 SDPA or eager and 32-aligned KV rows")
        # The per-stream cap is respected on all full pages combined and
        # separately on every partial page, including future decode writes.
        exact = min(context_length, settings.sink_tokens + settings.recent_window)
        groups = (dim + settings.group_size - 1) // settings.group_size
        code_bytes = math.ceil(2 * settings.target_bits * dim * kv_heads / 8)
        middle = (context_length - exact) * (code_bytes + kv_heads * 4 * groups)
        metadata = 2 * dim + sum(2 * (1 << b) - 1 for b in (2, 3, 4)) * 4
        chosen = full * (exact * dense_token + middle + metadata)
        params.update(
            target_bits=settings.target_bits,
            sample_tokens=settings.sample_tokens,
            probe_queries=settings.probe_queries,
        )
        caveats.append("Adaptive KV reserves the code budget. Actual widths depend on prefill.")
    if kv_cache != "auto":
        reason = "Explicit cache policy"
    elif packed is None:
        reason = "Rotated k4v4 unsupported for this layout or backend"
    else:
        reason = "Smaller estimated cache" if use_packed else "No estimated saving from k4v4"
    return dict(
        result,
        policy="adaptive" if adaptive else "k4v4" if use_packed else "fp16",
        capacity_known=True,
        packed_qwen_cache=params if use_packed else None,
        reason=reason,
        kv_bytes=chosen,
        cache_bytes=chosen + recurrent,
        fp16_cache_bytes=dense + recurrent,
        recurrent_bytes=recurrent,
        k4v4_cache_bytes=None if packed is None else packed + recurrent,
        dense_scalar_bytes=scalar,
        kv_layers=full,
        recurrent_layers=layers - full,
    )


def _cache_choices(config, settings):
    if settings.kv_cache != "auto":
        return [estimate_cache(config, settings.context_length, settings.kv_cache)]
    dense = estimate_cache(config, settings.context_length, "fp16")
    if not settings.joint:
        preferred = estimate_cache(config, settings.context_length, "auto")
        return [dense, preferred] if preferred["policy"] != "fp16" else [preferred]
    plans = [dense]
    if dense["k4v4_cache_bytes"] is not None:
        plans.append(estimate_cache(config, settings.context_length, "k4v4"))
        try:
            plans.append(estimate_cache(config, settings.context_length, "adaptive"))
        except ValueError:
            # Four-bit KV only requires eight aligned channels per token.
            # The two-bit pages in an adaptive cache require 32.
            pass
    return plans


def choose_cache_plan(config, settings) -> dict:
    """Optimistic allocation for planning. Auto still needs a paired replay."""
    if not getattr(settings, "joint", False):
        return estimate_cache(config, settings.context_length, settings.kv_cache)
    plans = _cache_choices(config, settings)
    if len(plans) == 1:
        return plans[0]
    smallest = min(plans, key=lambda plan: plan["cache_bytes"])
    return dict(smallest, reason="Smallest supported estimate before cache selection")


def _dense_storage(cache):
    tensors = _iter_cache_tensors(cache) if hasattr(cache, "layers") else _iter_tensors(cache)
    storages = {}
    dtypes = set()
    for tensor in tensors:
        storage = tensor.untyped_storage()
        storages[tensor.device, storage.data_ptr()] = storage.nbytes()
        if tensor.is_floating_point():
            dtypes.add(str(tensor.dtype))
    total = sum(storages.values())
    if not total:
        raise RuntimeError("could not measure retained cache storage")
    return {"total": total, "floating_dtypes": sorted(dtypes)}


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _replay(model, ids, prompt, policy, check_budget):
    check_budget()
    device = ids.device
    cuda = device.type == "cuda"
    _synchronize(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
    context = nullcontext()
    if policy in ("k4v4", "adaptive"):
        from .kv_runtime import (
            RotatedKVLayer,
            cache_precision,
            cache_storage_bytes,
            packed_qwen_cache,
        )

        settings = _ADAPTIVE if policy == "adaptive" else _PACKED
        context = packed_qwen_cache(model, settings)
    keyword, positions = _decode_parameters(model)
    params = inspect.signature(model.forward).parameters
    options = {"use_cache": True}
    if "return_dict" in params:
        options["return_dict"] = True
    if "logits_to_keep" in params:
        options["logits_to_keep"] = 1
    mask = torch.ones_like(ids)
    positions = positions and _get(model.config, "model_type") in (*_QWEN, "qwen3_5_moe")
    absolute = torch.arange(ids.size(1), device=device)[None, :] if positions else None
    logits = []
    elapsed = []
    with context as initial:
        cache = initial
        start = 0
        for stop in range(prompt, ids.size(1) + 1):
            check_budget()
            if cache is not None:
                options[keyword] = cache
            if absolute is not None:
                options["position_ids"] = absolute[:, start:stop]
            _synchronize(device)
            begin = time.perf_counter()
            output = model(input_ids=ids[:, start:stop], attention_mask=mask[:, :stop], **options)
            _synchronize(device)
            elapsed.append(time.perf_counter() - begin)
            cache = _output_cache(output)
            if initial is not None and cache is not initial:
                raise RuntimeError("model did not use the supplied packed cache")
            # Avoid retaining prompt logits or counting CPU readback as model time.
            logits.append(output.logits[0, -1].detach().to(device="cpu", copy=True))
            del output
            start = stop
        check_budget()
        storage = cache_storage_bytes(cache) if initial is not None else _dense_storage(cache)
        if initial is not None:
            layers = [layer for layer in cache.layers if isinstance(layer, RotatedKVLayer)]
            if not layers or any(layer.get_seq_length() != ids.size(1) for layer in layers):
                raise RuntimeError("packed cache did not retain the complete KV sequence")
            storage["source_dtype"] = str(layers[0].dtype)
            packed_tokens = max(0, ids.size(1) - settings.sink_tokens - settings.recent_window)
            if packed_tokens and not storage["codes"]:
                raise RuntimeError("no packed codes retained")
        else:
            packed_tokens = 0
        peak = torch.cuda.max_memory_allocated(device) if cuda else None
        measured = {
            "policy": policy,
            "cache_storage": storage,
            "cache_bytes": storage["total"],
            "packed_tokens": packed_tokens,
            "prefill_seconds": elapsed[0],
            "decode_seconds": sum(elapsed[1:]),
            "decode_tokens_per_second": (len(elapsed) - 1) / sum(elapsed[1:]),
            "peak_vram_bytes": peak,
            "initial_vram_bytes": before if cuda else None,
            "incremental_peak_bytes": peak - before if cuda else None,
        }
        if policy == "adaptive":
            measured["precision"] = cache_precision(cache)
        return measured, torch.stack(logits).double()


def _probe_inputs(model, input_ids, check_budget, *, decode_limit=16):
    if model.training:
        raise ValueError("runtime probe requires model.eval()")
    if (
        input_ids.ndim != 2
        or input_ids.size(0) != 1
        or input_ids.size(1) < 8
        or input_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected unpadded integer input_ids of shape [1, seq >= 8]")
    check_budget()
    length = input_ids.size(1)
    limit = _context_limit(_get(model.config, "text_config") or model.config)
    if _positive(limit) and length > limit:
        raise ValueError(f"input_ids exceed the configured {limit} positions")
    device = next(model.parameters(), input_ids).device
    ids = input_ids.to(device=device, dtype=torch.long)
    # Leave a real prefill and ensure packed comparisons cannot be diluted by
    # predictions made before the first eviction. Short inputs are diagnostic only.
    prompt = length - min(decode_limit, length // 2)
    cutoff = _PACKED.sink_tokens + _PACKED.recent_window + 1
    if length > cutoff:
        prompt = max(prompt, cutoff)
    return ids, prompt


def _paired_scores(reference, candidate, labels, *, packed_tokens=None):
    if reference.shape != candidate.shape or reference.ndim != 2 or len(labels) != len(reference) - 1:
        raise ValueError("mismatched cache replay positions")
    # Keep all labelled continuation positions for diagnostic PPL. Packed
    # attention never runs during prefill, and the final timed update has no
    # label. Each decode step after eviction adds exactly one packed token.
    scored = len(labels)
    if packed_tokens is not None:
        scored = max(0, min(len(labels) - 1, packed_tokens - 1))
    first = len(labels) - scored
    # Bound host scratch even with the 248k-token vocabulary.
    kl = nll = baseline = matches = 0
    for start in range(0, len(labels), 16):
        targets = labels[start:start + 16]
        stop = start + len(targets)
        teacher = reference[start:stop].double().log_softmax(-1)
        student = candidate[start:stop].double().log_softmax(-1)
        nll += torch.nn.functional.nll_loss(student, targets, reduction="sum").item()
        baseline += torch.nn.functional.nll_loss(teacher, targets, reduction="sum").item()
        if stop > first:
            offset = max(0, first - start)
            teacher, student = teacher[offset:], student[offset:]
            kl += (teacher.exp() * (teacher - student)).sum().item()
            matches += (teacher.argmax(-1) == student.argmax(-1)).sum().item()
    if not all(map(math.isfinite, (kl, nll, baseline))):
        raise ValueError("non-finite runtime probe scores")
    return {
        "perplexity": math.exp(nll / len(labels)),
        "dense_perplexity": math.exp(baseline / len(labels)),
        "scored_tokens": scored,
        "mean_teacher_kl": max(0.0, kl / scored) if scored else None,
        "top1_agreement": matches / scored if scored else None,
    }


def cache_fidelity(rows, settings):
    """Compare two caches on identical packed weights, pooled by scored position."""
    if not rows or any(row["scored_tokens"] <= 0 for row in rows):
        raise ValueError("no paired cache targets")
    tokens = sum(row["scored_tokens"] for row in rows)
    def mean(field):
        return math.fsum(row[field] * row["scored_tokens"] for row in rows) / tokens
    kl, top1 = mean("mean_teacher_kl"), mean("top1_agreement")
    return {
        "comparison": "dense_cache_to_selected_cache",
        "documents": len(rows),
        "tokens": tokens,
        "mean_teacher_kl": kl,
        "top1_agreement": top1,
        "passed": kl <= settings.max_cache_kl and (
            settings.min_cache_top1 is None or top1 >= settings.min_cache_top1
        ),
    }


@torch.inference_mode()
def probe_runtime(
    model, input_ids: torch.Tensor, policy: str, *, check_budget: Callable[[], None] = lambda: None, decode_limit=16
) -> dict:
    """Replay one unpadded sequence with an identical, fixed continuation.

    Score loss on the full continuation. Packed-cache drift covers only labelled
    decode positions that read packed KV. Timing includes the final update.
    CUDA resets process peak allocator statistics on this device for each arm.
    """
    ids, prompt = _probe_inputs(model, input_ids, check_budget, decode_limit=decode_limit)
    policy = estimate_cache(model.config, ids.size(1), policy)["policy"]
    device = ids.device
    dense, reference = _replay(model, ids, prompt, "fp16", check_budget)
    if policy == "fp16":
        selected, candidate = dense, reference
    else:
        selected, candidate = _replay(model, ids, prompt, policy, check_budget)
    check_budget()
    scores = _paired_scores(
        reference, candidate, ids[0, prompt:].cpu(),
        packed_tokens=None if policy == "fp16" else selected["packed_tokens"],
    )
    check_budget()
    return dict(
        selected,
        **scores,
        dense=dense,
        selected=selected,
        prompt_tokens=prompt,
        decode_tokens=ids.size(1) - prompt,
        device=str(device),
        estimated=False,
        comparison="identity" if policy == "fp16" else "paired",
        peak_measurement=(
            "torch.cuda.max_memory_allocated on this device, reset per arm, "
            "including live model, excluding reserved but unused memory"
            if device.type == "cuda"
            else None
        ),
    )


@torch.inference_mode()
def select_cache(model, ids, settings, weight_bytes, check_budget=lambda: None):
    """Choose a cache for a fixed weight recipe using selection tokens only.

    Plans use the deployment context and the packed tensor cost. During this
    screen the patcher may retain dense fallback weights, so its allocator peak
    and speed are deliberately excluded. Replay the exported model separately.
    """
    if type(weight_bytes) is not int or weight_bytes < 0:
        raise ValueError("weight_bytes must be a nonnegative integer")
    check_budget()
    plans = _cache_choices(model.config, settings)
    trials = []
    viable = []
    for plan in plans:
        cache = plan["cache_bytes"]
        serving = None if cache is None else weight_bytes + cache + settings.workspace_bytes
        trial = {
            "policy": plan["policy"],
            "estimated_cache_bytes": cache,
            "estimated_serving_bytes": serving,
            "passed": False,
        }
        trials.append(trial)
        if not plan["capacity_known"] and (
            settings.max_vram is not None or plan["reason"].startswith("context_length exceeds")
        ):
            trial.update(status="rejected", reason=plan["reason"])
        elif settings.max_vram is not None and serving > settings.max_vram:
            trial.update(status="rejected", reason="estimated_serving_bytes")
        else:
            viable.append((plan, trial))
    if not viable:
        return None, trials
    if settings.kv_cache != "auto":
        # Never substitute a different cache for a policy requested by name.
        plan, trial = viable[0]
        trial.update(
            status="fixed", reason="Policy fixed before held-out verification", passed=True
        )
        return plan, trials

    if ids.ndim != 2 or ids.size(0) != 1 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected unpadded integer selection ids of shape [1, seq]")
    ids = ids[:, : settings.context_length]
    short = not packed_window(ids, settings.context_length)
    if short or not any(plan["policy"] != "fp16" for plan, _ in viable):
        selected = None
        for plan, trial in viable:
            if plan["policy"] == "fp16":
                trial.update(passed=True, status="identity", reason="Dense cache is the control")
                selected = plan
            else:
                trial.update(status="skipped", reason="No scored token sees packed KV")
        return selected, trials

    ids, prompt = _probe_inputs(model, ids, check_budget, decode_limit=128)
    labels = ids[0, prompt:].cpu()
    # One dense control shared by both packed candidates. _replay returns
    # only CPU logits and plain counters, releasing each cache on return.
    dense, reference = _replay(model, ids, prompt, "fp16", check_budget)
    winners = []
    for plan, trial in viable:
        check_budget()
        policy = plan["policy"]
        if policy == "fp16":
            measured = dense
            scores = _paired_scores(reference, reference, labels)
        else:
            try:
                measured, logits = _replay(model, ids, prompt, policy, check_budget)
                scores = _paired_scores(reference, logits, labels, packed_tokens=measured["packed_tokens"])
                del logits
            except torch.OutOfMemoryError:
                raise
            except (ImportError, ValueError, RuntimeError) as exc:
                trial.update(status="failed", reason=str(exc))
                continue
        trial.update(
            **scores,
            prompt_tokens=prompt,
            decode_tokens=labels.numel(),
            packed_tokens=measured["packed_tokens"],
            measured_cache_bytes=measured["cache_bytes"],
            increase_vs_dense=scores["perplexity"] / scores["dense_perplexity"] - 1,
        )
        if "precision" in measured:
            trial["precision"] = measured["precision"]
        if not scores["scored_tokens"]:
            trial.update(status="rejected", reason="No scored token sees packed KV")
        elif not cache_fidelity([trial], settings)["passed"]:
            trial.update(status="rejected", reason="cache_fidelity")
        else:
            trial.update(status="passed", passed=True)
            winners.append(plan)
    check_budget()
    if not winners:
        return None, trials
    selected = min(winners, key=lambda plan: plan["cache_bytes"])
    return dict(selected, reason="Smallest passing cache on selection data"), trials


def packed_window(ids, context_length):
    # A prefill through first eviction, a packed decode, and its next-token label.
    return min(ids.numel(), context_length) >= _PACKED.sink_tokens + _PACKED.recent_window + 3


def select_cache_documents(model, documents, settings, weight_bytes, check_budget=lambda: None):
    """Pool drift over all eligible documents. A failed replay still disqualifies a policy."""
    from .inference import joint_replay

    plans = _cache_choices(model.config, settings)
    eligible = [x for x in documents if packed_window(x, settings.context_length)]
    if not eligible or len(plans) == 1:
        return select_cache(
            model, max(documents, key=lambda x: x.numel()), settings, weight_bytes, check_budget
        )
    with joint_replay(model) if settings.joint else nullcontext():
        if len(eligible) == 1:
            return select_cache(model, eligible[0], settings, weight_bytes, check_budget)
        screens = []
        for ids in eligible:
            _, trials = select_cache(model, ids, settings, weight_bytes, check_budget)
            screens.append({row["policy"]: row for row in trials})

    results, winners = [], []
    for plan in plans:
        policy = plan["policy"]
        rows = [screen[policy] for screen in screens]
        failed = next((row for row in rows if not row["passed"]
                       and row.get("reason") != "cache_fidelity"), None)
        aggregate = {
            "policy": policy,
            "estimated_cache_bytes": plan["cache_bytes"],
            "estimated_serving_bytes": rows[0]["estimated_serving_bytes"],
            "passed": failed is None,
            "status": "passed" if failed is None else failed["status"],
            "documents": rows,
        }
        if failed is not None:
            aggregate["reason"] = failed["reason"]
        else:
            metrics = cache_fidelity(rows, settings)
            aggregate["fidelity"] = metrics
            if metrics["passed"]:
                winners.append(plan)
            else:
                aggregate.update(passed=False, status="rejected", reason="cache_fidelity")
        if all("increase_vs_dense" in r for r in rows):
            aggregate["worst_increase_vs_dense"] = max(r["increase_vs_dense"] for r in rows)
        results.append(aggregate)
    if not winners:
        return None, results
    winner = min(winners, key=lambda plan: plan["cache_bytes"])
    return dict(winner, reason="Smallest cache passing pooled selection fidelity"), results
