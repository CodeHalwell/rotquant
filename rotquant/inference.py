"""Opt-in packed projection and attention execution for a single request."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch


@dataclass
class InferenceSession:
    """Keep the cache and per-request dispatch counts available for inspection."""

    cache: object | None
    scalar: dict[str, int]
    kv: dict[str, int]

    def model_kwargs(self, model):
        """Transformers renamed its cache argument in some model versions."""
        if self.cache is None:
            return {}
        import inspect

        key = (
            "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        )
        return {key: self.cache}


@contextmanager
def joint_replay(model, *, strict=False, attention=True):
    """Keep verification and the saved policy on identical reduction paths."""
    from .entropy_linear import entropy_replay
    from .kv_cuda import fused_kv
    from .scalar_cuda import fused_scalar

    with ExitStack() as stack:
        stack.enter_context(entropy_replay())
        scalar, kv = {}, {}
        p = next(model.parameters(), None)
        if p is not None and p.is_cuda and p.dtype == torch.float16:
            scalar = stack.enter_context(fused_scalar(strict=strict, backend="cuda", replay=True))
            if attention:
                kv = stack.enter_context(fused_kv(strict=strict, backend="cuda", replay=True))
        yield scalar, kv


@contextmanager
def packed_inference(
    model,
    *,
    backend: str = "auto",
    kv_config=None,
    page_size: int = 256,
    strict: bool = False,
    scalar: bool = True,
    attention: bool = True,
    replay: bool | None = None,
):
    """Enable packed scalar projections and optionally a rotated Qwen cache.

    Use once per generation request with an evaluation model and no concurrent
    forwards on that model. Pass **session.model_kwargs(model) to generate.
    Native PTQ1_0 is also enabled with auto/cuda. With triton, ternary layers
    use their portable implementation. Without kv_config the model keeps its
    default cache. Set kv_config="selected" to use the cache policy saved
    by joint compression. For FP16 models, native scalar kernels default to
    transient weight reconstruction with PyTorch linear reductions.
    Packed attention then replays PyTorch reductions with one transient
    FP32 page. Set replay=False to experiment with fused reductions.
    Unsupported shapes use PyTorch unless strict is set.
    """
    if model.training:
        raise ValueError("call model.eval() before packed inference")
    if backend not in ("auto", "cuda", "triton"):
        raise ValueError("expected auto, cuda or triton")
    selected = isinstance(kv_config, str)
    if selected:
        policy = getattr(model, "_rotquant_cache_policy", None)
        if kv_config != "selected" or policy not in ("fp16", "k4v4", "adaptive"):
            raise ValueError("expected a joint checkpoint with a selected cache policy")
        from .auto_runtime import _ADAPTIVE, _PACKED

        kv_config = {"fp16": None, "k4v4": _PACKED, "adaptive": _ADAPTIVE}[policy]
    if replay is None:
        replay = (
            scalar
            and backend != "triton"
            and (selected or getattr(model, "dtype", None) == torch.float16)
        )
    if not all(type(x) is bool for x in (strict, scalar, attention, replay)):
        raise TypeError("strict, scalar, attention and explicit replay must be booleans")
    if replay and (not scalar or backend == "triton"):
        raise ValueError("replay requires native CUDA scalar projections")
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        if selected and replay:
            linear_stats, kv_stats = stack.enter_context(
                joint_replay(model, strict=strict, attention=attention and kv_config is not None)
            )
            if kv_config is not None:
                from .kv_runtime import packed_qwen_cache

                cache = stack.enter_context(
                    packed_qwen_cache(model, kv_config, page_size=page_size)
                )
            else:
                cache = None
            yield InferenceSession(cache, linear_stats, kv_stats)
            return
        if replay:
            from .entropy_linear import entropy_replay

            stack.enter_context(entropy_replay())
        linear_stats, kv_stats = {}, {}
        if scalar:
            from .scalar_cuda import fused_scalar

            linear_stats = stack.enter_context(
                fused_scalar(strict=strict, backend=backend, replay=replay)
            )
            if backend != "triton" and not (replay and hasattr(model, "_rotquant_cache_policy")):
                from .trit_cuda import fused_trits

                stack.enter_context(fused_trits(strict=strict))
        cache = None
        if kv_config is not None:
            from .kv_runtime import packed_qwen_cache

            cache = stack.enter_context(packed_qwen_cache(model, kv_config, page_size=page_size))
            if attention:
                from .kv_cuda import fused_kv

                kv_stats = stack.enter_context(
                    fused_kv(strict=strict, backend=backend, replay=replay)
                )
        yield InferenceSession(cache, linear_stats, kv_stats)
