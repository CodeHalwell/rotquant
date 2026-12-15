"""Scoped numerical policies for Qwen's Python GDN reference operators."""
from __future__ import annotations

import copy
import functools
import inspect
import types
from contextlib import contextmanager

import torch

_FALLBACKS = {
    "chunk_gated_delta_rule": "torch_chunk_gated_delta_rule",
    "recurrent_gated_delta_rule": "torch_recurrent_gated_delta_rule",
}
_QWEN_MODULE = "transformers.models.qwen3_5.modeling_qwen3_5"


class _StableL2Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, dim, eps):
        inverse = torch.rsqrt((value * value).sum(dim=dim, keepdim=True) + eps)
        ctx.save_for_backward(value, inverse)
        ctx.dim = dim
        return value * inverse

    @staticmethod
    def backward(ctx, gradient):
        value, inverse = ctx.saved_tensors
        dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
        work, inv, grad = value.to(dtype), inverse.to(dtype), gradient.to(dtype)
        projection = (grad * work).sum(dim=ctx.dim, keepdim=True)
        result = grad * inv - work * inv.pow(3) * projection
        return result.to(value.dtype), None, None


def stable_l2norm(value, dim=-1, eps=1e-6):
    """Original low-precision forward, analytically equivalent stable backward."""
    return _StableL2Norm.apply(value, dim, eps)


def _with_globals(function, **overrides):
    namespace = {**function.__globals__, **overrides}
    result = types.FunctionType(function.__code__, namespace, function.__name__,
                                function.__defaults__, function.__closure__)
    functools.update_wrapper(result, function)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def _private_fallback(function, expected_name, token):
    if not isinstance(function, types.FunctionType):
        return None
    if function.__module__ != _QWEN_MODULE or function.__name__ != expected_name:
        return None
    if function.__globals__.get("l2norm") is stable_l2norm:
        return None
    if "l2norm" not in function.__code__.co_names:
        raise RuntimeError("Qwen fallback normalisation changed; verify its numerical contract")
    result = _with_globals(function, l2norm=stable_l2norm)
    result._rotquant_original = function
    result._rotquant_numerics_token = token
    return result


def _restore_functions(modules, token):
    for module in modules:
        for attribute in _FALLBACKS:
            function = getattr(module, attribute, None)
            if getattr(function, "_rotquant_numerics_token", None) is token:
                setattr(module, attribute, function._rotquant_original)


@contextmanager
def stable_qwen_fallbacks(model):
    """Apply a reversible, model-local policy, including copied/replaced blocks.

    Nested contexts are supported. The scope must contain the backward pass;
    the normal single-process study worker does not run concurrent model edits.
    """
    token = object()
    originals, names = [], []
    try:
        for name, module in model.named_modules():
            for attribute, expected in _FALLBACKS.items():
                original = getattr(module, attribute, None)
                replacement = _private_fallback(original, expected, token)
                if replacement is not None:
                    setattr(module, attribute, replacement)
                    originals.append(module)
                    names.append(f"{name}.{attribute}")
        yield {"policy": "source_forward_fp32_l2_backward_v1",
               "patched_fallbacks": names, "fused_kernels_modified": False}
    finally:
        _restore_functions(originals, token)
        # QAT replaces blocks with copies; their function handles are shared
        # immutable Python functions and retain this context's token.
        _restore_functions(model.modules(), token)


def _torch_reference(implementation, name):
    function = getattr(implementation, name, None)
    # kernels.Func holds the Python implementation in its class forward closure.
    if isinstance(function, torch.nn.Module):
        function = inspect.getclosurevars(type(function).forward).nonlocals.get("func")
    function = inspect.unwrap(function)
    if not (inspect.isfunction(function) and function.__module__ == _QWEN_MODULE and function.__name__ == name):
        raise RuntimeError(f"Cannot identify Qwen torch reference for {name}")
    return function


def _scan_norm(value, dim=-1, eps=1e-6):
    """Keep the FP32 query/key reduction shape independent of scan length."""
    if dim != -1:
        raise ValueError("the GDN reference normalizes the final dimension")
    chunks = []
    for rows in value.reshape(-1, value.shape[-1]).split(1024):
        work = torch.nn.functional.pad(rows, (0, 0, 0, 1024 - len(rows)))
        normalized = work * torch.rsqrt((work * work).sum(-1, keepdim=True) + eps)
        chunks.append(normalized[:len(rows)])
    return torch.cat(chunks).reshape_as(value)


def _reference_forward(module, implementation, *, sequential=False):
    forward = inspect.unwrap(type(module).forward)
    names = set(forward.__code__.co_names)
    if forward.__module__ != _QWEN_MODULE or not names.issuperset(_FALLBACKS.values()):
        raise RuntimeError("Qwen GDN dispatch changed; verify the reference kernels")
    kernels = {name: _torch_reference(implementation, name) for name in
               (*_FALLBACKS.values(), "causal_conv1d_fn", "causal_conv1d_update")}
    if sequential:
        recurrent = kernels["torch_recurrent_gated_delta_rule"]
        if "l2norm" in recurrent.__code__.co_names:
            kernels["torch_recurrent_gated_delta_rule"] = _with_globals(recurrent, l2norm=_scan_norm)
        kernels["torch_chunk_gated_delta_rule"] = kernels["torch_recurrent_gated_delta_rule"]
    if "causal_conv1d_forward" in names:
        conv = _torch_reference(implementation, "causal_conv1d_forward")
        kernels["causal_conv1d_forward"] = _with_globals(conv, **kernels)
    elif not {"causal_conv1d_fn", "causal_conv1d_update"} <= names:
        raise RuntimeError("Qwen GDN convolution dispatch changed")
    local = _with_globals(forward, **kernels)
    if "cache" in inspect.signature(forward).parameters:
        local = implementation.deprecate_kwarg("cache_params", "5.40.0", new_name="cache")(local)
    local = implementation.force_accelerate_hooks("conv1d")(local)

    @functools.wraps(local)
    def reference(self, *args, **kwargs):
        if any(kwargs.get(k) is not None for k in ("cu_seq_lens_q", "cu_seqlens", "seq_idx")):
            raise ValueError("Qwen torch reference cannot isolate packed sequences")
        return local(self, *args, **kwargs)

    return types.MethodType(reference, module)


@contextmanager
def qwen_reference_scan(model):
    """Use Transformers' FP32 delta-rule scan for every reference sequence length.

    The parallel triangular solve and recurrent update round differently. The
    model still controls convolution, initial states, masks and cache updates.
    This is only for bounded inference probes, never training or benchmarks.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    if hasattr(qwen, "torch_causal_conv1d_update"):
        legacy_recurrent = qwen.torch_recurrent_gated_delta_rule
        if "l2norm" in legacy_recurrent.__code__.co_names:
            legacy_recurrent = _with_globals(legacy_recurrent, l2norm=_scan_norm)

    def legacy_scan(*args, cu_seqlens=None, **kwargs):
        if cu_seqlens is not None:
            raise ValueError("Qwen reference scan cannot isolate packed sequences")
        return legacy_recurrent(*args, **kwargs)

    restored = []
    try:
        for module in model.modules():
            if not isinstance(module, qwen.Qwen3_5GatedDeltaNet):
                continue
            if hasattr(qwen, "torch_causal_conv1d_update"):
                # Older Transformers dispatch through per-layer attributes.
                changes = dict.fromkeys(_FALLBACKS, legacy_scan)
            else:
                changes = {"forward": _reference_forward(module, qwen, sequential=True)}
            for key, value in changes.items():
                restored.append((module, key, key in vars(module), getattr(module, key)))
                setattr(module, key, value)
        if not restored:
            raise ValueError("No Qwen3.5 GDN layers found for cached parity")
        yield
    finally:
        for module, key, had_override, original in reversed(restored):
            if had_override:
                setattr(module, key, original)
            else:
                delattr(module, key)


def _fp32_gdn_changes(module, implementation):
    """Avoid optional kernels whose training contracts require FP16/BF16."""
    norm = implementation.Qwen3_5RMSNormGated(
        module.head_v_dim, eps=module.layer_norm_epsilon)
    norm.weight = module.norm.weight
    if not hasattr(implementation, "torch_causal_conv1d_update"):
        return {"forward": _reference_forward(module, implementation), "norm": norm}
    return {
        "chunk_gated_delta_rule": implementation.torch_chunk_gated_delta_rule,
        "recurrent_gated_delta_rule": implementation.torch_recurrent_gated_delta_rule,
        "causal_conv1d_fn": None,
        "causal_conv1d_update": implementation.torch_causal_conv1d_update,
        "norm": norm,
    }


def _sdpa_forward(self, hidden_states, position_embeddings, attention_mask, **kwargs):
    if attention_mask is not None and attention_mask.ndim == 2:
        # FlashAttention captures a padding mask. SDPA needs causality in the same mask.
        length = hidden_states.shape[1]
        causal = torch.ones(length, length, device=hidden_states.device, dtype=torch.bool).tril()
        attention_mask = causal & attention_mask[:, None, None, :].bool()
    return type(self).forward(self, hidden_states=hidden_states, position_embeddings=position_embeddings,
                              attention_mask=attention_mask, **kwargs)


def _training_changes(module):
    if type(module).__module__ != _QWEN_MODULE:
        return []
    from transformers.models.qwen3_5 import modeling_qwen3_5 as implementation
    if isinstance(module, implementation.Qwen3_5GatedDeltaNet):
        if module.activation != "silu":
            raise ValueError("FP32 Qwen fallback requires the source SiLU gating contract")
        return [(module, name, value) for name, value in _fp32_gdn_changes(module, implementation).items()]
    if isinstance(module, implementation.Qwen3_5Attention):
        # Replaying an implicit SDPA causal mask under eager would expose future tokens.
        if module.config._attn_implementation in ("sdpa", "eager"):
            return []
        config = copy.copy(module.config)
        config._attn_implementation = "sdpa"
        return [(module, "config", config), (module, "forward", types.MethodType(_sdpa_forward, module))]
    return []


@contextmanager
def qwen_fp32_training(model):
    """Use Qwen's torch reference operators only during FP32 block training.

    Source kernels and norm modules are restored before deployed validation.
    This also avoids FP32 input rejection by optional FLA/flash-attention ops.
    """
    restored = []
    try:
        for module in list(model.modules()):
            for owner, name, replacement in _training_changes(module):
                original = vars(owner).get(name) if name == "forward" else getattr(owner, name)
                restored.append((owner, name, original))
                setattr(owner, name, replacement)
        yield
    finally:
        for owner, name, value in reversed(restored):
            if name == "forward" and value is None:
                delattr(owner, name)
            else:
                setattr(owner, name, value)
