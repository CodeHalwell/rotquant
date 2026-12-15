"""Paged, resident rotated KV for Qwen3.5 text inference (Transformers 5.x).

Dense prefill uses the model's normal attention. Decode rotates the post-RoPE
query once and reduces packed pages with online softmax. No dense history is
retained or assembled. Recurrent layers remain native DynamicCache layers.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import replace

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from .codebooks import build_scalar_codebook
from .eval.kv_cache import _iter_tensors
from .kv_adaptive import AdaptiveKVConfig, plan_pages
from .kv_cache import KVQuantConfig, build_kv_rotation
from .kv_cuda import attend_if_enabled, pack_rows
from .quantize import QuantizedWeight, Quantizer


def _torch_rotation(rotation, x, inverse=False):
    fn = rotation.inverse_activation if inverse else rotation.rotate_activation
    return fn(x.float())


def _append_weight(left: QuantizedWeight, right: QuantizedWeight) -> QuantizedWeight:
    """Append whole rows to a partial page without requantizing previous rows."""
    if left.packed.bits != right.packed.bits:
        raise ValueError("cannot change the precision of an existing cache page")
    rows = left.out_features + right.out_features
    packed = replace(
        left.packed,
        shape=(rows, left.in_features),
        numel=left.packed.numel + right.packed.numel,
        data=torch.cat((left.packed.data, right.packed.data)),
    )
    return replace(
        left, packed=packed, out_features=rows, scales=torch.cat((left.scales, right.scales))
    )


class RotatedKVLayer(DynamicLayer):
    """One append-only full-attention layer, with exact sink and recent rows."""

    supports_early_init = False
    is_croppable = False

    def __init__(self, config: KVQuantConfig, page_size: int):
        super().__init__()
        if type(page_size) is not int or page_size < 1:
            raise ValueError("page_size must be positive")
        if (
            config.codebook != "gaussian"
            or config.scale_bits != 16
            or config.bias_correction != "none"
        ):
            raise ValueError(
                "resident KV requires Gaussian codes, FP16 scales and no bias correction"
            )
        self.config = config
        self.page_size = page_size
        self.capture_queries = False
        self.reset()

    def reset(self):
        self.length = 0
        self.is_initialized = False
        self.pages = []
        self._cuda_descriptors = None
        self.pending_middle = 0
        self.sinks = self.recent = None
        self.rotations = self.quantizers = ()

    def get_seq_length(self):
        return self.length

    def lazy_initialization(self, key_states, value_states):
        self.batch, self.heads, _, self.dim = key_states.shape
        self.device, self.dtype = key_states.device, key_states.dtype
        self.rotations = tuple(
            build_kv_rotation(self.dim, self.config, value=value, device=self.device)
            for value in (False, True)
        )
        quantizers = []
        if isinstance(self.config, AdaptiveKVConfig):
            # Share one Gaussian grid per width between K and V.
            grids = [replace(self.config.quant_config(), bits=b) for b in (2, 3, 4)]
        else:
            grids = [self.config.quant_config(value=v) for v in (False, True)]
        for cfg in grids:
            if self.batch * self.heads * self.dim * cfg.bits % 32:
                raise ValueError("each token's packed KV codes must fill whole 32-bit words")
            grid = build_scalar_codebook(cfg.codebook, 2**cfg.bits).to(self.device)
            quantizers.append(Quantizer(cfg, codebook=grid))
        self.quantizers = tuple(quantizers)
        self.is_initialized = True

    def _pack(self, pair, count, prefill_queries=None, attention_mask=None):
        # Token-major order lets an incremental write extend the last page
        # with a bounded concatenation of just the new codes and scales.
        start = 0
        choices = None
        while start < count:
            used = self.pages[-1][0].out_features // (self.batch * self.heads) if self.pages else 0
            used %= self.page_size
            stop = min(count, start + self.page_size - used)
            page = []
            quantizers = self.quantizers
            if isinstance(self.config, AdaptiveKVConfig):
                if used:
                    bits = tuple(w.packed.bits for w in self.pages[-1])
                else:
                    # A decode write contains one token, so the only multi-page
                    # call here is the initial prefill.
                    if choices is None:
                        choices = iter(
                            plan_pages(
                                pair,
                                count,
                                self.page_size,
                                self.rotations,
                                self.quantizers,
                                self.config,
                                prefill_queries,
                                attention_mask,
                            )
                        )
                    bits = next(choices)
                quantizers = tuple(self.quantizers[b - 2] for b in bits)
            for tensor, rotation, quantizer in zip(pair, self.rotations, quantizers):
                rows = tensor[:, :, start:stop].movedim(2, 0).reshape(-1, self.dim)
                page.append(pack_rows(quantizer, rotation, rows))
            if used:
                self.pages[-1] = tuple(_append_weight(a, b) for a, b in zip(self.pages[-1], page))
            else:
                self.pages.append(tuple(page))
            start = stop

    @torch.no_grad()
    def update(
        self, key_states, value_states, *args, prefill_queries=None, attention_mask=None, **kwargs
    ):
        if self.pending_middle:
            raise RuntimeError("adaptive Qwen prefill did not reach its attention route")
        if (
            key_states.ndim != 4
            or key_states.shape != value_states.shape
            or key_states.dtype != value_states.dtype
            or key_states.device != value_states.device
            or key_states.shape[-2] == 0
        ):
            raise ValueError("expected matching nonempty [batch, heads, tokens, dim] K/V")
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if (
            key_states.shape[:2] != (self.batch, self.heads)
            or key_states.shape[-1] != self.dim
            or key_states.device != self.device
            or key_states.dtype != self.dtype
        ):
            raise ValueError("KV shape, device or dtype changed during decode")
        prefill = self.length == 0
        written = key_states.shape[-2]
        if not prefill and written != 1:
            raise ValueError("resident KV supports one prefill followed by single-token decode")
        pair = (key_states, value_states)
        sinks = min(written, max(0, self.config.sink_tokens - self.length))
        if sinks:
            # A view into prefill would pin the complete projection's storage.
            prefix = tuple(x[:, :, :sinks].clone() for x in pair)
            self.sinks = (
                prefix
                if self.sinks is None
                else tuple(torch.cat((a, b), dim=2) for a, b in zip(self.sinks, prefix))
            )
            pair = tuple(x[:, :, sinks:] for x in pair)
        if self.recent is not None:
            pair = tuple(torch.cat((a, b), dim=2) for a, b in zip(self.recent, pair))
        count = pair[0].shape[2]
        middle = max(0, count - self.config.recent_window)
        if prefill and self.capture_queries and prefill_queries is None:
            # Qwen calls cache.update before handing Q/K/V to its attention
            # function. Defer just this write until Q is available. Store no
            # dense middle rows or views into their storage.
            self.pending_middle = middle
        else:
            self._pack(pair, middle, prefill_queries if prefill else None, attention_mask)
        if count > middle:
            self.recent = tuple(x[:, :, middle:].clone() for x in pair)
        self.length += written
        # The Qwen attention interface below consumes the page handle directly.
        return (key_states, value_states) if prefill else (self, None)

    def _tiles(self, unpack=None, rotate=_torch_rotation):
        def exact(pair):
            if pair is not None:
                for start in range(0, pair[0].shape[2], self.page_size):
                    yield tuple(
                        rotate(r, x[:, :, start : start + self.page_size])
                        for r, x in zip(self.rotations, pair)
                    )

        yield from exact(self.sinks)
        for index, page in enumerate(self.pages):
            if unpack is not None:
                yield unpack(index, page)
                continue
            yield tuple(
                weight.dequantize().view(-1, self.batch, self.heads, self.dim).movedim(0, 2)
                for weight in page
            )
        yield from exact(self.recent)

    @torch.no_grad()
    def attend(self, query, scaling, mask=None):
        """Accumulate in the rotated value basis, without repeating grouped K/V heads."""
        if (
            query.shape[0] != self.batch
            or query.shape[1] % self.heads
            or query.shape[2:] != (1, self.dim)
        ):
            raise ValueError("expected one query per attention head with integral GQA groups")
        if mask is not None and (mask.ndim != 4 or mask.shape[-2:] != (1, self.length)):
            raise ValueError("expected a four-dimensional single-token attention mask")
        # Float operands alone do not prevent autocast from downcasting matmuls.
        with torch.autocast(device_type=query.device.type, enabled=False):
            fused = attend_if_enabled(self, query, scaling, mask)
            if fused is not None:
                return fused
            return self._reduce(query, scaling, mask)

    def _reduce(self, query, scaling, mask, *, unpack=None, rotate=_torch_rotation):
        q = rotate(self.rotations[0], query).reshape(self.batch, self.heads, -1, self.dim)
        maximum = q.new_full((*q.shape[:-1], 1), torch.finfo(torch.float32).min)
        denominator = torch.zeros_like(maximum)
        numerator = torch.zeros_like(q)
        start = 0
        for keys, values in self._tiles(unpack, rotate):
            scores = (q @ keys.transpose(-1, -2)) * scaling
            stop = start + keys.shape[2]
            if mask is not None:
                bias = (
                    mask[..., start:stop]
                    .expand(self.batch, query.shape[1], 1, -1)
                    .reshape_as(scores)
                )
                if bias.dtype == torch.bool:
                    scores.masked_fill_(~bias, -torch.inf)
                else:
                    scores += bias
                    scores.masked_fill_(bias == torch.finfo(bias.dtype).min, -torch.inf)
            new_maximum = torch.maximum(maximum, scores.amax(-1, keepdim=True))
            correction = (maximum - new_maximum).exp()
            weights = (scores - new_maximum).exp()
            numerator = numerator * correction + weights @ values
            denominator = denominator * correction + weights.sum(-1, keepdim=True)
            maximum, start = new_maximum, stop
        output = numerator / denominator.clamp_min(1)
        return rotate(self.rotations[1], output, True).reshape_as(query).to(query.dtype)


def _attention(module, query, key, value, attention_mask, scaling, **kwargs):
    if isinstance(key, RotatedKVLayer):
        return key.attend(query, scaling, attention_mask).transpose(1, 2), None
    layer = module.config._rotquant_layer
    if layer.pending_middle:
        start = layer.config.sink_tokens
        layer._pack(
            (key[:, :, start:], value[:, :, start:]), layer.pending_middle, query, attention_mask
        )
        layer.pending_middle = 0
    # Preserve native mask semantics and the original prefill implementation.
    return module.config._rotquant_prefill(
        module, query, key, value, attention_mask, scaling=scaling, **kwargs
    )


class RotatedKVCache(DynamicCache):
    """Native Qwen hybrid cache with packed full-attention layers only."""

    def __init__(self, model_config, config: KVQuantConfig, page_size: int):
        super().__init__(config=model_config)
        for index, layer in enumerate(self.layers):
            if type(layer) is DynamicLayer:
                cfg = replace(config, seed=config.seed + 2 * index)
                self.layers[index] = RotatedKVLayer(cfg, page_size)

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError("resident KV supports append-only decoding without beam search")

    crop = reorder_cache = batch_repeat_interleave = batch_select_indices = _unsupported


def cache_precision(cache) -> dict:
    """Actual packed-token histogram over all full-attention layers, excluding exact tiers."""
    keys, values = {}, {}
    codes = bits = 0
    for layer in cache.layers:
        if not isinstance(layer, RotatedKVLayer):
            continue
        for page in layer.pages:
            for hist, weight in zip((keys, values), page):
                width = weight.packed.bits
                name = str(width)
                tokens = weight.out_features // layer.heads
                hist[name] = hist.get(name, 0) + tokens
                codes += weight.packed.numel
                bits += weight.packed.numel * width
    return {
        "key_layer_tokens": keys,
        "value_layer_tokens": values,
        "code_bits_per_element": bits / codes if codes else None,
        "code_bytes": bits // 8,
    }


def cache_storage_bytes(cache, *, require_device: str | None = None) -> dict[str, int]:
    """Measure unique backing tensor storages, including shared metadata and hybrid state.

    This is retained cache storage, excluding allocator overhead, temporary
    activations, caller-owned inputs, model weights and Python objects.
    """
    seen = set()

    def count(value):
        total = 0
        for tensor in _iter_tensors(value):
            if require_device is not None and tensor.device.type != require_device:
                raise RuntimeError(f"expected cache on {require_device}, found {tensor.device}")
            storage = tensor.untyped_storage()
            key = (tensor.device, storage.data_ptr())
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()
        return total

    kv = codes = scales = tiers = metadata = 0
    other = count({k: v for k, v in vars(cache).items() if k != "layers"})
    for layer in cache.layers:
        if isinstance(layer, RotatedKVLayer):
            tiers += count((layer.sinks, layer.recent))
            for page in layer.pages:
                for weight in page:
                    codes += count(weight.packed.data)
                    scales += count(weight.scales)
            for rotation in layer.rotations:
                metadata += count(tuple(rotation.buffers()))
            for quantizer in layer.quantizers:
                metadata += count(vars(quantizer.codebook))
        elif type(layer) is DynamicLayer:
            kv += count((layer.keys, layer.values))
        other += count(vars(layer))
    kv += codes + scales + tiers + metadata
    return {
        "codes": codes,
        "scales": scales,
        "exact_tiers": tiers,
        "rotation_and_codebook": metadata,
        "kv": kv,
        "non_kv": other,
        "total": kv + other,
    }


@contextmanager
def packed_qwen_cache(model, config: KVQuantConfig = KVQuantConfig(), *, page_size: int = 256):
    """Yield a fresh cache for one inference request. Pass it explicitly to the model.

    This temporarily selects an attention interface on this model's text attention
    modules. Do not share the model with concurrent requests during the context.
    """
    if model.training:
        raise ValueError("resident KV requires model.eval()")
    cache = RotatedKVCache(model.config, config, page_size)
    modules = [module for module in model.modules() if isinstance(module, qwen.Qwen3_5Attention)]
    indices = [idx for idx, layer in enumerate(cache.layers) if isinstance(layer, RotatedKVLayer)]
    if not modules or [module.layer_idx for module in modules] != indices:
        raise ValueError("expected Qwen3.5 text full-attention layers matching the dynamic cache")
    with _packed_attention_route(modules, cache):
        yield cache


@contextmanager
def _packed_attention_route(modules, cache):
    """Use the same interface while replaying either an entire model or one loaded layer."""
    route = f"rotquant_kv_{id(cache)}"
    interface = qwen.ALL_ATTENTION_FUNCTIONS
    interface[route] = _attention
    saved = []
    try:
        for module in modules:
            cfg = copy.copy(module.config)
            backend = cfg._attn_implementation
            if backend not in ("sdpa", "eager"):
                raise ValueError("resident KV requires SDPA or eager attention")
            cfg._rotquant_prefill = interface.get_interface(backend, qwen.eager_attention_forward)
            layer = cfg._rotquant_layer = cache.layers[module.layer_idx]
            layer.capture_queries = isinstance(layer.config, AdaptiveKVConfig)
            cfg._attn_implementation = route
            saved.append((module, module.config))
            module.config = cfg
        with torch.inference_mode():
            yield
    finally:
        for module, cfg in saved:
            module.config._rotquant_layer.capture_queries = False
            module.config = cfg
        del interface[route]
