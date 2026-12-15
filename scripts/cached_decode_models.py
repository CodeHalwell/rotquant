import copy
import inspect
from contextlib import ExitStack, contextmanager
from functools import wraps
from types import SimpleNamespace

import numpy as np
import torch

from rotquant.linear import QuantLinear
from rotquant.ternary_numerics import qwen_reference_scan

REFERENCE_POLICY = 'qwen35-gdn-scan-norm1024-gpu-fp32-sdpa-tile64-v7'
REFERENCE_SCOPE = ('Fixed histories against the bounded PyTorch reference for the selected arithmetic. '
                   'Default Transformers execution and generation speed are outside this check.')


def _fixed_projection(forward):
    """Keep GEMM reduction shape independent of prompt, chunk or decode length."""
    @wraps(forward)
    def project(values):
        # Only row-independent projections see zero rows. Strip them before any
        # convolution, attention, cache update or token selection.
        rows = []
        for block in values.split(64, dim=-2):
            count = block.shape[-2]
            padded = torch.nn.functional.pad(block, (0, 0, 0, 64-count))
            rows.append(forward(padded)[..., :count, :])
        return rows[0] if len(rows) == 1 else torch.cat(rows, dim=-2)
    return project


@contextmanager
def _cuda_reference_math():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    cuda = torch.backends.cuda
    matmul = cuda.matmul
    reduction = matmul.allow_fp16_reduced_precision_reduction
    split = getattr(matmul, 'allow_fp16_reduced_precision_reduction_split_k', None)
    with ExitStack() as stack:
        stack.callback(setattr, matmul, 'allow_fp16_reduced_precision_reduction',
                       reduction if split is None else (reduction, split))
        matmul.allow_fp16_reduced_precision_reduction = False if split is None else (False, True)
        if hasattr(matmul, 'allow_fp16_accumulation'):
            stack.callback(setattr, matmul, 'allow_fp16_accumulation', matmul.allow_fp16_accumulation)
            matmul.allow_fp16_accumulation = False
        if hasattr(cuda, 'allow_fp16_bf16_reduction_math_sdp'):
            stack.callback(cuda.allow_fp16_bf16_reduction_math_sdp, cuda.fp16_bf16_reduction_math_sdp_allowed())
            cuda.allow_fp16_bf16_reduction_math_sdp(False)
        with sdpa_kernel(SDPBackend.MATH):
            yield


def _fixed_norm(forward, rows):
    """Normalize identical groups of independent rows for prefill and decode."""
    @wraps(forward)
    def normalize(values, *args):
        width = values.shape[-1]
        chunks = [x.reshape(-1, width).split(rows) for x in (values, *args)]
        outputs = []
        for group in zip(*chunks, strict=True):
            n = len(group[0])
            padded = [torch.nn.functional.pad(x, (0, 0, 0, rows - n)) for x in group]
            outputs.append(forward(*padded)[:n])
        return torch.cat(outputs).reshape_as(values)
    return normalize


def _reference_attention(module, query, key, value, attention_mask, **kwargs):
    """Use the same SDPA shape for short prefill, chunk and single-token calls.

    The real cache has already been updated. Zero rows exist only in scratch
    space, and masked columns never participate in the attention distribution.
    """
    import torch.nn.functional as F
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    rows, columns = query.shape[-2], key.shape[-2]
    if rows > columns:
        raise ValueError('cache must include the current queries')
    if attention_mask is not None and attention_mask.is_floating_point():
        attention_mask = attention_mask.float()
    if attention_mask is None:
        if rows > 1 and rows != columns:
            raise ValueError('chunked causal attention requires an explicit prefix mask')
        attention_mask = torch.ones(1, 1, rows, columns, device=query.device, dtype=torch.bool)
        if rows > 1 and kwargs.get('is_causal', module.is_causal) is not False:
            attention_mask = attention_mask.tril()
    if attention_mask.shape[-2:] != (rows, columns):
        raise ValueError('expected a bounded per-query attention mask')
    pad_k = -columns % 64
    pad_q = -rows % 64
    fill = False if attention_mask.dtype == torch.bool else -torch.inf
    attention_mask = F.pad(attention_mask, (0, pad_k, 0, pad_q), value=fill)
    with torch.autocast(device_type=query.device.type, enabled=False):
        output, weights = sdpa_attention_forward(
            module, F.pad(query.float(), (0, 0, 0, pad_q)), F.pad(key.float(), (0, 0, 0, pad_k)),
            F.pad(value.float(), (0, 0, 0, pad_k)), attention_mask, **kwargs)
    return output[:, :rows].to(query.dtype), weights


@contextmanager
def parity_reference(model, device, *, grouped_sites=()):
    """Bounded HF oracle only. Keep actual model calls and cache transitions."""
    with qwen_reference_scan(model), ExitStack() as stack:
        grouped_sites = set(grouped_sites)
        padded = norms = 0
        if torch.device(device).type == 'cuda':
            stack.enter_context(_cuda_reference_math())
        if torch.device(device).type in ('cuda', 'mps'):
            from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

            route = f'rotquant_reference_{id(stack)}'
            qwen.ALL_ATTENTION_FUNCTIONS[route] = _reference_attention
            stack.callback(qwen.ALL_ATTENTION_FUNCTIONS.__delitem__, route)
            for name, module in model.named_modules():
                if isinstance(module, qwen.Qwen3_5Attention):
                    if module.config._attn_implementation not in ('sdpa', 'eager'):
                        raise ValueError('reference attention requires SDPA or eager mask preparation')
                    stack.callback(setattr, module, 'config', module.config)
                    module.config = copy.copy(module.config)
                    module.config._attn_implementation = route
                # Exclude the large output head, which already sees one row.
                if isinstance(module, (qwen.Qwen3_5RMSNorm, qwen.Qwen3_5RMSNormGated)):
                    # Query, key and GDN norms also reduce over per-head rows.
                    rows = 1024 if module.weight.numel() <= 256 else 64
                    replacement = _fixed_norm(module.forward, rows)
                    norms += 1
                elif (name not in grouped_sites and '.layers.' in name
                      and type(module) in (torch.nn.Linear, QuantLinear)):
                    replacement = _fixed_projection(module.forward)
                    padded += 1
                else:
                    continue
                if 'forward' in vars(module):
                    stack.callback(setattr, module, 'forward', module.forward)
                else:
                    stack.callback(delattr, module, 'forward')
                module.forward = replacement
        yield {'fixed_projection_rows': 64 if padded else None, 'fixed_projection_count': padded,
               'fixed_norm_count': norms,
               'grouped_unpadded_sites': sorted(grouped_sites)}


class HFDecodeModel:
    def __init__(self, model, device, *, cached=True):
        self.model, self.device, self.cached = model.eval(), device, cached
        parameters = inspect.signature(model.forward).parameters
        self.select_logits = 'logits_to_keep' in parameters
        self.cache_argument = 'cache' if 'cache' in parameters else 'past_key_values'
        model_type = getattr(getattr(model, 'config', None), 'model_type', None)
        self.explicit_positions = model_type in ('qwen3_5', 'qwen3_5_moe') and 'position_ids' in parameters
        self.cache, self.positions = None, 0

    @torch.no_grad()
    def evaluate(self, ids, *, reset=False, selected=1):
        if reset:
            self.cache, self.positions = None, 0
        if not ids or not 1 <= selected <= len(ids):
            raise ValueError('decode requires tokens and a bounded logits selection')
        values = torch.tensor(list(ids), device=self.device, dtype=torch.long).unsqueeze(0)
        if not self.cached and not reset:
            raise ValueError('uncached model requires the complete history and reset')
        inputs = {'input_ids': values, 'attention_mask': torch.ones(
            (1, self.positions + len(ids)), device=self.device, dtype=torch.long),
            'use_cache': self.cached}
        if self.cache is not None:
            inputs[self.cache_argument] = self.cache
            if self.explicit_positions:
                # Qwen's multimodal wrapper retains M-RoPE deltas after generate().
                # These probes are text-only. Position just the new tokens, even
                # though the attention mask still covers the entire cache.
                inputs['position_ids'] = torch.arange(
                    self.positions, self.positions + len(ids), device=self.device, dtype=torch.long
                ).unsqueeze(0)
        if self.select_logits:
            inputs['logits_to_keep'] = selected
        output = self.model(**inputs)
        if self.cached:
            self.cache = getattr(output, 'cache', None)
            if self.cache is None:
                self.cache = getattr(output, 'past_key_values', None)
            if self.cache is None:
                raise ValueError('cached inference returned no cache')
        self.positions += len(ids)
        logits = output.logits[0, -selected:].float().cpu().numpy()
        return logits[0] if selected == 1 else logits


class DecodeTrace:
    def __init__(self, model, prompt, mode, chunk_tokens=16):
        if mode not in {'cached', 'chunked', 'recompute'}:
            raise ValueError('unsupported decode trace mode')
        if not prompt or chunk_tokens < 1:
            raise ValueError('decode trace requires a prompt and positive chunk size')
        self.model, self.history, self.mode = model, list(prompt), mode
        width = chunk_tokens if mode == 'chunked' else len(prompt)
        for start in range(0, len(prompt), width):
            self.logits = model.evaluate(prompt[start:start+width], reset=start == 0)

    def advance(self, token):
        self.history.append(int(token))
        if self.mode == 'recompute':
            self.logits = self.model.evaluate(self.history, reset=True)
        else:
            self.logits = self.model.evaluate([int(token)], reset=False)
        return self.logits


def greedy_trace(model, prompt, stop_ids, steps):
    trace, tokens = DecodeTrace(model, prompt, 'cached'), []
    for step in range(steps):
        token = int(np.asarray(trace.logits).argmax())
        tokens.append(token)
        if token in stop_ids:
            break
        if step + 1 < steps:
            trace.advance(token)
    return SimpleNamespace(tokens=tokens, stopped=bool(tokens and tokens[-1] in stop_ids))
