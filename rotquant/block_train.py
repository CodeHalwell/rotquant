"""Sequential transformer-block reconstruction for structured rotations.

This is the stronger follow-up to independent linear reconstruction. Each
transformer block is replayed with its original call arguments, all butterfly
rotations inside that block are trained jointly under fake 3-bit quantisation,
and the candidate is accepted only when an exact final-quantizer copy beats the
plain-FWHT block on disjoint held-out calls.
"""
from __future__ import annotations

import copy
import fnmatch
import math
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ._internal import (
    cpu_staging_linear,
    expand_scales,
    get_parent,
    group_scales_rms,
    quantize_groups,
    storage_scales,
)
from .linear import QuantLinear, code_refresh_config_issue
from .patch import PatchConfig, commit_rotation_storage, quant_config_for
from .quantize import QuantConfig, Quantizer
from .rotate import ButterflyRotation, RandomizedHadamard
from .teacher_targets import SparseTeacherTarget, capture_union_targets, sparse_teacher_kl
from .utils import get_logger

logger = get_logger(__name__)


@dataclass
class BlockCall:
    args: tuple
    kwargs: dict
    output: torch.Tensor


@dataclass
class TeacherCall:
    inputs: dict
    logits: torch.Tensor | None = None
    topk_indices: torch.Tensor | None = None
    topk_logits: torch.Tensor | None = None
    topk_log_probs: torch.Tensor | None = None
    tail_log_prob: torch.Tensor | None = None
    temperature: float | None = None
    vocabulary_size: int | None = None
    topk_valid_mask: torch.Tensor | None = None
    target_contract: str | None = None


@dataclass
class BlockRotationTrainConfig:
    steps: int = 8
    lr: float = 3e-3
    objective: str = "block"
    train_batches: int = 1
    validation_batches: int = 1
    selection_batches: int = 1
    assignment_scale: str | None = "rms"
    max_grad_norm: float = 1.0
    restore_best: bool = True
    early_stopping_patience: int = 0
    validation_min_improvement: float = 0.0
    selection_min_improvement: float = 0.0
    learn_scales: bool = False
    scale_lr: float | None = None
    # Bounds on learned scale / group RMS. ``None`` derives them from the
    # quantizer: its own mse_search interval (0.5-1.5 for the Gaussian grids,
    # 1.5-4 for the uniform grid), widened to contain every initially selected
    # scale so that no group starts clamped. See ``_learned_scale_bounds``.
    scale_multiplier_min: float | None = None
    scale_multiplier_max: float | None = None
    propagate_quantized_inputs: bool = False
    stream_blocks: bool = False
    train_batches_per_step: int = 0
    validation_interval: int = 1
    distill_steps: int = 0
    distill_lr: float = 2e-4
    distill_scale_lr: float = 5e-3
    distill_train_batches: int = 1
    distill_validation_batches: int = 1
    distill_selection_batches: int = 1
    distill_temperature: float = 2.0
    distill_kl_weight: float = 1.0
    distill_ce_weight: float = 0.1
    distill_angle_l2: float = 1e-4
    distill_max_grad_norm: float = 1.0
    distill_early_stopping_patience: int = 3
    distill_validation_min_improvement: float = 0.001
    distill_selection_min_improvement: float = 0.0
    distill_scale_multiplier_min: float = 0.8
    distill_scale_multiplier_max: float = 1.25
    distill_lora_rank: int = 0
    distill_lora_alpha: float = 8.0
    distill_lora_lr: float = 1e-3
    distill_lora_init: str = "zero"
    distill_lora_svd_oversample: int = 4
    distill_lora_svd_niter: int = 1
    distill_train_rotations: bool = True
    distill_train_scales: bool = True
    distill_code_refresh_interval: int = 0
    # Existing source-precision parameters can be tuned without adding model
    # bytes. Patterns are glob-matched when they contain wildcard characters,
    # otherwise they are treated as substrings (e.g. ["norm"] or
    # ["*final_layernorm.weight"]).
    distill_existing_patterns: tuple[str, ...] = ()
    distill_existing_lr: float = 1e-5
    distill_existing_weight_decay: float = 0.0
    # Scalable recovery controls. A value of zero keeps the legacy full-epoch
    # update / dense-teacher behavior for small experiments.
    distill_teacher_topk: int = 0
    distill_teacher_required_ids: tuple[int, ...] = ()
    distill_teacher_include_response_ids: bool = False
    distill_batches_per_step: int = 0
    distill_validation_interval: int = 1
    distill_checkpoint_path: str | None = None
    distill_checkpoint_interval: int = 0
    distill_resume: bool = False

    def __post_init__(self) -> None:
        validate_teacher_union_config(self)
        if self.objective != "block":
            raise ValueError("BlockRotationTrainConfig requires objective='block'")
        if self.steps < 1 or self.lr <= 0:
            raise ValueError("block training requires steps >= 1 and lr > 0")
        if (self.train_batches < 1 or self.validation_batches < 1
                or self.selection_batches < 1):
            raise ValueError(
                "block training requires train_batches, validation_batches, "
                "and selection_batches >= 1")
        if self.max_grad_norm < 0:
            raise ValueError("max_grad_norm must be >= 0")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be >= 0")
        if not 0 <= self.validation_min_improvement < 1:
            raise ValueError("validation_min_improvement must be in [0, 1)")
        if not 0 <= self.selection_min_improvement < 1:
            raise ValueError("selection_min_improvement must be in [0, 1)")
        if ((self.scale_multiplier_min is not None
                and self.scale_multiplier_min <= 0)
                or (self.scale_multiplier_max is not None
                    and self.scale_multiplier_max <= 0)
                or (self.scale_multiplier_min is not None
                    and self.scale_multiplier_max is not None
                    and self.scale_multiplier_max < self.scale_multiplier_min)):
            raise ValueError(
                "scale multiplier bounds require 0 < min <= max")
        if self.scale_lr is not None and self.scale_lr <= 0:
            raise ValueError("scale_lr must be > 0 when provided")
        if not isinstance(self.stream_blocks, bool):
            raise TypeError("stream_blocks must be boolean")
        if self.train_batches_per_step < 0:
            raise ValueError("train_batches_per_step must be >= 0")
        if self.validation_interval < 1:
            raise ValueError("validation_interval must be >= 1")
        if self.distill_steps < 0:
            raise ValueError("distill_steps must be >= 0")
        if self.distill_steps:
            if self.distill_lr <= 0 or self.distill_scale_lr <= 0:
                raise ValueError("distillation learning rates must be > 0")
            if (self.distill_train_batches < 1
                    or self.distill_validation_batches < 1
                    or self.distill_selection_batches < 1):
                raise ValueError(
                    "distillation train, validation, and selection batches "
                    "must be >= 1")
            if self.distill_temperature <= 0:
                raise ValueError("distill_temperature must be > 0")
            if (self.distill_kl_weight < 0 or self.distill_ce_weight < 0
                    or self.distill_kl_weight + self.distill_ce_weight <= 0):
                raise ValueError("distillation loss weights must be nonnegative")
            if self.distill_angle_l2 < 0 or self.distill_max_grad_norm < 0:
                raise ValueError("distillation regularization must be nonnegative")
            if self.distill_early_stopping_patience < 0:
                raise ValueError(
                    "distill_early_stopping_patience must be >= 0")
            if not 0 <= self.distill_validation_min_improvement < 1:
                raise ValueError(
                    "distill_validation_min_improvement must be in [0, 1)")
            if not 0 <= self.distill_selection_min_improvement < 1:
                raise ValueError(
                    "distill_selection_min_improvement must be in [0, 1)")
            if (self.distill_scale_multiplier_min <= 0
                    or self.distill_scale_multiplier_max
                    < self.distill_scale_multiplier_min):
                raise ValueError(
                    "distillation scale bounds require 0 < min <= max")
            if self.distill_lora_rank < 0:
                raise ValueError("distill_lora_rank must be >= 0")
            if self.distill_lora_rank and (
                    self.distill_lora_alpha <= 0 or self.distill_lora_lr <= 0):
                raise ValueError(
                    "enabled distillation LoRA requires alpha and lr > 0")
            if self.distill_lora_init not in ("zero", "residual_svd"):
                raise ValueError(
                    "distill_lora_init must be 'zero' or 'residual_svd'")
            if (self.distill_lora_svd_oversample < 0
                    or self.distill_lora_svd_niter < 0):
                raise ValueError(
                    "distillation LoRA SVD settings must be nonnegative")
            if self.distill_code_refresh_interval < 0:
                raise ValueError("distill_code_refresh_interval must be >= 0")
            self.distill_existing_patterns = tuple(
                self.distill_existing_patterns or ())
            if self.distill_existing_patterns and self.distill_existing_lr <= 0:
                raise ValueError("distill_existing_lr must be > 0")
            if self.distill_existing_weight_decay < 0:
                raise ValueError("distill_existing_weight_decay must be >= 0")
            if self.distill_teacher_topk < 0:
                raise ValueError("distill_teacher_topk must be >= 0")
            if self.distill_batches_per_step < 0:
                raise ValueError("distill_batches_per_step must be >= 0")
            if self.distill_validation_interval < 1:
                raise ValueError("distill_validation_interval must be >= 1")
            if self.distill_checkpoint_interval < 0:
                raise ValueError("distill_checkpoint_interval must be >= 0")
            if self.distill_resume and not self.distill_checkpoint_path:
                raise ValueError("distill_resume requires distill_checkpoint_path")
            if self.distill_checkpoint_interval and not self.distill_checkpoint_path:
                raise ValueError(
                    "distill_checkpoint_interval requires distill_checkpoint_path"
                )
            if (not self.distill_train_rotations
                    and not self.distill_train_scales
                    and not self.distill_lora_rank
                    and not self.distill_existing_patterns):
                raise ValueError(
                    "distillation must train rotations, scales, LoRA, or "
                    "existing parameters")


def validate_teacher_union_config(config):
    config.distill_teacher_required_ids = tuple(sorted(set(config.distill_teacher_required_ids)))
    if any(not isinstance(x, int) or x < 0 for x in config.distill_teacher_required_ids):
        raise ValueError("distill teacher required IDs must be nonnegative integers")
    if not isinstance(config.distill_teacher_include_response_ids, bool):
        raise TypeError("distill_teacher_include_response_ids must be boolean")


def _tree_copy_cpu(value, storage_dtype=torch.float16):
    if torch.is_tensor(value):
        dtype = storage_dtype if value.is_floating_point() else value.dtype
        return value.detach().to(device="cpu", dtype=dtype)
    if isinstance(value, tuple):
        return tuple(_tree_copy_cpu(v, storage_dtype) for v in value)
    if isinstance(value, list):
        return [_tree_copy_cpu(v, storage_dtype) for v in value]
    if isinstance(value, dict):
        return {k: _tree_copy_cpu(v, storage_dtype) for k, v in value.items()}
    return value


def _tree_to(value, device, dtype=torch.float32):
    if torch.is_tensor(value):
        target_dtype = dtype if value.is_floating_point() else value.dtype
        return value.to(device=device, dtype=target_dtype)
    if isinstance(value, tuple):
        return tuple(_tree_to(v, device, dtype) for v in value)
    if isinstance(value, list):
        return [_tree_to(v, device, dtype) for v in value]
    if isinstance(value, dict):
        return {k: _tree_to(v, device, dtype) for k, v in value.items()}
    return value


def _primary_tensor(output) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output:
        return _primary_tensor(output[0])
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    raise TypeError(f"cannot extract tensor output from {type(output).__name__}")


def _record_hidden(record: BlockCall) -> torch.Tensor:
    if record.args and torch.is_tensor(record.args[0]):
        return record.args[0]
    hidden = record.kwargs.get("hidden_states")
    if torch.is_tensor(hidden):
        return hidden
    raise TypeError("block call has no tensor hidden_states input")


def _replace_record_hidden(record: BlockCall,
                           hidden: torch.Tensor) -> BlockCall:
    if tuple(hidden.shape) != tuple(_record_hidden(record).shape):
        raise ValueError(
            "propagated hidden-state shape changed from "
            f"{tuple(_record_hidden(record).shape)} to {tuple(hidden.shape)}")
    if record.args and torch.is_tensor(record.args[0]):
        args = (hidden,) + record.args[1:]
        kwargs = record.kwargs
    else:
        args = record.args
        kwargs = dict(record.kwargs)
        kwargs["hidden_states"] = hidden
    return BlockCall(args=args, kwargs=kwargs, output=record.output)


def _records_with_hidden(records: Sequence[BlockCall],
                         hidden_states: Sequence[torch.Tensor]
                         ) -> list[BlockCall]:
    if len(records) != len(hidden_states):
        raise ValueError("propagated hidden-state count does not match block calls")
    return [_replace_record_hidden(record, hidden)
            for record, hidden in zip(records, hidden_states)]


def _input_drift(records: Sequence[BlockCall],
                 source_records: Sequence[BlockCall]) -> float:
    errors = []
    for record, source in zip(records, source_records):
        current = _record_hidden(record).float()
        original = _record_hidden(source).float()
        errors.append(float(
            ((current - original).pow(2).mean()
             / original.pow(2).mean().clamp_min(1e-12)).item()))
    return sum(errors) / max(len(errors), 1)


@torch.no_grad()
def _replay_block_hidden(block: nn.Module, records: Sequence[BlockCall],
                         device, compute_dtype: torch.dtype,
                         storage_dtype: torch.dtype = torch.float16,
                         ) -> list[torch.Tensor]:
    """Run a deployed block and retain only its bounded CPU hidden outputs."""
    block.eval()
    outputs = []
    for record in records:
        args = _tree_to(record.args, device, compute_dtype)
        kwargs = _tree_to(record.kwargs, device, compute_dtype)
        hidden = _primary_tensor(block(*args, **kwargs))
        outputs.append(_tree_copy_cpu(hidden, storage_dtype))
    return outputs


def find_transformer_blocks(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Find the principal ``ModuleList`` of transformer blocks."""
    candidates = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.ModuleList) or not len(module):
            continue
        counts = [sum(isinstance(m, nn.Linear) for m in block.modules())
                  for block in module]
        if counts and min(counts) > 0:
            candidates.append((sum(counts), name, module))
    if not candidates:
        raise ValueError("could not find a transformer block ModuleList")
    _, name, blocks = max(candidates, key=lambda item: item[0])
    return [(f"{name}.{i}", block) for i, block in enumerate(blocks)]


@torch.no_grad()
def collect_block_calls(model: nn.Module, dataloader: Iterable, device,
                        blocks: list[tuple[str, nn.Module]] | None = None,
                        max_batches: int = 2,
                        storage_dtype: torch.dtype = torch.float16,
                        ) -> dict[str, list[BlockCall]]:
    """Capture bounded, replayable source-model calls and outputs per block."""
    blocks = blocks or find_transformer_blocks(model)
    calls: dict[str, list[BlockCall]] = {name: [] for name, _ in blocks}
    handles = []

    def make_hook(name):
        def hook(_module, args, kwargs, output):
            if len(calls[name]) >= max_batches:
                return
            calls[name].append(BlockCall(
                args=_tree_copy_cpu(args, storage_dtype),
                kwargs=_tree_copy_cpu(kwargs, storage_dtype),
                output=_tree_copy_cpu(_primary_tensor(output), storage_dtype),
            ))
        return hook

    for name, block in blocks:
        handles.append(block.register_forward_hook(make_hook(name), with_kwargs=True))
    model.eval()
    try:
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            if isinstance(batch, dict):
                batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                         for k, v in batch.items()}
                # Replayed training calls must not carry a mutable DynamicCache
                # from one optimiser step into the next.
                batch.setdefault("use_cache", False)
                model(**batch)
            elif isinstance(batch, (tuple, list)):
                model(*[v.to(device) if torch.is_tensor(v) else v for v in batch])
            else:
                model(batch.to(device))
    finally:
        for handle in handles:
            handle.remove()

    missing = [name for name, records in calls.items()
               if len(records) < max_batches]
    if missing:
        raise RuntimeError(
            f"captured fewer than {max_batches} calls for blocks: {missing[:3]}")
    logger.info("Captured %d replay calls for %d transformer blocks",
                max_batches, len(blocks))
    return calls


def teacher_tail_log_probability(log_probs: torch.Tensor,
                                 indices: torch.Tensor) -> torch.Tensor:
    if indices.shape[-1] == log_probs.shape[-1]:
        return log_probs.new_full(log_probs.shape[:-1], -torch.inf)
    return torch.logsumexp(log_probs.scatter(-1, indices, -torch.inf), dim=-1)


def capture_topk_teacher(inputs: dict, logits: torch.Tensor, topk: int,
                         temperature: float, *, required_ids=(),
                         include_response_ids=False) -> TeacherCall:
    if required_ids or include_response_ids:
        target = capture_union_targets(
            logits, topk, temperature, required_ids,
            inputs.get("input_ids") if include_response_ids else None)
        return TeacherCall(
            inputs=inputs, topk_indices=target.indices, topk_log_probs=target.log_probs,
            tail_log_prob=target.tail_log_prob, temperature=target.temperature,
            vocabulary_size=target.vocabulary_size, topk_valid_mask=target.valid_mask,
            target_contract=target.contract)
    log_probs = F.log_softmax(logits.float() / temperature, dim=-1)
    selected, indices = log_probs.topk(min(topk, logits.shape[-1]), dim=-1)
    tail = teacher_tail_log_probability(log_probs, indices)
    return TeacherCall(
        inputs=inputs, topk_indices=indices.detach().to("cpu", torch.int32),
        topk_log_probs=selected.detach().cpu(), tail_log_prob=tail.detach().cpu(),
        temperature=float(temperature), vocabulary_size=logits.shape[-1],
    )


def capture_teacher_batch(model: nn.Module, batch: dict, device,
                           storage_dtype: torch.dtype, topk: int,
                           temperature: float, *, required_ids=(),
                           include_response_ids=False) -> TeacherCall:
    if not isinstance(batch, dict):
        raise TypeError("model-level distillation requires dict batches")
    inputs = {key: _tree_copy_cpu(value, storage_dtype) for key, value in batch.items()}
    work = {key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in batch.items() if key not in ("response_mask", "labels")}
    work.setdefault("use_cache", False)
    output = model(**work)
    logits = output.logits if hasattr(output, "logits") else output[0]
    if topk:
        return capture_topk_teacher(inputs, logits, topk, temperature,
                                    required_ids=required_ids,
                                    include_response_ids=include_response_ids)
    return TeacherCall(inputs=inputs, logits=_tree_copy_cpu(logits, storage_dtype))


@torch.no_grad()
def collect_teacher_calls(model: nn.Module, dataloader: Iterable, device,
                          max_batches: int,
                          storage_dtype: torch.dtype = torch.float16,
                          topk: int = 0,
                          temperature: float = 1.0,
                          required_ids: Sequence[int] = (),
                          include_response_ids: bool = False,
                          ) -> list[TeacherCall]:
    """Capture dense logits or FP32 top-k and tail probabilities at one temperature."""
    if topk < 0:
        raise ValueError("teacher topk must be nonnegative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("teacher temperature must be finite and positive")
    calls = []
    model.eval()
    for index, batch in enumerate(dataloader):
        if index >= max_batches:
            break
        calls.append(capture_teacher_batch(
            model, batch, device, storage_dtype, topk, temperature,
            required_ids=required_ids, include_response_ids=include_response_ids))
    if len(calls) < max_batches:
        raise RuntimeError(
            f"captured {len(calls)} teacher calls, expected {max_batches}")
    logger.info(
        "Captured %d teacher calls (%s)",
        len(calls),
        f"top-{topk}" if topk else "dense logits",
    )
    return calls


_STORAGE_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
# Recovery adapters are trained against, and committed at, this precision.
_LORA_STORAGE_DTYPE = torch.float16


def _learned_scale_issue(quant_cfg: QuantConfig) -> str | None:
    if quant_cfg.scale == "turboquant":
        return "learned block scales currently require rms or mse_search"
    if quant_cfg.bias_correction in {"length", "length_mean"}:
        return (
            "learned block scales cannot be combined with "
            f"bias_correction={quant_cfg.bias_correction!r}: packing multiplies "
            "the learned scales by a per-row length correction that the "
            "training proxy does not see; use bias_correction='none' or 'mean'")
    return None


def _learned_scale_bounds(quant_cfg: QuantConfig, ratio: torch.Tensor,
                          minimum: float | None, maximum: float | None
                          ) -> tuple[float, float]:
    """Resolve learned-scale bounds, relative to the group RMS.

    An unset bound comes from the quantizer's own mse_search interval, which
    is where the scale search looks for this codebook (0.5-1.5 for Gaussian
    grids, 1.5-4 for the uniform grid; a fixed 0.5-1.5 started every uniform
    group clamped). For ``rms`` and ``absmax`` the interval is widened to
    contain each initial ratio, so no group starts on a bound. ``mse_search``
    ratios lie on the searched grid already.
    """
    low, high = quant_cfg.mse_search_bounds
    if quant_cfg.scale != "mse_search" and ratio.numel():
        low = min(low, float(ratio.min()))
        high = max(high, float(ratio.max()))
    low = low if minimum is None else minimum
    high = high if maximum is None else maximum
    if not 0 < low <= high:
        raise ValueError("scale multiplier bounds require 0 < min <= max")
    return low, high


class _StoragePrecisionButterfly(ButterflyRotation):
    """Butterfly whose forward uses theta rounded to its deployed dtype.

    ``theta`` stays the FP32 optimiser master. Each forward evaluates the
    rotation at ``theta`` rounded to ``storage_dtype``, exactly the angles that
    :func:`rotquant.patch.commit_rotation_storage` deploys, with an identity
    straight-through gradient to the master.
    """

    def __init__(self, *args, storage_dtype: torch.dtype, **kwargs):
        super().__init__(*args, **kwargs)
        self.storage_dtype = storage_dtype

    def _trig(self, dtype: torch.dtype = torch.float32):
        # Same signature as ButterflyRotation._trig, which computes in float64
        # for float64 inputs; the deployed angles are the rounded ones either way.
        work = torch.float64 if dtype == torch.float64 else torch.float32
        angles = self.theta.to(work)
        stored = angles.to(self.storage_dtype).to(work)
        angles = angles + (stored - angles).detach()
        return angles.cos(), angles.sin()


class FakeQuantButterflyLinear(nn.Module):
    """Frozen dense linear with trainable butterfly and per-forward fake quant."""

    def __init__(self, linear: nn.Linear, quant_cfg: QuantConfig, *, block: int,
                 seed: int, learn_scales: bool = False,
                 scale_multiplier_min: float | None = None,
                 scale_multiplier_max: float | None = None,
                 rotation_storage_dtype: str = "float32"):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer("weight", linear.weight.detach().float().clone())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float().clone())
        else:
            self.bias = None
        if rotation_storage_dtype not in _STORAGE_DTYPES:
            raise ValueError(
                "rotation_storage_dtype must be float16, bfloat16, or float32")
        storage_dtype = _STORAGE_DTYPES[rotation_storage_dtype]
        if storage_dtype == torch.float32:
            self.rotation = ButterflyRotation(
                self.in_features, block=block, seed=seed,
                device=self.weight.device, dtype=torch.float32)
        else:
            self.rotation = _StoragePrecisionButterfly(
                self.in_features, block=block, seed=seed,
                device=self.weight.device, dtype=torch.float32,
                storage_dtype=storage_dtype)
        self.quantizer = Quantizer(quant_cfg)
        self.scale_multiplier_min = scale_multiplier_min
        self.scale_multiplier_max = scale_multiplier_max
        self.register_parameter("log_scale_multiplier", None)
        if learn_scales:
            issue = _learned_scale_issue(quant_cfg)
            if issue is not None:
                raise ValueError(issue)
            with torch.no_grad():
                rotated = self.rotation.rotate_weight(self.weight)
                rms = group_scales_rms(rotated, quant_cfg.group_size)
                initial = self.quantizer.select_scales(rotated)
                ratio = initial / rms.clamp_min(1e-12)
                (self.scale_multiplier_min,
                 self.scale_multiplier_max) = _learned_scale_bounds(
                    quant_cfg, ratio, scale_multiplier_min, scale_multiplier_max)
                multiplier = ratio.clamp(
                    self.scale_multiplier_min, self.scale_multiplier_max)
                if (scale_multiplier_min is not None
                        or scale_multiplier_max is not None) and not torch.equal(
                            multiplier, ratio):
                    logger.warning(
                        "learned scale bounds [%g, %g] clamp %d of %d initially "
                        "selected group scales",
                        self.scale_multiplier_min, self.scale_multiplier_max,
                        int((multiplier != ratio).sum()), ratio.numel())
            self.log_scale_multiplier = nn.Parameter(multiplier.log())

    def scale_multiplier(self) -> torch.Tensor | None:
        if self.log_scale_multiplier is None:
            return None
        return self.log_scale_multiplier.exp().clamp(
            self.scale_multiplier_min, self.scale_multiplier_max)

    def _learned_scales(self, rotated: torch.Tensor) -> torch.Tensor:
        # RMS follows the changing rotation, but is deliberately detached: the
        # rotation surrogate remains the established activation-path gradient,
        # while the stored group scales receive their own direct gradient.
        rms = group_scales_rms(
            rotated, self.quantizer.cfg.group_size).detach()
        scales = rms * self.scale_multiplier()
        stored = storage_scales(
            scales,
            self.quantizer.cfg.scale_bits,
            self.quantizer.cfg.scale_quant_group_size,
        )
        # Match packed fp16 values in the forward pass while keeping a stable
        # fp32 identity gradient through the storage rounding operation.
        return scales + (stored.to(scales.dtype) - scales).detach()

    def _assigned_weight(self) -> torch.Tensor:
        with torch.no_grad():
            rotated = self.rotation.rotate_weight(self.weight)
        if self.log_scale_multiplier is not None:
            scales = self._learned_scales(rotated)
            with torch.no_grad():
                _, indices = quantize_groups(
                    rotated, scales.detach(), self.quantizer.codebook,
                    self.quantizer.cfg.group_size)
            centroids = self.quantizer.codebook.centroids.to(rotated.device)
            normalized = centroids[indices]
            return normalized * expand_scales(
                scales, self.quantizer.cfg.group_size, self.in_features)
        with torch.no_grad():
            return self._packed_weight(rotated)

    def _packed_weight(self, rotated: torch.Tensor) -> torch.Tensor:
        """Dequantized weight exactly as ``Quantizer.quantize_weight`` packs it.

        Codes are assigned against the storage-rounded scales, and a length
        bias correction is folded into the stored scales the same way.
        """
        cfg = self.quantizer.cfg
        scales = storage_scales(
            self.quantizer.select_scales(rotated),
            cfg.scale_bits, cfg.scale_quant_group_size)
        q, indices = quantize_groups(
            rotated, scales, self.quantizer.codebook, cfg.group_size)
        if cfg.bias_correction not in {"length", "length_mean"}:
            return q
        energy = rotated.square().sum(dim=1)
        alignment = (rotated * q).sum(dim=1)
        usable = (energy > 0) & (
            alignment > torch.finfo(rotated.dtype).eps * energy)
        correction = torch.ones_like(energy)
        correction[usable] = energy[usable] / alignment[usable]
        corrected = storage_scales(
            scales.float() * correction.unsqueeze(1),
            cfg.scale_bits, cfg.scale_quant_group_size)
        group = self.in_features if cfg.scale == "turboquant" else cfg.group_size
        centroids = self.quantizer.codebook.centroids.to(rotated.device)
        return centroids[indices] * expand_scales(
            corrected, group, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = self.rotation.rotate_activation(x)
        return F.linear(xr, self._assigned_weight().to(xr.dtype), self.bias)


def _target_linears(module: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [(name, child) for name, child in module.named_modules()
            if isinstance(child, nn.Linear)]


def _block_loss(block: nn.Module, records: Sequence[BlockCall], device,
                *, grad: bool) -> torch.Tensor:
    losses = []
    context = torch.enable_grad() if grad else torch.no_grad()
    with context:
        for record in records:
            args = _tree_to(record.args, device, torch.float32)
            kwargs = _tree_to(record.kwargs, device, torch.float32)
            target = record.output.to(device=device, dtype=torch.float32)
            pred = _primary_tensor(block(*args, **kwargs)).float()
            losses.append((pred - target).pow(2).mean()
                          / target.pow(2).mean().clamp_min(1e-12))
    return torch.stack(losses).mean()


def _fake_quant_block(source: nn.Module, global_name: str,
                      quant_cfg: QuantConfig, patch_cfg: PatchConfig,
                      seed_by_name: dict[str, int], device,
                      config: BlockRotationTrainConfig):
    block = copy.deepcopy(source).to(device=device, dtype=torch.float32).eval()
    fake: dict[str, FakeQuantButterflyLinear] = {}
    for relative, linear in _target_linears(block):
        full_name = f"{global_name}.{relative}"
        if full_name not in seed_by_name:
            continue
        selected_quant = quant_config_for(patch_cfg, full_name)
        proxy_cfg = replace(
            selected_quant,
            error_comp="none",
            scale=(selected_quant.scale if config.learn_scales else
                   ((patch_cfg.train_rotation or {}).get("assignment_scale")
                    or selected_quant.scale)),
        )
        replacement = FakeQuantButterflyLinear(
            linear, proxy_cfg, block=patch_cfg.block,
            seed=seed_by_name[full_name], learn_scales=config.learn_scales,
            scale_multiplier_min=config.scale_multiplier_min,
            scale_multiplier_max=config.scale_multiplier_max,
            rotation_storage_dtype=patch_cfg.rotation_storage_dtype).to(device)
        parent, attr = get_parent(block, relative)
        setattr(parent, attr, replacement)
        fake[relative] = replacement
    if not fake:
        raise ValueError(f"block {global_name} contains no targeted linear layers")
    block.requires_grad_(False)
    # Keep dropout/norm in eval mode while allowing butterfly caches to track
    # changing theta during optimisation.
    for module in fake.values():
        module.rotation.requires_grad_(True)
        module.rotation.train(True)
        if module.log_scale_multiplier is not None:
            module.log_scale_multiplier.requires_grad_(True)
    return block, fake


def _rotation_states(fake: dict[str, FakeQuantButterflyLinear]
                     ) -> dict[str, dict[str, torch.Tensor]]:
    states = {}
    for name, module in fake.items():
        state = {
            "theta": module.rotation.theta.detach().cpu().float().clone(),
        }
        multiplier = module.scale_multiplier()
        if multiplier is not None:
            state["scale_multiplier"] = (
                multiplier.detach().cpu().float().clone())
        states[name] = state
    return states


def _restore_rotation_states(fake: dict[str, FakeQuantButterflyLinear], states) -> None:
    with torch.no_grad():
        for name, state in states.items():
            module = fake[name]
            module.rotation.theta.copy_(
                state["theta"].to(module.rotation.theta.device))
            if module.log_scale_multiplier is not None:
                module.log_scale_multiplier.copy_(
                    state["scale_multiplier"].to(
                        module.log_scale_multiplier.device).log())


def train_fake_quant_block(source: nn.Module, global_name: str,
                           records: Sequence[BlockCall], quant_cfg: QuantConfig,
                           patch_cfg: PatchConfig, seed_by_name: dict[str, int],
                           device, config: BlockRotationTrainConfig):
    """Optimise a block and select its checkpoint on disjoint validation calls.

    The returned records have not influenced either gradients or checkpoint
    selection.  They are reserved for the exact packed-candidate versus FWHT
    gate in :func:`train_and_patch_blocks`.
    """
    required = (config.train_batches + config.validation_batches
                + config.selection_batches)
    if len(records) < required:
        raise ValueError(f"block {global_name} needs {required} captured calls")
    train_records = records[:config.train_batches]
    validation_start = config.train_batches
    validation_end = validation_start + config.validation_batches
    validation_records = records[validation_start:validation_end]
    selection_records = records[validation_end:required]
    block, fake = _fake_quant_block(
        source, global_name, quant_cfg, patch_cfg, seed_by_name, device, config)
    rotation_params = [module.rotation.theta for module in fake.values()]
    scale_params = [module.log_scale_multiplier for module in fake.values()
                    if module.log_scale_multiplier is not None]
    params = rotation_params + scale_params
    param_groups = [{"params": rotation_params, "lr": config.lr}]
    if scale_params:
        param_groups.append({
            "params": scale_params,
            "lr": config.scale_lr if config.scale_lr is not None else config.lr,
        })
    optimizer = torch.optim.Adam(param_groups)

    initial = float(_block_loss(block, train_records, device, grad=False).item())
    initial_validation = float(
        _block_loss(block, validation_records, device, grad=False).item())
    best_validation, best_step = initial_validation, 0
    patience_validation = initial_validation
    best_states = _rotation_states(fake)
    stale_steps = 0
    steps_run = 0
    for step in range(1, config.steps + 1):
        optimizer.zero_grad()
        if (config.train_batches_per_step
                and config.train_batches_per_step < len(train_records)):
            start = ((step - 1) * config.train_batches_per_step) % len(train_records)
            step_records = [
                train_records[(start + offset) % len(train_records)]
                for offset in range(config.train_batches_per_step)
            ]
        else:
            step_records = train_records
        loss = _block_loss(block, step_records, device, grad=True)
        loss.backward()
        if config.max_grad_norm:
            torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
        optimizer.step()
        for module in fake.values():
            _project_log_multiplier(
                module.log_scale_multiplier,
                module.scale_multiplier_min, module.scale_multiplier_max)

        steps_run = step
        validated = (
            step % config.validation_interval == 0 or step == config.steps
        )
        if validated:
            validation = float(
                _block_loss(block, validation_records, device, grad=False).item())
            if validation < best_validation:
                best_validation, best_step = validation, step
                best_states = _rotation_states(fake)
            threshold = patience_validation * (
                1.0 - config.validation_min_improvement)
            if validation < threshold:
                patience_validation = validation
                stale_steps = 0
            else:
                stale_steps += 1
        if (validated and config.early_stopping_patience
                and stale_steps >= config.early_stopping_patience):
            break

    if config.restore_best:
        _restore_rotation_states(fake, best_states)
    selected_validation = float(
        _block_loss(block, validation_records, device, grad=False).item())
    selected_train = float(
        _block_loss(block, train_records, device, grad=False).item())
    trained_states = _rotation_states(fake)
    scale_multipliers = [state["scale_multiplier"].reshape(-1)
                         for state in trained_states.values()
                         if "scale_multiplier" in state]
    del optimizer, block
    stats = {
        "initial_mse": initial,
        "final_mse": selected_train,
        "initial_validation_mse": initial_validation,
        "final_validation_mse": selected_validation,
        "best_validation_mse": best_validation,
        "best_step": best_step,
        "steps_run": steps_run,
        "stopped_early": steps_run < config.steps,
        "layers": len(fake),
        "learned_scales": bool(scale_multipliers),
        "train_batches_per_step": (
            config.train_batches_per_step or config.train_batches
        ),
        "validation_interval": config.validation_interval,
    }
    if scale_multipliers:
        multipliers = torch.cat(scale_multipliers)
        stats.update({
            "scale_multiplier_mean": float(multipliers.mean().item()),
            "scale_multiplier_min": float(multipliers.min().item()),
            "scale_multiplier_max": float(multipliers.max().item()),
        })
    return trained_states, selection_records, stats


@torch.no_grad()
def _project_log_multiplier(parameter: torch.Tensor | None,
                            minimum: float, maximum: float) -> None:
    """Keep a log scale multiplier inside its bounds after an optimiser step.

    The forward pass uses ``exp(p).clamp(min, max)``, whose gradient is zero
    once ``p`` has left the interval. Without this projection a multiplier
    that overshoots a bound stays there for the rest of training, even when
    the loss would pull it back.
    """
    if parameter is not None:
        parameter.clamp_(math.log(minimum), math.log(maximum))


def _scale_override(linear: nn.Linear, rotation: nn.Module,
                    quant_cfg: QuantConfig,
                    state: dict[str, torch.Tensor]) -> torch.Tensor | None:
    multiplier = state.get("scale_multiplier")
    if multiplier is None:
        return None
    with torch.no_grad():
        # Rotate in fp32, exactly as QuantLinear.from_linear does. Rotating an
        # fp16/bf16 weight rounds the rotated values to that dtype before the
        # RMS, which moved a few percent of the stored scales away from the
        # packed candidate the selection gate had scored.
        rotated = rotation.rotate_weight(linear.weight.detach().float())
        rms = group_scales_rms(rotated, quant_cfg.group_size)
        return rms * multiplier.to(device=rms.device, dtype=rms.dtype)


def _packed_cpu_block(source: nn.Module, global_name: str,
                      quant_cfg: QuantConfig, patch_cfg: PatchConfig,
                      seed_by_name: dict[str, int],
                      states: dict[str, dict[str, torch.Tensor]] | None,
                      activation_means: dict[str, torch.Tensor] | None = None,
                      device="cpu") -> nn.Module:
    """Build an exact packed block for held-out selection on ``device``.

    The historical name is retained for compatibility. CPU remains the default
    and the MPS path still selects on CPU, while high-memory CUDA experiments
    can keep this otherwise dominant scale-search/replay work on the GPU.
    """
    device = torch.device(device)
    block = copy.deepcopy(source).to(device=device, dtype=torch.float32).eval()
    for relative, linear in _target_linears(block):
        full_name = f"{global_name}.{relative}"
        if full_name not in seed_by_name:
            continue
        selected_quant = quant_config_for(patch_cfg, full_name)
        rotation_kind = RandomizedHadamard if states is None else ButterflyRotation
        rotation = rotation_kind(
            linear.in_features, block=patch_cfg.block,
            seed=seed_by_name[full_name], device=device)
        state = states[relative] if states is not None else None
        if state is not None:
            rotation.theta.data.copy_(state["theta"])
            commit_rotation_storage(rotation, patch_cfg.rotation_storage_dtype)
        rotation.requires_grad_(False).eval()
        scales_override = (
            _scale_override(linear, rotation, selected_quant, state)
            if state is not None else None)
        qlinear = QuantLinear.from_linear(
            linear, selected_quant,
            weight_rotation=rotation, act_rotation=rotation,
            scales_override=scales_override,
            fallback=True, fallback_dtype=torch.float32,
            activation_bits=patch_cfg.activation_bits)
        if selected_quant.bias_correction in {"mean", "length_mean"}:
            mean = (activation_means or {}).get(full_name)
            if mean is None:
                raise ValueError(
                    f"mean bias correction requires activation mean for {full_name}"
                )
            qlinear.apply_mean_bias_correction(linear.weight, mean)
        parent, attr = get_parent(block, relative)
        setattr(parent, attr, qlinear)
    return block


def _recovery_needs_source(recovery: dict[str, Any]) -> bool:
    """Whether distillation will read each layer's retained source weight."""
    return bool(
        int(recovery.get("distill_code_refresh_interval", 0))
        or (int(recovery.get("distill_lora_rank", 0))
            and str(recovery.get("distill_lora_init", "zero")) == "residual_svd"))


def _patch_source_block(source: nn.Module, global_name: str,
                        quant_cfg: QuantConfig, patch_cfg: PatchConfig,
                        seed_by_name: dict[str, int],
                        states: dict[str, dict[str, torch.Tensor]] | None,
                        activation_means: dict[str, torch.Tensor] | None = None,
                        ) -> int:
    targets = _target_linears(source)
    patched = 0
    for relative, linear in targets:
        full_name = f"{global_name}.{relative}"
        if full_name not in seed_by_name:
            continue
        selected_quant = quant_config_for(patch_cfg, full_name)
        source_device, source_dtype = linear.weight.device, linear.weight.dtype
        stage = source_device.type == "mps" and patch_cfg.fallback
        work = cpu_staging_linear(linear) if stage else linear
        state = states[relative] if states is not None else None
        if state is None:
            rotation = RandomizedHadamard(
                linear.in_features, block=patch_cfg.block,
                seed=seed_by_name[full_name], device=work.weight.device)
        else:
            rotation = ButterflyRotation(
                linear.in_features, block=patch_cfg.block,
                seed=seed_by_name[full_name], device=work.weight.device)
            rotation.theta.data.copy_(
                state["theta"].to(rotation.theta.device))
            commit_rotation_storage(rotation, patch_cfg.rotation_storage_dtype)
        rotation.requires_grad_(False).eval()
        scales_override = (
            _scale_override(work, rotation, selected_quant, state)
            if state is not None else None)
        qlinear = QuantLinear.from_linear(
            work, selected_quant,
            weight_rotation=rotation, act_rotation=rotation,
            scales_override=scales_override,
            fallback=patch_cfg.fallback, fallback_dtype=source_dtype,
            activation_bits=patch_cfg.activation_bits)
        if selected_quant.bias_correction in {"mean", "length_mean"}:
            mean = (activation_means or {}).get(full_name)
            if mean is None:
                raise ValueError(
                    f"mean bias correction requires activation mean for {full_name}"
                )
            qlinear.apply_mean_bias_correction(work.weight, mean)
        if _recovery_needs_source(patch_cfg.train_rotation or {}):
            # Adapters are not attached here: residual-SVD LoRA is initialised
            # from this source when distillation starts, so block training and
            # the activations it propagates never see an untrained adapter.
            qlinear.retain_recovery_source(linear.weight)
        if stage:
            qlinear.to(device=source_device, dtype=source_dtype)
        parent, attr = get_parent(source, relative)
        setattr(parent, attr, qlinear)
        patched += 1
    return patched


def teacher_union(call: TeacherCall, stop=None) -> SparseTeacherTarget:
    cut = slice(None, stop)
    return SparseTeacherTarget(call.topk_indices[:, cut], call.topk_log_probs[:, cut],
                               call.topk_valid_mask[:, cut], call.tail_log_prob[:, cut],
                               call.temperature, call.vocabulary_size)


def validate_teacher_probabilities(call: TeacherCall) -> None:
    if call.topk_valid_mask is not None:
        teacher_union(call).validate()
        return
    indices, selected, tail = call.topk_indices, call.topk_log_probs, call.tail_log_prob
    if indices.shape != selected.shape or selected.shape[:-1] != tail.shape:
        raise ValueError("top-k teacher probability shapes disagree")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("top-k teacher indices must be integers")
    if (indices.shape[-1] < 1 or indices.shape[-1] > call.vocabulary_size
            or (indices < 0).any() or (indices >= call.vocabulary_size).any()):
        raise ValueError("top-k teacher indices do not match the vocabulary")
    if (indices.sort(dim=-1).values.diff(dim=-1) == 0).any():
        raise ValueError("top-k teacher indices must be unique")
    if indices.shape[-1] == call.vocabulary_size and not torch.isneginf(tail).all():
        raise ValueError("a full-vocabulary teacher target cannot have tail mass")
    buckets = torch.cat((selected, tail.unsqueeze(-1)), dim=-1).float()
    if not torch.allclose(torch.logsumexp(buckets, dim=-1),
                          torch.zeros_like(tail, dtype=torch.float32), atol=2e-5):
        raise ValueError("top-k teacher probabilities must preserve total mass")


def validate_teacher_target(call: TeacherCall, temperature: float,
                            vocabulary_size: int | None = None) -> None:
    if call.logits is not None:
        return
    required = (call.topk_indices, call.topk_log_probs, call.tail_log_prob,
                call.temperature, call.vocabulary_size)
    if any(value is None for value in required):
        raise ValueError("legacy top-k teacher targets lack full probability mass; recapture them")
    if call.temperature != temperature:
        raise ValueError("top-k teacher temperature changed; recapture teacher targets")
    if vocabulary_size is not None and call.vocabulary_size != vocabulary_size:
        raise ValueError("top-k teacher and student vocabulary sizes differ")
    validate_teacher_probabilities(call)


def topk_teacher_kl(student_log_prob: torch.Tensor, call: TeacherCall,
                    temperature: float) -> torch.Tensor:
    validate_teacher_target(call, temperature, student_log_prob.shape[-1])
    if call.topk_valid_mask is not None:
        return sparse_teacher_kl(student_log_prob, teacher_union(call, -1))
    indices = call.topk_indices[:, :-1].to(student_log_prob.device, torch.int64)
    teacher = call.topk_log_probs[:, :-1].to(student_log_prob.device, torch.float32)
    student = torch.gather(student_log_prob, -1, indices)
    if indices.shape[-1] < student_log_prob.shape[-1]:
        tail = call.tail_log_prob[:, :-1].to(student_log_prob.device, torch.float32)
        teacher = torch.cat((teacher, tail.unsqueeze(-1)), dim=-1)
        student_tail = teacher_tail_log_probability(student_log_prob, indices)
        student = torch.cat((student, student_tail.unsqueeze(-1)), dim=-1)
    probability = teacher.exp()
    positive = probability > 0
    log_ratio = torch.where(positive, teacher, 0) - torch.where(positive, student, 0)
    return (probability * log_ratio).sum(dim=-1)


def _teacher_call_loss(model: nn.Module, call: TeacherCall, device,
                       compute_dtype: torch.dtype,
                       config: BlockRotationTrainConfig) -> torch.Tensor:
    inputs = _tree_to(call.inputs, device, compute_dtype)
    if "input_ids" not in inputs:
        raise ValueError("distillation batches require input_ids")
    inputs.setdefault("use_cache", False)
    output = model(**{key: value for key, value in inputs.items()
                      if key not in ("response_mask", "labels")})
    student = output.logits if hasattr(output, "logits") else output[0]
    student = student[:, :-1].float()
    labels = inputs["input_ids"][:, 1:]
    mask = inputs.get("attention_mask")
    if mask is None:
        token_mask = torch.ones_like(labels, dtype=torch.float32)
    else:
        token_mask = mask[:, 1:].float()
    if "response_mask" in inputs:
        if inputs["response_mask"].shape != inputs["input_ids"].shape:
            raise ValueError("response mask must match input IDs")
        token_mask = token_mask * inputs["response_mask"][:, 1:].float()
    denominator = token_mask.sum().clamp_min(1.0)

    total = student.new_zeros(())
    if config.distill_kl_weight:
        temperature = config.distill_temperature
        student_log_prob = F.log_softmax(student / temperature, dim=-1)
        if call.logits is not None:
            teacher = call.logits.to(
                device=device, dtype=torch.float32
            )[:, :-1]
            teacher_prob = F.softmax(teacher / temperature, dim=-1)
            token_kl = F.kl_div(
                student_log_prob, teacher_prob, reduction="none"
            ).sum(dim=-1)
        else:
            token_kl = topk_teacher_kl(student_log_prob, call, temperature)
        kl = (token_kl * token_mask).sum() / denominator
        total = total + config.distill_kl_weight * kl * temperature ** 2
    if config.distill_ce_weight:
        token_ce = F.cross_entropy(
            student.reshape(-1, student.shape[-1]), labels.reshape(-1),
            reduction="none").reshape_as(labels)
        ce = (token_ce * token_mask).sum() / denominator
        total = total + config.distill_ce_weight * ce
    return total


@torch.no_grad()
def _distill_eval_loss(model: nn.Module, calls: Sequence[TeacherCall], device,
                       compute_dtype: torch.dtype,
                       config: BlockRotationTrainConfig) -> float:
    values = [float(_teacher_call_loss(
        model, call, device, compute_dtype, config).item()) for call in calls]
    if any(not math.isfinite(value) for value in values):
        raise FloatingPointError("recovery produced a non-finite evaluation loss")
    return sum(values) / max(len(values), 1)


def _parameter_snapshot(parameters: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return [parameter.detach().cpu().float().clone()
            for parameter in parameters]


def _restore_parameter_snapshot(parameters: Sequence[torch.Tensor],
                                snapshot: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for parameter, value in zip(parameters, snapshot):
            parameter.copy_(value.to(parameter.device, parameter.dtype))


class _MasterParameters:
    """FP32 optimiser masters for parameters deployed at another precision.

    The optimiser steps ``masters``. After every step and every restore the
    model's own parameters are set to the masters rounded to their deployed
    storage dtype, so each forward pass, validation and selection uses exactly
    the values that are committed, and the final values are storage-dtype
    values. Gradients still flow to the model's parameters; :meth:`load_grads`
    copies them to the masters in FP32 before clipping and stepping. Adam on an
    FP16 parameter made angles non-finite after one step, and BF16 updates
    below half an ulp rounded to zero. An FP32 parameter deployed in FP32 is
    its own master, which leaves that path unchanged.
    """

    def __init__(self, parameters: Sequence[nn.Parameter],
                 storage_dtypes: Sequence[torch.dtype]):
        self.parameters = list(parameters)
        self.storage_dtypes = list(storage_dtypes)
        self.masters = [
            parameter if (parameter.dtype == torch.float32
                          and dtype == torch.float32)
            else nn.Parameter(parameter.detach().float().clone())
            for parameter, dtype in zip(self.parameters, self.storage_dtypes)]
        self.store()

    def _separate(self):
        return [(parameter, master, dtype) for parameter, master, dtype in zip(
            self.parameters, self.masters, self.storage_dtypes)
            if master is not parameter]

    def zero_grad(self) -> None:
        for parameter in self.parameters + self.masters:
            parameter.grad = None

    def load_grads(self) -> None:
        for parameter, master, _ in self._separate():
            master.grad = (None if parameter.grad is None
                           else parameter.grad.detach().float().clone())
            parameter.grad = None

    @torch.no_grad()
    def store(self) -> None:
        for parameter, master, dtype in self._separate():
            parameter.copy_(master.detach().to(dtype))

    def snapshot(self) -> list[torch.Tensor]:
        return _parameter_snapshot(self.masters)

    def restore(self, snapshot: Sequence[torch.Tensor]) -> None:
        _restore_parameter_snapshot(self.masters, snapshot)
        self.store()


def _packed_snapshot(modules: Sequence[QuantLinear]) -> list[dict[str, Any]]:
    return [module.packed_state() for module in modules]


def _restore_packed_snapshot(modules: Sequence[QuantLinear],
                             snapshot: Sequence[dict[str, Any]]) -> None:
    if len(snapshot) != len(modules):
        raise ValueError("packed-state snapshot does not match the model")
    for module, state in zip(modules, snapshot):
        module.load_packed_state(state)


def _parameter_name_matches(name: str, patterns: Sequence[str]) -> bool:
    return any(
        fnmatch.fnmatchcase(name, pattern)
        if any(char in pattern for char in "*?[") else pattern in name
        for pattern in patterns)


@torch.no_grad()
def _distill_eval_without_lora(model: nn.Module,
                               calls: Sequence[TeacherCall], device,
                               compute_dtype: torch.dtype,
                               config: BlockRotationTrainConfig) -> float:
    """Evaluate the packed block model before any optional LoRA residual."""
    saved = []
    for module in model.modules():
        if isinstance(module, QuantLinear) and module.lora_B is not None:
            saved.append((module, module.lora_B.detach().clone()))
            module.lora_B.zero_()
    try:
        return _distill_eval_loss(
            model, calls, device, compute_dtype, config)
    finally:
        for module, value in saved:
            module.lora_B.copy_(value)


def _distill_step_calls(
    calls: Sequence[TeacherCall], step: int, batches_per_step: int
) -> list[TeacherCall]:
    if batches_per_step <= 0 or batches_per_step >= len(calls):
        return list(calls)
    start = ((step - 1) * batches_per_step) % len(calls)
    return [calls[(start + offset) % len(calls)]
            for offset in range(batches_per_step)]


def _save_distill_checkpoint(path: str, state: dict[str, Any], *, first: bool) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(state, temporary)
        if not first:
            os.replace(temporary, destination)
            return
        # A separate reservation works on Drive mounts without hard links.
        # Claim it late, so a failed serialization never touches the destination.
        reservation = destination.with_suffix(destination.suffix + ".claim")
        reservation.touch(exist_ok=False)
        try:
            if destination.exists():
                raise FileExistsError(f"distillation checkpoint exists: {destination}")
            os.replace(temporary, destination)
        finally:
            reservation.unlink(missing_ok=True)
    finally:
        temporary.unlink(missing_ok=True)


def distillation_loss_contract(config: BlockRotationTrainConfig) -> dict[str, Any]:
    contract = {
        "target": "full-mass-topk-tail-v1",
        "temperature": config.distill_temperature,
        "kl_weight": config.distill_kl_weight,
        "ce_weight": config.distill_ce_weight,
        "teacher_topk": config.distill_teacher_topk,
    }
    if config.distill_teacher_required_ids or config.distill_teacher_include_response_ids:
        contract.update({
            "target": "full-mass-topk-union-tail-v1",
            "required_ids": list(config.distill_teacher_required_ids),
            "include_response_ids": config.distill_teacher_include_response_ids,
            "response_mask": "target-position-v1",
        })
    return contract


def _distill_contract(model, train, validation, selection, config, compute_dtype, recipe):
    """Identify the immutable starting point, before enabling any trainable state."""
    from .ternary_global_state import vocabulary_state
    from .ternary_state import content_digest, source_state_digest

    settings = asdict(config)
    for key in ("distill_checkpoint_path", "distill_checkpoint_interval", "distill_resume"):
        settings.pop(key)
    # Order matters: Adam and the snapshots use positional parameter lists.
    # The retained dense weights used by SVD and code refresh are not buffers.
    layers = [
        (name, module._recovery_source_weight,
         asdict(module._quant_config) if module._quant_config is not None else None,
         module.activation_bits, module.fallback, module._fallback_dtype,
         module.lora_alpha, getattr(module.act_rotation, "block", None))
        for name, module in model.named_modules() if isinstance(module, QuantLinear)
    ]

    def calls_digest(records):
        # asdict would deep-copy every teacher tensor before hashing.
        return content_digest([vars(call) for call in records])

    return {
        "seed": recipe.get("seed", torch.initial_seed()),
        "config": content_digest((settings, recipe, compute_dtype)),
        "source": source_state_digest(model),
        "vocabulary": content_digest(vocabulary_state(model)),
        "layers": content_digest(layers),
        "layout": content_digest((
            [(name, type(m).__module__, type(m).__qualname__) for name, m in model.named_modules()],
            [name for name, _ in model.named_parameters()],
        )),
        "train": calls_digest(train),
        "validation": calls_digest(validation),
        "selection": calls_digest(selection),
    }


def _load_distill_checkpoint(path: str, loss_contract: dict[str, Any],
                             contract: dict[str, Any]) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != "rotquant-distill-v3":
        raise ValueError("legacy or invalid distillation checkpoint; start a fresh recovery run")
    if state.get("loss_contract") != loss_contract:
        raise ValueError("distillation checkpoint loss changed; start a fresh recovery run")
    if state.get("contract") != contract:
        raise ValueError("distillation checkpoint source/data/config identity mismatch; "
                         "start a fresh recovery run")
    return state


def validate_recovery_inputs(model: nn.Module, calls: Sequence[TeacherCall],
                             config: BlockRotationTrainConfig) -> None:
    if config.distill_kl_weight:
        for call in calls:
            validate_teacher_target(call, config.distill_temperature)
    residual_lora = (config.distill_lora_rank
                     and config.distill_lora_init == "residual_svd")
    for name, module in model.named_modules():
        if not isinstance(module, QuantLinear):
            continue
        if config.distill_code_refresh_interval:
            if (module._quant_config is not None
                    and module._quant_config.error_comp == "gptq"):
                raise ValueError(
                    "GPTQ recovery code refresh requires calibrated Hessians and "
                    "packed-state rollback; use fixed codes with "
                    "distill_code_refresh_interval=0")
            issue = module.code_refresh_unsupported_reason()
            if issue is not None:
                raise ValueError(
                    f"recovery code refresh cannot keep {name} exact: {issue}; "
                    "use fixed codes with distill_code_refresh_interval=0")
            if module._recovery_source_weight is None:
                raise ValueError(
                    f"recovery code refresh needs the retained source weight of "
                    f"{name}; set distill_code_refresh_interval before block "
                    "training patches the model")
        if (residual_lora and module.lora_A is None
                and module._recovery_source_weight is None):
            raise ValueError(
                f"residual_svd LoRA needs the retained source weight of {name}; "
                "set distill_lora_init='residual_svd' before block training "
                "patches the model, or use distill_lora_init='zero'")


def recovery_patience_exhausted(stale_steps: int, config: BlockRotationTrainConfig) -> bool:
    patience = config.distill_early_stopping_patience
    return patience > 0 and stale_steps >= patience


def distill_packed_model(model: nn.Module, calls: Sequence[TeacherCall], device,
                         compute_dtype: torch.dtype,
                         config: BlockRotationTrainConfig, *,
                         recipe: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fine-tune deployed parameters and select on disjoint teacher calls."""
    from .ternary_numerics import stable_qwen_fallbacks

    with stable_qwen_fallbacks(model) as numerics:
        resolved = {**(recipe or {}), "numerics": numerics}
        stats = _distill_packed_model(model, calls, device, compute_dtype, config, resolved)
        stats["numerics"] = numerics
        return stats


def _distill_packed_model(model: nn.Module, calls: Sequence[TeacherCall], device,
                          compute_dtype: torch.dtype,
                          config: BlockRotationTrainConfig, recipe: dict[str, Any]) -> dict[str, Any]:
    required = (config.distill_train_batches
                + config.distill_validation_batches
                + config.distill_selection_batches)
    if len(calls) < required:
        raise ValueError(f"distillation requires {required} teacher calls")
    validate_recovery_inputs(model, calls[:required], config)
    train_end = config.distill_train_batches
    validation_end = train_end + config.distill_validation_batches
    train_calls = calls[:train_end]
    validation_calls = calls[train_end:validation_end]
    selection_calls = calls[validation_end:required]
    checkpoint_path = config.distill_checkpoint_path
    checkpoint = None
    contract = None
    existing = checkpoint_path and Path(checkpoint_path).exists()
    if existing and not config.distill_resume and config.distill_checkpoint_interval:
        raise FileExistsError("distillation checkpoint exists; enable resume or choose a fresh path")
    if checkpoint_path and (config.distill_checkpoint_interval or config.distill_resume):
        contract = _distill_contract(model, train_calls, validation_calls, selection_calls,
                                     config, compute_dtype, recipe)
    if existing and config.distill_resume:
        checkpoint = _load_distill_checkpoint(
            checkpoint_path, distillation_loss_contract(config), contract)
        if (config.distill_code_refresh_interval
                and ("packed_state" not in checkpoint
                     or "best_packed_state" not in checkpoint)):
            raise ValueError(
                "distillation checkpoint lacks the packed state that code "
                "refresh changes; start a fresh recovery run")
    refresh = bool(config.distill_code_refresh_interval)
    first_checkpoint = checkpoint is None

    model.eval().requires_grad_(False)
    rotation_params = []
    rotation_modules = []
    seen_rotations = set()
    scale_params = []
    lora_params = []
    existing_params = []
    existing_names = []
    quant_linears = []
    for module in model.modules():
        if not isinstance(module, QuantLinear):
            continue
        quant_linears.append(module)
        if config.distill_train_scales:
            scale_params.append(module.enable_scale_finetuning(
                config.distill_scale_multiplier_min,
                config.distill_scale_multiplier_max))
        if config.distill_lora_rank:
            # Residual-SVD adapters start from the packed layer as it is now,
            # at the start of distillation; block training never saw them.
            residual = (module.recovery_residual()
                        if config.distill_lora_init == "residual_svd"
                        and module.lora_A is None else None)
            lora_params.extend(module.enable_lora(
                config.distill_lora_rank, config.distill_lora_alpha,
                init=config.distill_lora_init, residual=residual,
                oversample=config.distill_lora_svd_oversample,
                niter=config.distill_lora_svd_niter))
            del residual
        rotation = module.act_rotation
        if (config.distill_train_rotations
                and isinstance(rotation, ButterflyRotation)
                and id(rotation) not in seen_rotations):
            seen_rotations.add(id(rotation))
            rotation.theta.requires_grad_(True)
            rotation.train(True)
            rotation_modules.append(rotation)
            rotation_params.append(rotation.theta)
    quant_parameter_ids = {
        id(parameter)
        for module in quant_linears
        for parameter in module.parameters()
    }
    for name, parameter in model.named_parameters():
        if (id(parameter) in quant_parameter_ids
                or not _parameter_name_matches(
                    name, config.distill_existing_patterns)):
            continue
        parameter.requires_grad_(True)
        existing_names.append(name)
        existing_params.append(parameter)
    if (not scale_params and not rotation_params and not lora_params
            and not existing_params):
        raise ValueError("distillation found no trainable packed parameters")

    parameters = rotation_params + scale_params + lora_params + existing_params
    # The optimiser steps FP32 masters; the model holds their values rounded
    # to the dtype each parameter is deployed in (rotation storage dtype,
    # FP16 adapters, the model's own dtype for existing parameters).
    masters = _MasterParameters(
        parameters,
        [parameter.dtype for parameter in rotation_params]
        + [torch.float32] * len(scale_params)
        + [_LORA_STORAGE_DTYPE] * len(lora_params)
        + [parameter.dtype for parameter in existing_params])
    master_groups = []
    start = 0
    for group in (rotation_params, scale_params, lora_params, existing_params):
        master_groups.append(masters.masters[start:start + len(group)])
        start += len(group)
    rotation_masters, scale_masters, lora_masters, existing_masters = master_groups

    def capture_state():
        # Parameters alone do not describe a refreshed layer: a refresh
        # replaces its codes and folds the multiplier into the base scales.
        return (masters.snapshot(),
                _packed_snapshot(quant_linears) if refresh else None)

    def restore_state(state):
        parameter_snapshot, packed_snapshot = state
        masters.restore(parameter_snapshot)
        if packed_snapshot is not None:
            _restore_packed_snapshot(quant_linears, packed_snapshot)

    initial_state = capture_state()
    angle_reference = [master.detach().clone() for master in rotation_masters]
    groups = []
    if rotation_masters:
        groups.append({"params": rotation_masters, "lr": config.distill_lr})
    if scale_masters:
        groups.append({"params": scale_masters, "lr": config.distill_scale_lr})
    if lora_masters:
        groups.append({"params": lora_masters, "lr": config.distill_lora_lr})
    if existing_masters:
        groups.append({
            "params": existing_masters,
            "lr": config.distill_existing_lr,
            "weight_decay": config.distill_existing_weight_decay,
        })
    optimizer = torch.optim.Adam(groups)

    initial_train = _distill_eval_loss(
        model, train_calls, device, compute_dtype, config)
    initial_validation = _distill_eval_loss(
        model, validation_calls, device, compute_dtype, config)
    reference_selection = _distill_eval_without_lora(
        model, selection_calls, device, compute_dtype, config)
    best_validation = initial_validation
    patience_validation = initial_validation
    best_step = 0
    best_state = initial_state
    stale_steps = 0
    steps_run = 0
    resumed = False
    start_step = 1
    if checkpoint is not None:
        if int(checkpoint.get("parameter_count", -1)) != len(parameters):
            raise ValueError("distillation checkpoint parameter layout changed")
        restore_state((checkpoint["parameters"],
                       checkpoint.get("packed_state") if refresh else None))
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_state = (checkpoint["best_snapshot"],
                      checkpoint.get("best_packed_state") if refresh else None)
        best_validation = float(checkpoint["best_validation"])
        patience_validation = float(checkpoint["patience_validation"])
        best_step = int(checkpoint["best_step"])
        stale_steps = int(checkpoint["stale_steps"])
        steps_run = int(checkpoint["steps_run"])
        start_step = steps_run + 1
        if recovery_patience_exhausted(stale_steps, config):
            start_step = config.distill_steps + 1
        resumed = True

    for step in range(start_step, config.distill_steps + 1):
        optimizer.zero_grad()
        masters.zero_grad()
        train_value = 0.0
        step_calls = _distill_step_calls(
            train_calls, step, config.distill_batches_per_step
        )
        for call in step_calls:
            loss = _teacher_call_loss(
                model, call, device, compute_dtype, config)
            if not torch.isfinite(loss):
                raise FloatingPointError("recovery produced a non-finite training loss")
            train_value += float(loss.detach().item()) / len(step_calls)
            (loss / len(step_calls)).backward()
        masters.load_grads()
        if rotation_masters and config.distill_angle_l2:
            angle_loss = torch.stack([
                (master - reference).pow(2).mean()
                for master, reference in zip(
                    rotation_masters, angle_reference)
            ]).mean()
            (config.distill_angle_l2 * angle_loss).backward()
        if any(master.grad is not None and not torch.isfinite(master.grad).all()
               for master in masters.masters):
            raise FloatingPointError("recovery produced non-finite gradients; no optimiser step applied")
        if config.distill_max_grad_norm:
            torch.nn.utils.clip_grad_norm_(
                masters.masters, config.distill_max_grad_norm)
        optimizer.step()
        masters.store()
        for module in quant_linears:
            _project_log_multiplier(
                module._log_scale_multiplier,
                module._scale_multiplier_min, module._scale_multiplier_max)
        if (config.distill_code_refresh_interval
                and step % config.distill_code_refresh_interval == 0):
            for module in quant_linears:
                module.refresh_quantization()
        steps_run = step

        validated = (
            step % config.distill_validation_interval == 0
            or step == config.distill_steps
        )
        if validated:
            validation = _distill_eval_loss(
                model, validation_calls, device, compute_dtype, config)
            if validation < best_validation:
                best_validation = validation
                best_step = step
                best_state = capture_state()
            threshold = patience_validation * (
                1.0 - config.distill_validation_min_improvement)
            if validation < threshold:
                patience_validation = validation
                stale_steps = 0
            else:
                stale_steps += 1
        if (checkpoint_path and config.distill_checkpoint_interval
                and step % config.distill_checkpoint_interval == 0):
            current_parameters, current_packed = capture_state()
            state = {
                "format": "rotquant-distill-v3",
                "loss_contract": distillation_loss_contract(config),
                "contract": contract,
                "parameter_count": len(parameters),
                "parameters": current_parameters,
                "optimizer": optimizer.state_dict(),
                "best_snapshot": best_state[0],
                "best_validation": best_validation,
                "patience_validation": patience_validation,
                "best_step": best_step,
                "stale_steps": stale_steps,
                "steps_run": steps_run,
            }
            if refresh:
                state["packed_state"] = current_packed
                state["best_packed_state"] = best_state[1]
            _save_distill_checkpoint(checkpoint_path, state, first=first_checkpoint)
            first_checkpoint = False
        if validated and recovery_patience_exhausted(stale_steps, config):
            break

    # Restoring the best state restores exactly the model that was validated
    # at ``best_step``, refreshed codes and scales included. Refreshing again
    # here, as an earlier version did, produced a third state that neither the
    # validation nor the selection gate had seen.
    restore_state(best_state)
    candidate_state = capture_state()
    candidate_train = _distill_eval_loss(
        model, train_calls, device, compute_dtype, config)
    candidate_validation = _distill_eval_loss(
        model, validation_calls, device, compute_dtype, config)
    candidate_selection = _distill_eval_loss(
        model, selection_calls, device, compute_dtype, config)
    accepted = candidate_selection <= reference_selection * (
        1.0 - config.distill_selection_min_improvement)
    # A rejected run restores the pre-distillation packed state bit for bit.
    restore_state(candidate_state if accepted else initial_state)

    scale_multiplier_values = [
        module.scale_finetuning_multiplier().detach().cpu().reshape(-1)
        for module in quant_linears
        if module.scale_finetuning_multiplier() is not None]
    scale_multipliers = (
        torch.cat(scale_multiplier_values) if scale_multiplier_values else None)
    for module in quant_linears:
        module.commit_scale_finetuning()
        if accepted:
            module.commit_lora(_LORA_STORAGE_DTYPE)
        else:
            module.disable_lora()
        module.drop_recovery_source()
    for rotation in rotation_modules:
        rotation.requires_grad_(False).eval()
    for parameter in existing_params:
        parameter.requires_grad_(False)
    del optimizer
    # Measured after the commit loop: committing rounds scales and adapters to
    # their storage precision and a rejected run removes its adapters, so only
    # now is this the model that is deployed.
    final_train = _distill_eval_loss(
        model, train_calls, device, compute_dtype, config)
    final_validation = _distill_eval_loss(
        model, validation_calls, device, compute_dtype, config)

    logger.info(
        "end-to-end distillation: train %.6f -> candidate %.6f -> deployed "
        "%.6f; validation %.6f -> candidate %.6f -> deployed %.6f at step "
        "%d/%d; held-out %.6f vs %.6f (%s)",
        initial_train, candidate_train, final_train,
        initial_validation, candidate_validation, final_validation,
        best_step, steps_run, candidate_selection, reference_selection,
        "accepted" if accepted else "restored block model")
    return {
        "steps": config.distill_steps,
        "steps_run": steps_run,
        "best_step": best_step,
        "stopped_early": steps_run < config.distill_steps,
        "resumed": resumed,
        "checkpoint_path": checkpoint_path,
        "checkpoint_contract": contract,
        "batches_per_step": (
            config.distill_batches_per_step or config.distill_train_batches
        ),
        "validation_interval": config.distill_validation_interval,
        "teacher_topk": config.distill_teacher_topk,
        "loss_contract": distillation_loss_contract(config),
        "selection_kl_objective": (
            "coarsened_topk_tail_kl" if any(
                call.logits is None for call in selection_calls) else "dense_teacher_kl"),
        "accepted": accepted,
        "lora_rank": config.distill_lora_rank,
        "lora_init": config.distill_lora_init,
        "lora_retained": bool(accepted and config.distill_lora_rank),
        "train_rotations": config.distill_train_rotations,
        "train_scales": config.distill_train_scales,
        "code_refresh_interval": config.distill_code_refresh_interval,
        "existing_parameter_names": existing_names,
        "existing_parameter_bytes": sum(
            parameter.numel() * parameter.element_size()
            for parameter in existing_params),
        "adapter_parameter_bytes": sum(
            module.adapter_state_bytes() for module in quant_linears),
        "train_batches": config.distill_train_batches,
        "validation_batches": config.distill_validation_batches,
        "selection_batches": config.distill_selection_batches,
        "initial_train_loss": initial_train,
        "candidate_train_loss": candidate_train,
        "final_train_loss": final_train,
        "initial_validation_loss": initial_validation,
        "candidate_validation_loss": candidate_validation,
        "best_validation_loss": best_validation,
        "final_validation_loss": final_validation,
        "selection_candidate_loss": candidate_selection,
        "selection_reference_loss": reference_selection,
        "scale_multiplier_mean": (
            float(scale_multipliers.mean().item())
            if scale_multipliers is not None else None),
        "scale_multiplier_min": (
            float(scale_multipliers.min().item())
            if scale_multipliers is not None else None),
        "scale_multiplier_max": (
            float(scale_multipliers.max().item())
            if scale_multipliers is not None else None),
    }


def _validate_block_quant_configs(patch_cfg: PatchConfig,
                                  config: BlockRotationTrainConfig) -> None:
    """Reject proxy/deploy mismatches before any layer is replaced."""
    quant_configs = [patch_cfg.quant, *patch_cfg.layer_quant.values()]
    for quant_cfg in quant_configs:
        if config.learn_scales:
            issue = _learned_scale_issue(quant_cfg)
            if issue is not None:
                raise ValueError(issue)
        if config.distill_steps and config.distill_code_refresh_interval:
            issue = code_refresh_config_issue(quant_cfg)
            if issue is not None:
                raise ValueError(
                    f"recovery code refresh cannot keep the packed format "
                    f"exact: {issue}; use distill_code_refresh_interval=0")


def train_and_patch_blocks(model: nn.Module, patch_cfg: PatchConfig,
                           calls: dict[str, list[BlockCall]],
                           distill_calls: Sequence[TeacherCall] | None = None,
                           activation_means: dict[str, torch.Tensor] | None = None,
                           stats_out: dict[str, Any] | None = None) -> nn.Module:
    """Train, validate, exact-held-out-select, and pack transformer blocks."""
    if patch_cfg.rotation not in ("butterfly", "learned_butterfly", "structured"):
        raise ValueError("block rotation training requires rotation='butterfly'")
    if patch_cfg.mode not in ("consistent", "fused_inverse"):
        raise ValueError("block rotation training requires a consistent patch mode")
    if patch_cfg.quant.error_comp == "gptq":
        raise ValueError("block rotation training with GPTQ is not implemented")
    config = BlockRotationTrainConfig(**(patch_cfg.train_rotation or {}))
    _validate_block_quant_configs(patch_cfg, config)
    recipe = None
    if config.distill_steps and (config.distill_checkpoint_interval or config.distill_resume):
        from .ternary_state import source_state_digest
        recipe = asdict(patch_cfg)
        recipe.pop("train_rotation")  # resolved separately, without checkpoint controls
        recipe["dense_source"] = source_state_digest(model)
        recipe["run_seed"] = torch.initial_seed()
    blocks = find_transformer_blocks(model)
    include = tuple(patch_cfg.include) if patch_cfg.include is not None else None
    exclude = tuple(patch_cfg.exclude or ())
    targets = [(name, module) for name, module in model.named_modules()
               if isinstance(module, nn.Linear)
               and (include is None or any(term in name for term in include))
               and not any(term in name for term in exclude)]
    seed_by_name = {name: patch_cfg.seed + i for i, (name, _) in enumerate(targets)}
    covered = {f"{block_name}.{relative}"
               for block_name, block in blocks
               for relative, _ in _target_linears(block)}
    device = next(model.parameters()).device
    compute_dtype = next(model.parameters()).dtype
    # Exact candidate/reference packing is expensive for large blocks. CUDA has
    # the bandwidth and, for the intended Qwen run, memory to select one block
    # at a time on-device. MPS keeps its established CPU scale-search path.
    selection_device = device if device.type == "cuda" else torch.device("cpu")
    block_stats = []
    total_patched = 0
    propagated_hidden = None

    for index, (global_name, block) in enumerate(blocks):
        source_records = calls[global_name]
        records = (
            _records_with_hidden(source_records, propagated_hidden)
            if config.propagate_quantized_inputs and propagated_hidden is not None
            else source_records)
        states, selection_records, stats = train_fake_quant_block(
            block, global_name, records, patch_cfg.quant,
            patch_cfg, seed_by_name, device, config)
        stats["input_drift_mse"] = _input_drift(records, source_records)
        candidate = _packed_cpu_block(
            block, global_name, patch_cfg.quant, patch_cfg, seed_by_name, states,
            activation_means=activation_means,
            device=selection_device)
        candidate_error = float(_block_loss(
            candidate, selection_records, selection_device, grad=False).item())
        del candidate
        reference = _packed_cpu_block(
            block, global_name, patch_cfg.quant, patch_cfg, seed_by_name, None,
            activation_means=activation_means,
            device=selection_device)
        reference_error = float(_block_loss(
            reference, selection_records, selection_device, grad=False).item())
        del reference
        accepted = candidate_error <= reference_error * (
            1.0 - config.selection_min_improvement)
        selected_states = states if accepted else None
        stats.update({
            "selection_candidate_mse": candidate_error,
            "selection_reference_mse": reference_error,
            "selection_accepted": accepted,
        })
        total_patched += _patch_source_block(
            block, global_name, patch_cfg.quant, patch_cfg,
            seed_by_name, selected_states, activation_means)
        if config.propagate_quantized_inputs and index + 1 < len(blocks):
            propagated_hidden = _replay_block_hidden(
                block, records, device, compute_dtype,
                storage_dtype=source_records[0].output.dtype)
        block_stats.append(stats)
        logger.info(
            "block-trained %d/%d %s: input drift %.6f; train %.6f -> %.6f; "
            "validation %.6f -> %.6f at step %d/%d; held-out %.6f vs FWHT "
            "%.6f (%s)",
            index + 1, len(blocks), global_name,
            stats["input_drift_mse"],
            stats["initial_mse"], stats["final_mse"],
            stats["initial_validation_mse"], stats["final_validation_mse"],
            stats["best_step"], stats["steps_run"],
            candidate_error, reference_error,
            "accepted" if accepted else "restored FWHT")

    uncovered = [name for name, _ in targets if name not in covered]
    if uncovered:
        logger.warning("block training left %d targeted linears unpatched: %s",
                       len(uncovered), uncovered[:3])

    distill_stats = None
    if config.distill_steps:
        if distill_calls is None:
            raise ValueError(
                "distill_steps > 0 requires captured teacher-logit calls")
        distill_stats = distill_packed_model(
            model, distill_calls, device, compute_dtype, config, recipe=recipe)

    if stats_out is not None and block_stats:
        n = len(block_stats)
        stats_out["rotation_train"] = {
            "objective": "block",
            "blocks": n,
            "layers": total_patched,
            "steps": config.steps,
            "learn_scales": config.learn_scales,
            "propagate_quantized_inputs": config.propagate_quantized_inputs,
            "scale_lr": (config.scale_lr if config.scale_lr is not None
                         else config.lr) if config.learn_scales else None,
            "train_batches": config.train_batches,
            "validation_batches": config.validation_batches,
            "selection_batches": config.selection_batches,
            "early_stopping_patience": config.early_stopping_patience,
            "mean_initial_mse": sum(s["initial_mse"] for s in block_stats) / n,
            "mean_final_mse": sum(s["final_mse"] for s in block_stats) / n,
            "mean_initial_validation_mse": sum(
                s["initial_validation_mse"] for s in block_stats) / n,
            "mean_final_validation_mse": sum(
                s["final_validation_mse"] for s in block_stats) / n,
            "mean_best_step": sum(s["best_step"] for s in block_stats) / n,
            "mean_steps_run": sum(s["steps_run"] for s in block_stats) / n,
            "early_stopping_rate": (
                sum(float(s["stopped_early"]) for s in block_stats) / n),
            "mean_input_drift_mse": sum(
                s["input_drift_mse"] for s in block_stats) / n,
            "final_input_drift_mse": block_stats[-1]["input_drift_mse"],
            "selection_acceptance_rate": (
                sum(float(s["selection_accepted"]) for s in block_stats) / n),
            "selection_device": selection_device.type,
            "mean_selection_reference_mse": (
                sum(s["selection_reference_mse"] for s in block_stats) / n),
            "mean_selection_deployed_mse": sum(
                s["selection_candidate_mse"] if s["selection_accepted"]
                else s["selection_reference_mse"] for s in block_stats
            ) / n,
        }
        if config.learn_scales:
            stats_out["rotation_train"].update({
                "mean_scale_multiplier": sum(
                    s["scale_multiplier_mean"] for s in block_stats) / n,
                "min_scale_multiplier": min(
                    s["scale_multiplier_min"] for s in block_stats),
                "max_scale_multiplier": max(
                    s["scale_multiplier_max"] for s in block_stats),
            })
        if distill_stats is not None:
            stats_out["distillation"] = distill_stats
    logger.info("Block-trained and patched %d linear layers", total_patched)
    return model


class _StreamingBlockCalls:
    """Lazily capture one source block after the deployed prefix is patched."""

    def __init__(self, model: nn.Module, dataloader: Iterable, device,
                 blocks: Sequence[tuple[str, nn.Module]], max_batches: int):
        self.model = model
        self.dataloader = (
            dataloader if isinstance(dataloader, Sequence) else list(dataloader)
        )
        self.device = device
        self.blocks = dict(blocks)
        self.max_batches = max_batches

    def __getitem__(self, name: str) -> list[BlockCall]:
        block = self.blocks[name]
        return collect_block_calls(
            self.model,
            self.dataloader,
            self.device,
            blocks=[(name, block)],
            max_batches=self.max_batches,
        )[name]


def train_and_patch_blocks_streamed(
    model: nn.Module,
    patch_cfg: PatchConfig,
    dataloader: Iterable,
    *,
    distill_calls: Sequence[TeacherCall] | None = None,
    activation_means: dict[str, torch.Tensor] | None = None,
    stats_out: dict[str, Any] | None = None,
) -> nn.Module:
    """Train one block at a time without retaining all block activations.

    Each block's source targets are captured only when that block is reached,
    after the preceding blocks have been packed. This naturally exposes the
    current block to deployed-prefix activations while bounding host storage to
    one block's train/validation/selection calls.
    """

    train_config = dict(patch_cfg.train_rotation or {})
    config = BlockRotationTrainConfig(**train_config)
    if not config.stream_blocks:
        raise ValueError("streamed block training requires stream_blocks=true")
    total_batches = (
        config.train_batches
        + config.validation_batches
        + config.selection_batches
    )
    blocks = find_transformer_blocks(model)
    calls = _StreamingBlockCalls(
        model, dataloader, next(model.parameters()).device, blocks, total_batches
    )
    # The lazy captures already include the exactly deployed prefix. Avoid the
    # older in-memory hidden propagation path, which would duplicate that work.
    streamed_cfg = copy.copy(patch_cfg)
    streamed_cfg.train_rotation = dict(train_config)
    streamed_cfg.train_rotation["propagate_quantized_inputs"] = False
    streamed_cfg.train_rotation["stream_blocks"] = False
    result = train_and_patch_blocks(
        model,
        streamed_cfg,
        calls,  # type: ignore[arg-type]
        distill_calls=distill_calls,
        activation_means=activation_means,
        stats_out=stats_out,
    )
    if stats_out is not None and "rotation_train" in stats_out:
        stats_out["rotation_train"].update({
            "stream_blocks": True,
            "deployed_prefix_capture": True,
            "resident_block_call_sets": 1,
        })
    return result
