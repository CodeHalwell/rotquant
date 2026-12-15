"""Held-out greedy trajectory fidelity for quantized causal language models.

Perplexity and teacher-forced KL only measure one-step predictions on a fixed
prefix.  A small perturbation can instead change one greedy token and send the
student down an entirely different continuation.  This module captures source
model continuations before patching, then measures the deployed model on the
same prompts after quantization and recovery training.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .statistics import bootstrap_report


@dataclass(frozen=True)
class TrajectoryConfig:
    batches: int = 4
    prompt_len: int = 64
    new_tokens: int = 32
    # ``build_calib_loader`` starts a fresh C4 stream on each call.  Skipping a
    # substantial prefix prevents these prompts overlapping calibration calls.
    skip: int = 1024
    use_cache: bool = True
    bootstrap_draws: int = 2_000
    bootstrap_seed: int = 17
    prompt_file: str | None = None
    prompt_field: str = "prompt"

    def __post_init__(self) -> None:
        if self.batches < 1:
            raise ValueError("trajectory batches must be >= 1")
        if self.prompt_len < 1 or self.new_tokens < 1:
            raise ValueError("trajectory lengths must be >= 1")
        if self.skip < 0:
            raise ValueError("trajectory skip must be >= 0")
        if self.bootstrap_draws < 1 or self.bootstrap_seed < 0:
            raise ValueError("bootstrap draws must be positive and seed nonnegative")
        if self.prompt_file is not None and not self.prompt_file.strip():
            raise ValueError("prompt_file must be a non-empty path")
        if not self.prompt_field:
            raise ValueError("prompt_field must be non-empty")


@dataclass
class TrajectoryReference:
    inputs: dict[str, torch.Tensor]
    continuation: torch.Tensor
    input_hash: str
    item_id: str | None = None
    domain: str | None = None


def _device_inputs(inputs: Mapping[str, Any], device) -> dict[str, Any]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


def _generation_kwargs(tokenizer, config: TrajectoryConfig) -> dict[str, Any]:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    kwargs: dict[str, Any] = {
        "max_new_tokens": config.new_tokens,
        "min_new_tokens": config.new_tokens,
        "do_sample": False,
        "use_cache": config.use_cache,
    }
    if pad_id is not None:
        kwargs["pad_token_id"] = pad_id
    return kwargs


@torch.no_grad()
def capture_trajectories(model, tokenizer, batches: Sequence[Mapping[str, Any]],
                         device, config: TrajectoryConfig,
                         ) -> list[TrajectoryReference]:
    """Generate and retain source-model continuations for held-out prompts."""

    model.eval()
    references = []
    kwargs = _generation_kwargs(tokenizer, config)
    for batch in batches[:config.batches]:
        prompt = {
            key: value[..., :config.prompt_len]
            for key, value in batch.items()
            if torch.is_tensor(value)
        }
        device_prompt = _device_inputs(prompt, device)
        output = model.generate(**device_prompt, **kwargs)
        prompt_tokens = device_prompt["input_ids"].shape[-1]
        continuation = getattr(output, "sequences", output)[..., prompt_tokens:].detach().cpu()
        references.append(TrajectoryReference(
            inputs={key: value.detach().cpu() for key, value in prompt.items()},
            continuation=continuation,
            input_hash=hashlib.sha256(
                prompt["input_ids"].detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest(),
            item_id=getattr(batch, "item_id", None),
            domain=getattr(batch, "domain", None),
        ))
    if not references:
        raise ValueError("trajectory evaluation requires at least one prompt")
    return references


@torch.no_grad()
def evaluate_trajectories(model, tokenizer,
                          references: Sequence[TrajectoryReference], device,
                          config: TrajectoryConfig) -> dict[str, Any]:
    """Compare free-running deployed continuations with source references."""

    model.eval()
    kwargs = _generation_kwargs(tokenizer, config)
    matching_tokens = 0
    total_tokens = 0
    exact = 0
    prefix_tokens = 0
    examples = 0
    prompt_metrics: list[dict[str, Any]] = []
    prompt_agreement = []
    prompt_exact = []
    prompt_prefix = []
    for reference in references:
        inputs = _device_inputs(reference.inputs, device)
        output = model.generate(**inputs, **kwargs)
        prompt_tokens = inputs["input_ids"].shape[-1]
        candidate = getattr(output, "sequences", output)[..., prompt_tokens:].detach().cpu()
        target = reference.continuation
        width = min(candidate.shape[-1], target.shape[-1])
        if width == 0:
            continue
        matches = candidate[..., :width].eq(target[..., :width])
        matching_tokens += int(matches.sum().item())
        total_tokens += matches.numel()
        rows = matches.reshape(-1, width)
        row_exact = rows.all(dim=-1)
        row_prefix = rows.cumprod(dim=-1).sum(dim=-1)
        exact += int(row_exact.sum().item())
        prefix_tokens += int(row_prefix.sum().item())
        prompt_examples = rows.shape[0]
        examples += prompt_examples
        prompt_agreement.extend(rows.float().mean(dim=-1).tolist())
        prompt_exact.extend(row_exact.float().tolist())
        prompt_prefix.extend(row_prefix.float().tolist())
        prompt_metrics.append({
            "input_hash": reference.input_hash,
            "item_id": reference.item_id,
            "domain": reference.domain,
            "examples": prompt_examples,
            "tokens": rows.numel(),
            "token_agreement": float(rows.float().mean().item()),
            "exact_trajectory_rate": float(row_exact.float().mean().item()),
            "mean_matching_prefix": float(row_prefix.float().mean().item()),
        })
    if not examples or not total_tokens:
        raise ValueError("trajectory references contain no continuation tokens")
    result = {
        "prompts": examples,
        "new_tokens": config.new_tokens,
        "token_agreement": matching_tokens / total_tokens,
        "exact_trajectory_rate": exact / examples,
        "mean_matching_prefix": prefix_tokens / examples,
        "input_hashes": [reference.input_hash for reference in references],
        "prompt_metrics": prompt_metrics,
    }
    result["paired_prompt_bootstrap"] = bootstrap_report(
        {
            "token_agreement": prompt_agreement,
            "exact_trajectory_rate": prompt_exact,
            "mean_matching_prefix": prompt_prefix,
        },
        draws=config.bootstrap_draws,
        seed=config.bootstrap_seed,
    )
    domains = sorted({
        row["domain"] for row in prompt_metrics if row.get("domain") is not None
    })
    if domains:
        result["domain_summaries"] = {}
        for domain in domains:
            rows = [row for row in prompt_metrics if row.get("domain") == domain]
            domain_tokens = sum(int(row["tokens"]) for row in rows)
            domain_examples = sum(int(row["examples"]) for row in rows)
            result["domain_summaries"][domain] = {
                "prompts": len(rows),
                "examples": domain_examples,
                "tokens": domain_tokens,
                "token_agreement": sum(
                    float(row["token_agreement"]) * int(row["tokens"])
                    for row in rows
                ) / domain_tokens,
                "exact_trajectory_rate": sum(
                    float(row["exact_trajectory_rate"]) * int(row["examples"])
                    for row in rows
                ) / domain_examples,
                "mean_matching_prefix": sum(
                    float(row["mean_matching_prefix"]) * int(row["examples"])
                    for row in rows
                ) / domain_examples,
            }
    return result
