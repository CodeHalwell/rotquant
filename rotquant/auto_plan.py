"""Metadata-only preflight for automatic compression. No checkpoint tensors are read."""

from __future__ import annotations

import math
from collections import Counter
from copy import deepcopy
from typing import TYPE_CHECKING

import torch

from . import checkpoint
from .auto_bank import _config
from .auto_calibration import discover
from .auto_runtime import choose_cache_plan
from .format import packed_word_count
from .vocabulary import tied_modules

if TYPE_CHECKING:
    from .auto import CompressionConfig


def _vocabulary(model, settings):
    keep = {"mode": "keep", "replaced_bytes": 0, "packed_bytes": 0, "cache_bytes": 0}
    if settings.vocabulary == "keep":
        return keep
    if settings.ternary_vocab:
        from .trit_vocab import eligible_vocabulary

        sources, reason = eligible_vocabulary(model, required=settings.vocabulary == "ternary")
        if reason:
            return {**keep, "reason": reason}
        embedding, head, _ = sources
        rows, width = embedding.weight.shape
        tied = embedding.weight is head.weight
        count = 1 if tied else 2
        codes = count * rows * ((width + 127) // 128) * 28
        return {
            "mode": "ptq1_0",
            "group_size": 128,
            "tied": tied,
            "rotation_block": math.gcd(width, settings.ternary_blocks[0]),
            "replaced_bytes": count * embedding.weight.nbytes,
            "packed_bytes": codes + count * width,
            "cache_bytes": codes,
        }
    bits = 6 if settings.vocabulary == "auto" else int(settings.vocabulary)
    try:
        embedding, _ = tied_modules(model)
        rows, width = embedding.weight.shape
        if width * bits % 32:
            raise ValueError("unaligned rows")
    except (TypeError, ValueError) as error:
        if settings.vocabulary != "auto":
            raise
        return {**keep, "reason": str(error)}

    group = math.gcd(width, settings.group_size)
    # Cached chunks contain codes and FP16 scales. The exported owner also
    # carries one shared FP32 codebook and one int8 sign per column.
    cache = 4 * packed_word_count(rows * width, bits) + 2 * rows * (width // group)
    return {
        "mode": bits,
        "group_size": group,
        "replaced_bytes": embedding.weight.nbytes,
        "packed_bytes": cache + 4 * (1 << bits) + width,
        "cache_bytes": cache,
    }


def _variant_bytes(layer, quant):
    if quant is None:
        groups = layer.out_features * ((layer.in_features + 127) // 128)
        return {
            "code_bytes": groups * 26,
            "scale_bytes": groups * 2,
            "scale_metadata_bytes": 0,
            "codebook_bytes": 0,
            "rotation_bytes": layer.in_features,
            "bias_bytes": 0 if layer.bias is None else layer.bias.nbytes,
        }
    scale_count = layer.out_features * (
        (layer.in_features + quant.group_size - 1) // quant.group_size
    )
    block = quant.scale_quant_group_size
    return {
        "code_bytes": 4 * packed_word_count(layer.weight.numel(), quant.bits),
        "scale_bytes": scale_count,  # One uint8 code per group, including partial groups.
        "scale_metadata_bytes": 4 * ((scale_count + block - 1) // block),
        "codebook_bytes": 4 * (1 << quant.bits),
        "rotation_bytes": layer.in_features,
        "bias_bytes": 0 if layer.bias is None else layer.bias.nbytes,
    }


def plan_model(
    config,
    settings: CompressionConfig,
    *,
    source_bytes: int | None = None,
    source_parameters: int | None = None,
) -> dict:
    """Estimate tensor storage from AutoConfig, optionally including published source totals.

    A Hub checkpoint may contain weights the selected HF class does not load.
    The minimum disk estimate counts the source, one complete base variant bank
    and the smallest uniform export. Supplemental caches are listed separately.
    """
    if getattr(config, "quantization_config", None) or config.is_encoder_decoder:
        raise ValueError("expected a dense decoder checkpoint")
    for value in (source_bytes, source_parameters):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("source sizes must be positive integers when supplied")

    # HF can set the config's execution dtype and attention backend in place.
    config = deepcopy(config)
    with torch.device("meta"):
        model = checkpoint._resolve_model_class(config, "auto").from_config(
            config, dtype=getattr(torch, settings.dtype), trust_remote_code=False
        )
    if any(p.device.type != "meta" for p in model.parameters()):
        raise RuntimeError("model does not support metadata-only construction")

    coverage = {}
    selected, excluded = discover(model, coverage_out=coverage)
    vocabulary = _vocabulary(model, settings)
    runtime = choose_cache_plan(model.config, settings)
    parameters = sum(p.numel() for p in model.parameters())
    projection_parameters = sum(layer.weight.numel() for layer in selected.values())
    # Meta tensors have no data pointers. Preserve tied storage by object identity.
    unique = {id(t): t for t in model.state_dict(keep_vars=True).values()}
    by_dtype = Counter()
    for value in unique.values():
        by_dtype[checkpoint._dtype_name(value.dtype)] += value.nbytes
    dense = sum(by_dtype.values())
    replaced = {id(p) for layer in selected.values() for p in layer.parameters()}
    remainder = dense - sum(unique[key].nbytes for key in replaced) - vocabulary["replaced_bytes"]
    vision = None
    if getattr(settings, "vision_bits", None):
        from .auto_vision import vision_estimate

        vision = vision_estimate(
            model, settings.vision_bits, w3_mlps=getattr(settings, "vision_w3_mlps", 0)
        )
        remainder -= vision["replaced_bytes"]
    fixed = remainder + vocabulary["packed_bytes"] + (vision["packed_bytes"] if vision else 0)

    per_bit, bank, min_cost, min_payload = {}, Counter(), {}, {}
    for bits in settings.bits:
        quant = (
            None
            if bits == "ternary"
            else _config(
                {
                    "bits": bits,
                    "group_size": settings.group_size,
                    "seed": settings.seed,
                    "gptq": settings.method == "gptq",
                }
            )
        )
        totals = Counter()
        for name, layer in selected.items():
            detail = _variant_bytes(layer, quant)
            totals.update(detail)
            count = (
                len({math.gcd(layer.in_features, b) for b in settings.ternary_blocks})
                if bits == "ternary"
                else 1
            )
            cost = sum(detail.values())
            bank[name] += count * cost
            min_cost[name] = min(cost, min_cost.get(name, cost))
            payload = detail["code_bytes"] + detail["scale_bytes"] + detail["scale_metadata_bytes"]
            min_payload[name] = min(payload, min_payload.get(name, payload))
        tensor_bytes = fixed + sum(totals.values())
        per_bit[str(bits)] = {
            **totals,
            "projection_bytes": sum(totals.values()),
            "tensor_bytes": tensor_bytes,
            "tensor_cache_workspace_bytes": (
                None
                if runtime["cache_bytes"] is None
                else tensor_bytes + runtime["cache_bytes"] + settings.workspace_bytes
            ),
        }

    minimum = fixed + sum(min_cost.values())
    # A checkpoint can deduplicate shared codebooks. Use only unavoidable
    # payload for early rejection, then check exact bytes on the real export.
    payload_floor = remainder + vocabulary["cache_bytes"] + sum(min_payload.values())
    if vision:
        payload_floor += vision["packed_bytes"] - 4 * (1 << settings.vision_bits)
        if vision.get("w3_count"):
            payload_floor -= 4 * 8
    serving = (
        None
        if runtime["cache_bytes"] is None
        else minimum + runtime["cache_bytes"] + settings.workspace_bytes
    )
    blocked = []
    joint = getattr(settings, "joint", False)
    deferred = []
    storage_conflicts = deferred if joint else blocked
    if settings.max_bytes is not None and payload_floor > settings.max_bytes:
        storage_conflicts.append("The minimum payload alone exceeds --max-bytes")
    if settings.max_vram is not None:
        if serving is None:
            blocked.append("Unknown cache capacity for --max-vram")
        elif serving > settings.max_vram:
            storage_conflicts.append(
                "Estimated minimum model, cache and workspace exceed --max-vram"
            )
    first_pass = sum(bank.values())
    extra_passes = settings.rotation_trials - 1 + int(settings.refit)
    largest = sorted(bank.values(), reverse=True)[: settings.refine_sites]
    notes = [
        "Estimates assume calibration exercises every eligible projection. No quality or speed measurements.",
        (
            "Minimum disk counts source tensors, the initial projection bank and one minimum export. "
            "It excludes supplemental caches, file headers, tokenizer files, temporary storage and logs."
        ),
        "Runtime estimates add the requested workspace allowance. Peak memory is unmeasured.",
    ]
    if joint:
        notes.append(
            "Fixed-width estimates only. Entropy payloads, lookup tables, additional learned "
            "variants and their fit caches depend on calibration. Storage conflicts are deferred "
            "until the optimiser can price the actual tensors. Cache policy is provisional."
        )
    if source_bytes is None:
        notes.append("Source size unknown. Minimum disk uses the modeled dense bytes as a proxy.")
    ignored = [str(key) for key in getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ()]
    text = getattr(config, "text_config", config)
    if getattr(text, "mtp_num_hidden_layers", 0) and any("mtp" in key for key in ignored):
        notes.append(
            "The source declares multi-token prediction layers. The HF loader ignores "
            "mtp weights, so these are excluded from modeled dense and packed tensors."
        )
    return {
        "mode": "metadata_only",
        "architecture": type(model).__name__,
        "dtype": settings.dtype,
        "parameters": parameters,
        "dense_bytes": dense,
        "dense_bytes_by_dtype": dict(by_dtype),
        "source_bytes": source_bytes,
        "source_parameters": source_parameters,
        "source_parameter_delta": None
        if source_parameters is None
        else source_parameters - parameters,
        "ignored_source_key_patterns": ignored,
        "projection_count": len(selected),
        "coverage": coverage,
        "projection_parameters": projection_parameters,
        "projection_fraction": projection_parameters / parameters,
        "exclusion_counts": dict(Counter(excluded.values())),
        "dense_remainder_bytes": remainder,
        "vocabulary": vocabulary,
        **({"vision": vision} if vision else {}),
        "group_size": settings.group_size,
        "per_bit": per_bit,
        "minimum_tensor_bytes": minimum,
        "minimum_serving_bytes": serving,
        "payload_floor_bytes": payload_floor,
        "budget_conflicts": blocked,
        **(
            {"estimate_basis": "fixed_width_before_entropy", "deferred_budget_conflicts": deferred}
            if joint
            else {}
        ),
        "bank_bytes": first_pass,
        "estimate_min_disk_bytes": (source_bytes or dense) + first_pass + minimum,
        "additional_cache_estimates": {
            "vocabulary_bytes": vocabulary["cache_bytes"],
            "refinement_upper_bytes": sum(largest) * extra_passes,
            "activation_upper_bytes": sum(layer.in_features for layer in selected.values())
            * settings.calibration_tokens
            * next(model.parameters()).element_size(),
        },
        "runtime": runtime,
        "notes": notes,
    }
