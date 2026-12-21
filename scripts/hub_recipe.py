"""Prepare a plan from public Hub metadata. No file from the repository is executed."""

from __future__ import annotations

import hashlib
import json
import os
import re
from copy import deepcopy
from typing import Any

from scripts.hub_metadata import fetch_metadata

_BITS = (3, 4, 5, 6, 8)
_GUIDE = "docs/recipe_planning.md"
_LANGUAGE_TASKS = {"text-generation", "image-text-to-text", "any-to-any", "audio-text-to-text"}
# Briefs contain only local prose and validated identifiers, never card text or model prompts.
_BLOCKERS = {
    "access": (
        "Config restricted",
        "Obtain access to the original model configuration before estimating precision tiers.",
    ),
    "missing_config": (
        "No config",
        "Locate the original Transformers repository with a root config.json.",
    ),
    "adapter": (
        "Adapter only",
        "Identify and pin the base model, then decide how to preserve or merge the adapter.",
    ),
    "packed": (
        "Packed source",
        "Select the original floating-point model to avoid quantising an already packed export.",
    ),
    "task": (
        "Different task",
        "Identify the task head and choose a task-specific adapter and evaluation metric.",
    ),
    "language_loader": (
        "Needs adapter",
        (
            "Verify the model class and its projections with a native Transformers loader. "
            "Repository code stays disabled."
        ),
    ),
    "experts": (
        "Expert layout",
        (
            "Map routed and shared experts before packing. Verify that no fused expert "
            "tensors are left out of the byte estimate."
        ),
    ),
    "config": (
        "Check config",
        "Check the model configuration and its dimensions against the original release.",
    ),
    "dependencies": (
        "Setup required",
        "Install the project’s evaluation dependencies to estimate this model locally.",
    ),
}


def _identifier(value: Any) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,119}", value):
        return value
    return None


def _positive(*values):
    return next((v for v in values if type(v) is int and 0 < v < 2**63), None)


def _config(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate field in model config")
        return result

    def invalid(_):
        raise ValueError("Invalid JSON number")

    try:
        obj = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
    except (ValueError, RecursionError) as exc:
        raise ValueError("The pinned config.json is not valid JSON.") from exc
    if not isinstance(obj, dict):
        raise ValueError("The pinned config.json must contain a JSON object.")  # noqa: TRY004
    return obj


def _describe(hub, cfg):
    text = next(
        (cfg[key] for key in ("text_config", "llm_config") if isinstance(cfg.get(key), dict)),
        cfg,
    )
    names = cfg.get("architectures") or hub.get("architectures")
    cls = _identifier(names[0]) if isinstance(names, list) and names else None
    family = (
        _identifier(cfg.get("model_type"))
        or _identifier(hub.get("model_type"))
        or _identifier(hub.get("gguf_architecture"))
    )
    blocks = text.get("block_configs")
    layers = _positive(
        text.get("num_hidden_layers"),
        text.get("n_layer"),
        text.get("num_layers"),
        len(blocks) if isinstance(blocks, list) else None,
    )
    context = _positive(
        text.get("max_position_embeddings"),
        text.get("n_positions"),
        text.get("model_max_length"),
        cfg.get("model_max_length"),
        text.get("seq_length"),
    )
    experts = _positive(
        text.get("num_local_experts"), text.get("num_experts"), text.get("n_routed_experts")
    )
    kinds = " ".join(filter(None, (family, _identifier(text.get("model_type")), cls))).lower()
    sparse = bool(experts or "moe" in kinds or "mixtral" in kinds or text.get("enable_moe_block"))
    vision = isinstance(cfg.get("vision_config"), dict) or isinstance(cfg.get("audio_config"), dict)
    recurrent = any(token in kinds for token in ("mamba", "nemotron_h", "qwen3_5", "qwen4"))
    facts = {
        "model_class": cls,
        "text_architecture": _identifier(text.get("model_type")) if text is not cfg else None,
        "parameters": _positive(hub.get("parameters")),
        "width": _positive(text.get("hidden_size"), text.get("n_embd"), text.get("d_model")),
        "experts": experts if not blocks else None,
        "routed": sparse,
        "multimodal": vision,
        "recurrent": recurrent,
        "gated": bool(hub.get("gated")),
        "task": _identifier(hub.get("pipeline_tag")),
    }
    return family or cls or "Unknown", layers, context, facts, text


def _blocker(hub, cfg, facts, text):
    files = set(hub["files"])
    if "adapter_config.json" in files and not any(
        name in files for name in ("model.safetensors", "model.safetensors.index.json")
    ):
        return "adapter"
    if any(
        c.get(k) is not None and c.get(k) is not False
        for c in (cfg, text)
        for k in (
            "quantization",
            "quantization_config",
            "compression_config",
            "load_in_4bit",
            "load_in_8bit",
        )
    ):
        return "packed"
    if any(f.lower().endswith(".gguf") for f in files) and not any(
        f.endswith((".safetensors", ".bin")) and "/" not in f for f in files
    ):
        return "packed"
    if hub["config"] is None:
        return "access" if facts["gated"] else "missing_config"
    if not _identifier(cfg.get("model_type")):
        return "config"
    if cfg.get("is_encoder_decoder") or facts["task"] and facts["task"] not in _LANGUAGE_TASKS:
        return "task"
    cls = facts["model_class"]
    if cls and any(s in cls for s in ("Classification", "ForMaskedLM", "ForQuestionAnswering")):
        return "task"
    if any(c.get("auto_map") for c in (cfg, text)):
        return "language_loader"
    return None


def _brief(row, blocker):
    facts = row["hub"]
    label, scope = _BLOCKERS[blocker]
    if facts["routed"] and blocker in {"experts", "language_loader"}:
        check = "Compare router top-k sets, expert coverage and teacher logits on matched windows."
        protect = "Routers, shared experts and any recurrent state or multimodal inputs."
    elif blocker == "task":
        check = "Use labelled examples and compare task predictions with the original checkpoint."
        protect = "Task-specific inputs, embeddings and output head."
    else:
        check = "Verify the source layout and tensor coverage before assigning any precision tiers."
        protect = "Keep the source unchanged until its layout has been verified."
    row.update(stage="blocked", status_label=label, scope=scope, protect=protect, check=check)
    row["recipe"].update(
        format="rotquant-design-v1", blocker=blocker, scope=scope, protect=protect, validate=check
    )
    return row


def _estimate(cfg, settings):
    from scripts.recipe_estimate import estimate

    return estimate(cfg, settings)


def _dynamic(row, cfg):
    context = row["context"]
    if context is not None and context < 8:
        return _brief(row, "config")
    settings = {
        "bits": list(_BITS),
        "context_length": min(context or 2048, 2048),
        "dtype": "float16",
        "kv_cache": "fp16",
        "vocabulary": "keep",
        "objective": "smallest",
        "max_ppl_increase": 0.02,
        "teacher_top_k": 64,
    }
    try:
        result = _estimate(cfg, settings)
    except ImportError:
        return _brief(row, "dependencies")
    except ValueError as exc:
        return _brief(row, "experts" if "fused moe" in str(exc).lower() else "language_loader")
    facts = row["hub"]
    if result["mode"] != "metadata_only":
        raise ValueError("The estimator did not return a metadata-only plan.")
    if facts["model_class"] and facts["model_class"] != result["architecture"]:
        return _brief(row, "language_loader")
    projected = result["projection_count"]
    coverage = result["projection_fraction"]
    if not projected or not 0 < coverage <= 1:
        return _brief(row, "language_loader")
    protected = ["embeddings", "output head"]
    checks = ["cached decoding"]
    if facts["multimodal"]:
        protected.append("multimodal inputs")
        checks.append("cross-modal prompts")
    if facts["routed"]:
        protected.append("routers")
        checks.append("top-k routing overlap")
    if facts["recurrent"]:
        protected.append("recurrent controls")
        checks.append("state parity over long windows")
    if coverage < 0.5:
        checks.insert(0, "low projection coverage")
    facts["model_class"] = result["architecture"]
    facts["modelled_parameters"] = result["parameters"]
    facts["cache_bytes"] = result["runtime"].get("cache_bytes")
    if facts["parameters"] and facts["parameters"] != result["parameters"]:
        checks.insert(0, "parameter count against checkpoint tensors")
    row.update(
        stage="metadata",
        projections=projected,
        coverage=coverage,
        tensor_bytes={str(b): result["per_bit"][str(b)]["tensor_bytes"] for b in _BITS},
        cache_known=bool(result["runtime"]["capacity_known"]),
        scope=f"Rotate and quantise {projected:,} eligible projections. "
        "Compare uniform tiers before trying mixed precision.",
        protect=", ".join(protected).capitalize() + ".",
        check="Verify " + ", ".join(checks) + " before a fresh holdout.",
    )
    row["recipe"].update(format="rotquant-recipe-v1", settings=settings)
    return row


def _plan(url: str, catalogue: dict) -> dict:
    """Fetch metadata once and pin the recipe to the exact repository and commit."""
    hub = fetch_metadata(url)
    model, revision, raw = hub["model"], hub["revision"], hub["config"]
    cfg = _config(raw) if raw is not None else {}
    digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
    arch, layers, context, facts, text = _describe(hub, cfg)
    facts["source_listed"] = bool(
        {"model.safetensors", "model.safetensors.index.json"}.intersection(hub["files"])
    )
    curated = catalogue.get(model)
    if curated and revision == curated["recipe"]["revision"]:
        if digest is not None and digest != curated["config_sha256"]:
            raise ValueError("The config differs from the pinned catalogue entry.")
        if digest is not None:
            return {**deepcopy(curated), "hub": {**facts, "catalogue_match": True}}
    row = {
        "title": model,
        "architecture": arch,
        "layers": layers,
        "context": context,
        "config_sha256": digest,
        "guide": _GUIDE,
        "hub": facts,
        "recipe": {"model": model, "revision": revision, "plan_only": True},
    }
    blocker = _blocker(hub, cfg, facts, text)
    if blocker:
        return _brief(row, blocker)
    return _dynamic(row, cfg)


def plan_from_url(url: str, catalogue: dict) -> dict:
    """Describe the next experiments without authorising any of them."""
    row = _plan(url, catalogue)
    if row["stage"] == "blocked":
        steps = [row["scope"], row["check"]]
    elif row["stage"] == "inspect":
        steps = [
            "Inspect the pinned config and tensor index. Account for expert storage separately.",
            row["check"],
        ]
    elif row["stage"] == "released":
        steps = [
            "Compare the two published hybrids against the same high-precision teacher.",
            row["check"],
        ]
    else:
        settings = row["recipe"]["settings"]
        steps = [
            (
                f"Check coverage for {row['projections']:,} projections against the pinned source. "
                f"Calibrate on representative development text at {settings['context_length']:,} tokens."
            ),
            (
                "Compare uniform rotated candidates on identical windows. "
                "Measure complete bytes, perplexity, teacher KL and top-1 agreement."
            ),
            (
                "Spend extra bits on sensitive layers and reduce precision elsewhere. "
                "Keep the smallest candidate meeting the development quality target."
            ),
            row["check"],
            (
                "Freeze the candidate. Confirm on fresh paired documents with a one-sided "
                f"95% upper bound below +{settings['max_ppl_increase']:.1%} perplexity."
            ),
        ]
    if row["stage"] == "metadata" and not row["hub"]["source_listed"]:
        warning = (
            "No standard safetensors source listed. Locate the original tensors before a study."
        )
        row["status_label"] = "Config estimate only"
        row["source_warning"] = warning
        steps.insert(0, warning)
    row["optimisation"] = steps
    return row


def offline_estimator_environment():
    """Only the bounded public metadata transport may access the network."""
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        CUDA_VISIBLE_DEVICES="",
        PYTORCH_NVML_BASED_CUDA_CHECK="0",
    )
