"""Run RotQuant's meta-device planner on untrusted, in-memory Hub configuration."""

from __future__ import annotations

import math

# Config constructors run before the meta model exists. Bound counts that can
# expand into Python loops, dictionaries (num_labels) and per-layer objects.
_LAYERS = ("num_hidden_layers", "n_layer", "n_layers", "num_layers", "depth", "n_blocks")
_WIDTH = ("hidden_size", "n_embed", "n_embd", "d_model", "model_dim")
_DIMENSIONS = (_LAYERS, _WIDTH, ("vocab_size",))
_EXPERTS = ("num_experts", "num_local_experts", "n_routed_experts", "n_shared_experts")
_OPTIONAL_LAYERS = ("num_kv_shared_layers", "mtp_num_hidden_layers", "num_nextn_predict_layers")
_LIMITS = {
    **dict.fromkeys(_LAYERS, 512),
    **dict.fromkeys(_OPTIONAL_LAYERS, 512),
    **dict.fromkeys(_WIDTH, 65_536),
    **dict.fromkeys(_EXPERTS, 2048),
    "num_labels": 4096,
    "vocab_size": 2**21,
    "intermediate_size": 2**20,
    "max_position_embeddings": 2**24,
    "n_positions": 2**24,
    "num_attention_heads": 2048,
    "num_key_value_heads": 2048,
    "num_heads": 2048,
    "n_head": 2048,
    "n_heads": 2048,
    "head_dim": 8192,
}
_HOOKS = {
    "auto_map",
    "trust_remote_code",
    "configuration_files",
    "custom_pipelines",
    "sub_configs",
    "sub_configs_defaults",
    "per_layer_config",
    "attribute_map",
    "extra_files",
    "extra_config_files",
    "device",
    "device_map",
    "init_device",
    "backbone",
    "backbone_config",
    "use_pretrained_backbone",
    "use_timm_backbone",
    "use_kernels",
    "kernel_config",
    "allow_all_kernels",
    "attn_implementation",
    "attn_impl",
    "attention_types",
    "experts_implementation",
    "modeling_file",
    "pretrained_model_name_or_path",
    "pretrained",
    "use_pretrained",
    "timm_model_name",
    "hf_hub_id",
    "base_model_tp_plan",
    "base_model_pp_plan",
    "base_model_ep_plan",
    "base_model_fsdp_plan",
    "peft_config",
}
_QUANT = {
    "quantization",
    "quantization_config",
    "compression_config",
    "load_in_4bit",
    "load_in_8bit",
}


def _checked(config: dict) -> dict:
    """Make a bounded copy. Never forward checkpoint locations or dispatch hooks."""
    count = 0

    def clean(value, depth=0):
        nonlocal count
        count += 1
        if count > 16_384 or depth > 12:
            raise ValueError("Configuration is too complex for metadata planning.")
        if isinstance(value, list) and len(value) <= 2048:
            return [clean(v, depth + 1) for v in value]
        if isinstance(value, dict) and len(value) <= 1024:
            result = {}
            for key, item in value.items():
                if not isinstance(key, str) or len(key) > 128:
                    raise ValueError("Invalid configuration key.")
                if key in {"_name_or_path", "_commit_hash", "name_or_path"}:
                    continue
                if depth > 1 and key == "model_type":
                    raise ValueError("Unsupported nested model configuration.")
                if (
                    key in {"text_config", "vision_config", "audio_config"}
                    and item is not None
                    and (depth or not isinstance(item, dict))
                ):
                    raise ValueError("Malformed nested model configuration.")
                if key in _QUANT:
                    if item is not None and item is not False:
                        raise ValueError("Choose the original floating-point configuration.")
                    continue
                if key in _HOOKS or key.startswith("_") or key.endswith(("_path", "_file")):
                    if item is not None and item is not False:
                        raise ValueError("Custom code, loaders and dispatch hooks are disabled.")
                    continue
                if key in _LIMITS and item is not None:
                    minimum = 0 if key in _EXPERTS + _OPTIONAL_LAYERS else 1
                    if type(item) is not int or not minimum <= item <= _LIMITS[key]:
                        raise ValueError(f"Invalid or excessive {key} for metadata planning.")
                elif (
                    key.endswith(("_layers", "_blocks", "_depth", "_experts"))
                    and isinstance(item, (float, int))
                    and abs(item) > 512
                ):
                    raise ValueError("Excessive nested module count for metadata planning.")
                if key in {"dtype", "torch_dtype"} and item not in (
                    None,
                    "bfloat16",
                    "float16",
                    "float32",
                    "float64",
                ):
                    raise ValueError("Unsupported source dtype.")
                result[key] = clean(item, depth + 1)
            layers = max(result.get(k) or 0 for k in _LAYERS)
            experts = max(result.get(k) or 0 for k in _EXPERTS)
            if layers * experts > 65_536:
                raise ValueError("Too many expert layers for metadata planning.")
            return result
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, str) and len(value) <= 1024:
            return value
        if type(value) in (float, int) and abs(value) <= 2**40 and math.isfinite(value):
            return value
        raise ValueError("Malformed or excessive configuration value.")

    if not isinstance(config, dict) or not config:
        raise ValueError("Expected a configuration object.")
    config = clean(config)
    text = config.get("text_config", config)
    if not isinstance(text, dict) or not all(
        any(text.get(k) for k in keys) for keys in _DIMENSIONS
    ):
        raise ValueError("Missing decoder layer count, width or vocabulary size.")
    if config.get("is_encoder_decoder") or text.get("is_encoder_decoder"):
        raise ValueError("A causal decoder is required.")
    return config


def _native(config: dict):
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING, CONFIG_MAPPING_NAMES
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES,
    )

    from rotquant.checkpoint import _resolve_model_class

    # The public Auto registries can also contain process-local registrations.
    # Resolve only built-in classes, including nested multimodal components.
    family = config.get("model_type")
    if not isinstance(family, str) or not family:
        raise ValueError("Missing model_type in the model configuration.")
    mapping = (
        MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES
        if config.get("vision_config") is not None
        else MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    )
    expected = mapping.get(family)
    if not isinstance(expected, str) or not expected.endswith(
        ("ForCausalLM", "ForConditionalGeneration")
    ):
        raise ValueError("No native causal decoder for metadata planning.")
    architectures = config.get("architectures")
    if architectures is not None and (
        not isinstance(architectures, list) or expected not in architectures
    ):
        raise ValueError("The declared architecture differs from the native decoder.")
    # A dynamic AutoConfig component (e.g. LLaVA's vision tower) must not
    # resolve a Timm wrapper, arbitrary backbone or another composite model.
    for field, part in [(None, config), *config.items()]:
        if not isinstance(part, dict) or "model_type" not in part:
            continue
        key = part["model_type"]
        if not isinstance(key, str) or key not in CONFIG_MAPPING_NAMES:
            raise ValueError("No native Transformers configuration for this architecture.")
        allowed = {
            "vision_config": {
                family,
                f"{family}_vision",
                "clip_vision_model",
                "siglip_vision_model",
            },
            "audio_config": {f"{family}_audio"},
        }
        if field == "text_config":
            if key != f"{family}_text" and key not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
                raise ValueError("Unsupported nested decoder.")
        elif field is not None and key not in allowed.get(field, set()):
            raise ValueError("Unsupported nested model configuration.")
        if not CONFIG_MAPPING[key].__module__.startswith("transformers.models."):
            raise ValueError("No native Transformers configuration for this architecture.")
    config.pop("model_type")
    raw_text = config.get("text_config", config)
    dimensions = [
        (keys[0], raw_text[key])
        for keys in _DIMENSIONS
        for key in keys
        if raw_text.get(key) is not None
    ]
    parsed = AutoConfig.for_model(family, **config)
    # Transformers accepts extra kwargs even when the decoder ignores them.
    # Check every supplied alias against the dimensions it will actually use.
    decoder = parsed.get_text_config(decoder=True)
    for canonical, value in dimensions:
        if getattr(decoder, canonical, None) != value:
            raise ValueError(f"Native decoder disagrees with the supplied {canonical}.")
    loader = _resolve_model_class(parsed, "auto")
    model = loader._model_mapping[type(parsed)]
    if model.__name__ != expected or not model.__module__.startswith("transformers.models."):
        raise ValueError("No matching native Transformers model class.")
    return parsed


def estimate(config: dict, settings: dict) -> dict:
    """Estimate tensor bytes only. Never call from_pretrained or resolve a model ID."""
    config = _checked(config)
    try:
        from rotquant.auto import CompressionConfig
        from rotquant.auto_plan import plan_model

        policy = CompressionConfig(**settings)
        parsed = _native(config)
        return plan_model(parsed, policy)
    except (
        AttributeError,
        TypeError,
        LookupError,
        ArithmeticError,
        RuntimeError,
        AssertionError,
    ) as exc:
        raise ValueError("The native decoder cannot build a metadata-only plan.") from exc
