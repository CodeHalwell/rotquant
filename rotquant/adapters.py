"""Architecture discovery and extension points for model optimisation.

All built-in adapters currently target ordinary ``torch.nn.Linear`` modules.
Keeping discovery behind a registry makes that limitation explicit and gives
Conv1D, expert, recurrent, and multimodal paths a stable place to specialize
without growing model-name conditionals inside the quantizer.
"""
from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass

from torch import nn


@dataclass(frozen=True, slots=True)
class ProjectionCoverage:
    """Unique floating-point source weights a projection selection can replace.

    Fractions exclude vocabulary parameters. Bytes use original dtypes and
    measure coverage, not the eventual size of the quantized checkpoint.
    """

    floating_parameters: int
    non_vocabulary_parameters: int
    non_vocabulary_bytes: int
    covered_parameters: int
    covered_bytes: int
    dense_expert_parameters: int
    dense_experts: tuple[str, ...]

    @property
    def fraction(self) -> float | None:
        if self.non_vocabulary_parameters:
            return self.covered_parameters / self.non_vocabulary_parameters
        return None

    @property
    def byte_fraction(self) -> float | None:
        if self.non_vocabulary_bytes:
            return self.covered_bytes / self.non_vocabulary_bytes
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            **asdict(self),
            "dense_experts": list(self.dense_experts),
            "fraction": self.fraction,
            "byte_fraction": self.byte_fraction,
        }

    def check(self, *, allow_partial: bool = False) -> None:
        """Reject unhandled fused experts and flag less than half coverage."""
        if self.dense_experts:
            message = (
                f"Unsupported fused MoE experts would leave {self.dense_expert_parameters:,} "
                f"parameters dense, including {self.dense_experts[0]!r}. "
                "Use a dedicated expert implementation or explicitly select only the "
                "supported projections for a partial optimization."
            )
            if not allow_partial:
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=3)
            return
        fraction, byte_fraction = self.fraction, self.byte_fraction
        if fraction is not None and byte_fraction is not None and min(fraction, byte_fraction) < 0.5:
            warnings.warn(
                f"Low quantization coverage: the selected projections cover "
                f"{fraction:.1%} of non-vocabulary floating-point parameters "
                f"({byte_fraction:.1%} by source bytes).",
                UserWarning,
                stacklevel=3,
            )


def projection_coverage(model: nn.Module, modules: Iterable[nn.Module]) -> ProjectionCoverage:
    """Measure the selected weights on the source model, including meta models."""
    selected = {id(module) for module in modules}
    vocabulary = set()
    has_input_embeddings = False
    for method in ("get_input_embeddings", "get_output_embeddings"):
        getter = getattr(model, method, None)
        if callable(getter):
            try:
                embeddings = getter()
            except (AttributeError, NotImplementedError):
                continue
            if embeddings is not None:
                vocabulary.add(id(embeddings))
                has_input_embeddings |= method == "get_input_embeddings"

    sizes, experts = {}, {}
    retained, vocab = set(), set()
    for path, module in model.named_modules(remove_duplicate=False):
        is_vocab = (
            id(module) in vocabulary
            or (not has_input_embeddings and isinstance(module, nn.Embedding))
            or path.rsplit(".", 1)[-1] in {"lm_head", "embed_out", "embed_tokens", "word_embeddings", "wte"}
        )
        for key, param in module.named_parameters(recurse=False, remove_duplicate=False):
            if not param.is_floating_point():
                continue
            pid = id(param)
            sizes[pid] = param.numel(), param.numel() * param.element_size()
            if is_vocab:
                vocab.add(pid)
            # A shared parameter that still has an unpatched owner stays dense.
            if id(module) not in selected or key != "weight":
                retained.add(pid)
            if param.ndim == 3 and (
                key in {"gate_up_proj", "down_proj"}
                or "expert" in f"{path}.{key}".lower()
                or "expert" in type(module).__name__.lower()
            ):
                experts[pid] = f"{path}.{key}".lstrip(".")

    body = sizes.keys() - vocab
    covered = body - retained
    dense = experts.keys() & retained
    return ProjectionCoverage(
        floating_parameters=sum(n for n, _ in sizes.values()),
        non_vocabulary_parameters=sum(sizes[k][0] for k in body),
        non_vocabulary_bytes=sum(sizes[k][1] for k in body),
        covered_parameters=sum(sizes[k][0] for k in covered),
        covered_bytes=sum(sizes[k][1] for k in covered),
        dense_expert_parameters=sum(sizes[k][0] for k in dense),
        dense_experts=tuple(sorted(experts[k] for k in dense)),
    )


@dataclass(frozen=True, slots=True)
class ModelSupport:
    """Read-only architecture discovery result for one model instance."""

    adapter: str
    model_type: str | None
    quantizable_modules: int
    quantizable_parameters: int
    capabilities: tuple[str, ...]
    excluded_modules: tuple[str, ...] = ()
    coverage: ProjectionCoverage | None = None

    @property
    def supported(self) -> bool:
        return self.quantizable_modules > 0 and not (self.coverage and self.coverage.dense_experts)

    def to_dict(self) -> dict[str, object]:
        return {
            "adapter": self.adapter,
            "model_type": self.model_type,
            "quantizable_modules": self.quantizable_modules,
            "quantizable_parameters": self.quantizable_parameters,
            "capabilities": list(self.capabilities),
            "supported": self.supported,
            "excluded_modules": list(self.excluded_modules),
            "coverage": self.coverage.to_dict() if self.coverage else None,
            "execution_validated": False,
        }


@dataclass(frozen=True, slots=True)
class ModelAdapter:
    """A discoverable family adapter.

    Subclasses may override :meth:`iter_quantizable_modules` when a model uses
    projections other than ``nn.Linear`` or requires architecture-specific
    traversal. Non-linear projections must also implement :meth:`to_linear`;
    :meth:`replace_quantized_module` can wrap or customize installation when a
    plain ``QuantLinear`` replacement does not preserve the source API. Merely
    resolving an adapter means the module layout can be discovered; quality and
    kernel support remain separate validation gates.
    """

    name: str
    model_types: frozenset[str] = frozenset()
    capabilities: tuple[str, ...] = ("linear_weight_quantization",)
    fallback: bool = False
    model_loader: str = "auto"

    def matches(self, model: nn.Module) -> bool:
        return self.model_type(model) in self.model_types

    def model_type(self, model: nn.Module) -> str | None:
        value = getattr(getattr(model, "config", None), "model_type", None)
        return value if isinstance(value, str) else None

    def iter_quantizable_modules(
        self, model: nn.Module
    ) -> Iterator[tuple[str, nn.Module]]:
        excluded = self.incompatible_modules(model)
        for name, module in model.named_modules(remove_duplicate=False):
            if isinstance(module, nn.Linear) and name not in excluded:
                yield name, module

    def incompatible_modules(self, model: nn.Module) -> tuple[str, ...]:
        """Protect parents that read child weights without invoking the child.

        These built-in attention/transformer fast paths require parent-level
        adapters. Discovering a Linear underneath them is not sufficient.
        Custom adapters can override this contract when replacing the parent.
        """
        parents = tuple(
            name for name, module in model.named_modules(remove_duplicate=False)
            if isinstance(module, (
                nn.MultiheadAttention, nn.TransformerEncoderLayer,
                nn.TransformerDecoderLayer,
            ))
        )
        return tuple(
            name for name, module in model.named_modules(remove_duplicate=False)
            if isinstance(module, nn.Linear) and (
                isinstance(module, nn.modules.linear.NonDynamicallyQuantizableLinear)
                or any(not parent or name.startswith(parent + ".") for parent in parents)
            )
        )

    def to_linear(self, module: nn.Module) -> nn.Linear:
        """Return an equivalent ``nn.Linear`` for the quantization pipeline."""

        if not isinstance(module, nn.Linear):
            raise TypeError(
                f"adapter {self.name!r} must implement to_linear() for "
                f"module type {type(module).__name__}"
            )
        return module

    def replace_quantized_module(
        self,
        parent: nn.Module,
        attribute: str,
        source: nn.Module,
        replacement: nn.Module,
    ) -> None:
        """Install a quantized replacement for one discovered source module."""

        del source
        setattr(parent, attribute, replacement)

    def inspect(self, model: nn.Module, *, warn: bool = True) -> ModelSupport:
        modules = {id(m): m for _, m in self.iter_quantizable_modules(model)}.values()
        weights = {id(m.weight): m.weight for m in modules}
        coverage = projection_coverage(model, modules)
        if warn and (modules or coverage.dense_experts):
            coverage.check(allow_partial=True)
        return ModelSupport(
            adapter=self.name,
            model_type=self.model_type(model),
            quantizable_modules=len(modules),
            quantizable_parameters=sum(weight.numel() for weight in weights.values()),
            capabilities=self.capabilities,
            excluded_modules=self.incompatible_modules(model),
            coverage=coverage,
        )

    def replace_quantized_aliases(self, model, source, replacement):
        owners = [(parent, attr) for parent in model.modules()
                  for attr, child in parent._modules.items() if child is source]
        for parent, attr in owners:
            self.replace_quantized_module(parent, attr, source, replacement)


class AdapterRegistry:
    """Ordered registry with explicit override and a required fallback."""

    def __init__(self) -> None:
        self._adapters: dict[str, ModelAdapter] = {}

    def register(self, adapter: ModelAdapter, *, replace: bool = False) -> None:
        if not isinstance(adapter, ModelAdapter):
            raise TypeError("adapter must be a ModelAdapter")
        if not adapter.name:
            raise ValueError("adapter name must not be empty")
        if adapter.name in self._adapters and not replace:
            raise ValueError(f"adapter is already registered: {adapter.name}")
        existing = self._adapters.get(adapter.name)
        if existing is not None and existing.fallback and not adapter.fallback:
            raise ValueError(
                "cannot replace the registry fallback with a non-fallback adapter"
            )
        if adapter.fallback and any(
            current.fallback and current.name != adapter.name
            for current in self._adapters.values()
        ):
            raise ValueError("adapter registry already has a fallback")
        self._adapters[adapter.name] = adapter

    def get(self, name: str) -> ModelAdapter:
        try:
            return self._adapters[name]
        except KeyError as exc:
            choices = ", ".join(self.names())
            raise ValueError(
                f"unknown model adapter {name!r}; available: {choices}"
            ) from exc

    def names(self) -> tuple[str, ...]:
        return tuple(self._adapters)

    def resolve(self, model: nn.Module, name: str | None = None) -> ModelAdapter:
        if name is not None:
            return self.get(name)
        for adapter in self._adapters.values():
            if not adapter.fallback and adapter.matches(model):
                return adapter
        fallbacks = [adapter for adapter in self._adapters.values() if adapter.fallback]
        if len(fallbacks) != 1:
            raise RuntimeError("adapter registry must contain exactly one fallback")
        return fallbacks[0]


DENSE_DECODER_MODEL_TYPES = frozenset(
    {
        "gemma",
        "gemma2",
        "gemma3_text",
        "llama",
        "mistral",
        "phi",
        "phi3",
        "qwen2",
        "qwen3",
    }
)
MOE_DECODER_MODEL_TYPES = frozenset(
    {
        "deepseek_v2",
        "deepseek_v3",
        "mixtral",
        "qwen2_moe",
        "qwen3_moe",
    }
)
HYBRID_MODEL_TYPES = frozenset(
    {
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_5_text",
    }
)
MULTIMODAL_MODEL_TYPES = frozenset(
    {
        "gemma3",
        "llava",
        "qwen2_5_vl",
        "qwen2_vl",
        "qwen3_vl",
    }
)
ENCODER_DECODER_MODEL_TYPES = frozenset({"bart", "mbart", "mt5", "t5"})
ENCODER_MODEL_TYPES = frozenset(
    {"bert", "deberta", "deberta-v2", "roberta"}
)


ADAPTERS = AdapterRegistry()
ADAPTERS.register(
    ModelAdapter(
        "dense-decoder",
        DENSE_DECODER_MODEL_TYPES,
        ("linear_weight_quantization", "causal_generation"),
        model_loader="causal_lm",
    )
)
ADAPTERS.register(
    ModelAdapter(
        "moe-decoder",
        MOE_DECODER_MODEL_TYPES,
        ("linear_weight_quantization", "causal_generation"),
        model_loader="causal_lm",
    )
)
ADAPTERS.register(
    ModelAdapter(
        "hybrid-decoder",
        HYBRID_MODEL_TYPES,
        ("linear_weight_quantization", "hybrid_recurrent_attention"),
    )
)
ADAPTERS.register(
    ModelAdapter(
        "multimodal",
        MULTIMODAL_MODEL_TYPES,
        ("linear_weight_quantization", "multimodal_module_discovery"),
        model_loader="multimodal_lm",
    )
)
ADAPTERS.register(
    ModelAdapter(
        "encoder-decoder",
        ENCODER_DECODER_MODEL_TYPES,
        ("linear_weight_quantization", "encoder_decoder"),
        model_loader="seq2seq_lm",
    )
)
ADAPTERS.register(
    ModelAdapter(
        "encoder",
        ENCODER_MODEL_TYPES,
        ("linear_weight_quantization", "encoder"),
        model_loader="base_model",
    )
)
ADAPTERS.register(ModelAdapter("generic-linear", fallback=True))


def register_model_adapter(adapter: ModelAdapter, *, replace: bool = False) -> None:
    """Register a custom architecture adapter in the process-wide registry."""

    ADAPTERS.register(adapter, replace=replace)


def get_model_adapter(name: str) -> ModelAdapter:
    """Return a registered adapter by its stable checkpoint name."""

    return ADAPTERS.get(name)


def resolve_model_adapter(
    model: nn.Module, name: str | None = None
) -> ModelAdapter:
    """Resolve an explicit adapter or auto-detect one from ``config.model_type``."""

    return ADAPTERS.resolve(model, name)


def inspect_model_support(
    model: nn.Module, adapter: str | None = None
) -> ModelSupport:
    """Inspect a model without mutating it or allocating quantized weights."""

    return resolve_model_adapter(model, adapter).inspect(model)


def list_model_adapters() -> tuple[str, ...]:
    return ADAPTERS.names()


__all__ = [
    "ADAPTERS",
    "AdapterRegistry",
    "ModelAdapter",
    "ModelSupport",
    "ProjectionCoverage",
    "get_model_adapter",
    "inspect_model_support",
    "list_model_adapters",
    "projection_coverage",
    "register_model_adapter",
    "resolve_model_adapter",
]
