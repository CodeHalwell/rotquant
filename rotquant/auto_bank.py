"""Resumable packed alternatives for one projection at a time.

The caller supplies a run identity binding the source weights, calibration
sample and software versions. Each width and rotation seed is an independent
immutable entry, so an interrupted search can reuse completed work.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import checkpoint
from ._internal import cpu_staging_linear
from .dynamic import _candidate_context
from .entropy_linear import EntropyLinear
from .linear import QuantLinear
from .patch import PatchConfig
from .quantize import QuantConfig, QuantizedWeight, Quantizer
from .rotate import RandomizedHadamard
from .trits import TritLinear


@dataclass(frozen=True)
class Variant:
    """A fitted projection. Use nbytes for cost, including sub-two-bit formats."""

    name: str
    bits: int
    nbytes: int
    score: float
    key: str
    format: str = "scalar"
    rotation_block: int = 128

    @property
    def ternary(self):
        return self.format in ("ptq1_0", "huffman_ptq1_0")

    @property
    def encoded(self):
        return self.format.startswith("huffman_")


def _digest(value: dict) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _config(request: dict) -> QuantConfig:
    return QuantConfig(
        bits=request["bits"],
        group_size=request["group_size"],
        seed=request["seed"],
        codebook="uniform" if request.get("fit") == "rate_gptq" else "gaussian",
        scale="rms" if request.get("fit") == "rate_gptq" else "mse_search",
        scale_bits=8,
        error_comp="gptq" if request["gptq"] else "none",
        scale_refit="hessian" if request.get("refit") else "none",
    )


def _variant(key: str, metadata: dict) -> Variant:
    request = metadata["request"]
    return Variant(
        request["name"],
        request["bits"],
        metadata["nbytes"],
        metadata["score"],
        key,
        request.get("format", "scalar"),
        metadata["rotation"]["block"],
    )


def _ternary_request(name: str, seed: int, block: int) -> dict:
    if not isinstance(name, str) or type(seed) is not int:
        raise ValueError("invalid projection name or rotation seed")
    if type(block) is not int or block <= 0 or block & (block - 1):
        raise ValueError("rotation block must be a positive power of two")
    # Two bits is the width of an individual uncompressed trit. The tensor
    # payload below measures the actual radix-three packing and its scales.
    return {"name": name, "seed": seed, "block": block, "format": "ptq1_0", "bits": 2}


def _reference(inputs, weight, bias):
    """Match dynamic._local_error by normalising with bias-free output energy."""
    output = F.linear(inputs, weight)
    energy = output.square().sum(dim=-1).mean().item()
    if not math.isfinite(energy):
        raise ValueError("nonfinite reference output energy")
    return (output if bias is None else output + bias), max(energy, 1e-30)


def _score(predicted: torch.Tensor, reference: torch.Tensor, energy: float) -> float:
    error = (predicted - reference).square().sum(dim=-1).mean().item()
    score = error / energy
    if not math.isfinite(score):
        raise ValueError("nonfinite variant score")
    return score


class VariantBank:
    """Store calibration scores and packed weights using JSON and safetensors."""

    def __init__(self, root: Path, identity: str):
        if not isinstance(identity, str) or not identity:
            raise ValueError("a nonempty bank identity is required")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = identity

    def _key(self, request: dict) -> str:
        return _digest({"schema": 1, "identity": self.identity, "request": request})

    def _read(self, key: str) -> tuple[Variant, dict] | None:
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("invalid variant key")
        entry = self.root / key
        manifest = entry / "variant.json"
        weights = entry / "variant.safetensors"
        if entry.is_symlink() or manifest.is_symlink() or weights.is_symlink():
            raise ValueError(f"unexpected symlink in variant {key}")
        if not entry.exists():
            return None
        try:
            metadata = json.loads(manifest.read_bytes())
            checksum = metadata.pop("metadata_sha256")
            if checksum != _digest(metadata) or self._key(metadata["request"]) != key:
                raise ValueError("metadata checksum or identity mismatch")
            if checkpoint._sha256(weights) != metadata["weights_sha256"]:
                raise ValueError("packed weights checksum mismatch")
            return _variant(key, metadata), metadata
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid bank entry {key}: {exc}") from exc

    def _requests(self, name, bits, seed, group_size, gptq, refit):
        if not bits or any(type(width) is not int or not 1 <= width <= 16 for width in bits):
            raise ValueError("bits must contain integer widths in [1, 16]")
        if len(set(bits)) != len(bits):
            raise ValueError("duplicate bit widths")
        if type(group_size) is not int or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if not isinstance(name, str) or type(seed) is not int or type(gptq) is not bool:
            raise ValueError("invalid projection name, seed or GPTQ flag")
        if type(refit) is not bool or (refit and not gptq):
            raise ValueError("refit must be boolean and requires a calibrated GPTQ Hessian")
        for width in bits:
            request = {
                "name": name,
                "bits": width,
                "seed": seed,
                "group_size": group_size,
                "gptq": gptq,
            }
            if refit:
                request["refit"] = True
            record = self._read(self._key(request))
            yield request, record[0] if record else None

    def lookup(
        self,
        name: str,
        bits: tuple[int, ...],
        *,
        seed: int,
        group_size: int,
        gptq: bool,
        refit: bool = False,
    ) -> list[Variant] | None:
        """Return verified scores in the requested order without loading a model."""
        variants = []
        for _, variant in self._requests(name, bits, seed, group_size, gptq, refit):
            if variant is None:
                return None
            variants.append(variant)
        return variants

    def lookup_ternary(self, name: str, *, seed: int, block: int) -> Variant | None:
        """Return the verified PTQ1_0 alternative for this rotation, if available."""
        record = self._read(self._key(_ternary_request(name, seed, block)))
        return record[0] if record else None

    def _publish(
        self,
        request: dict,
        source: nn.Linear,
        rotation: RandomizedHadamard,
        weight: QuantizedWeight | torch.Tensor,
        score: float,
        diagnostics=None,
    ) -> Variant:
        tensors = {"signs": rotation.signs.detach().cpu().contiguous()}
        # MPS staging uses fp32. Keep the actual source bias and dtype.
        bias = checkpoint._tensor_spec(tensors, "bias", source.bias)
        if isinstance(weight, torch.Tensor):
            spec = {
                "blocks": checkpoint._tensor_spec(tensors, "blocks", weight),
                "in_features": source.in_features,
                "out_features": source.out_features,
            }
        else:
            spec = checkpoint._quantized_weight_spec(0, weight, tensors)
        return self._store(
            request,
            tensors,
            spec,
            checkpoint._rotation_spec(rotation),
            checkpoint._dtype_name(source.weight.dtype),
            bias,
            score,
            diagnostics,
        )

    def _store(self, request, tensors, spec, rotation, dtype, bias, score, diagnostics=None):
        _, _, save_file, _ = checkpoint._require_safetensors()
        key = self._key(request)
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            staged = Path(tmp) / "entry"
            staged.mkdir()
            weights = staged / "variant.safetensors"
            save_file(tensors, weights)
            metadata = {
                "request": request,
                "dtype": dtype,
                "bias": bias,
                "rotation": rotation,
                "qweight": spec,
                "nbytes": sum(t.numel() * t.element_size() for t in tensors.values()),
                "score": score,
                "weights_sha256": checkpoint._sha256(weights),
            }
            if diagnostics is not None:
                metadata["diagnostics"] = diagnostics
            metadata["metadata_sha256"] = _digest(metadata)
            (staged / "variant.json").write_text(json.dumps(metadata), encoding="utf-8")
            try:
                # Renaming a directory cannot replace a nonempty winner.
                staged.rename(self.root / key)
            except OSError:
                winner = self._read(key)
                if winner is None:
                    raise
                return winner[0]
        return _variant(key, metadata)

    @torch.no_grad()
    def fit(
        self,
        name: str,
        source: nn.Linear,
        bits: tuple[int, ...],
        *,
        seed: int,
        group_size: int,
        activations: torch.Tensor,
        hessian: torch.Tensor | None = None,
        refit: bool = False,
        check_budget: Callable[[], None] = lambda: None,
    ) -> list[Variant]:
        """Share rotated inputs, weights and Hessian across missing widths.

        With refit=True, run one Hessian-aware scale sweep after GPTQ while
        holding the packed scalar codes and second-level scale grids fixed.
        """
        entries = self._requests(name, bits, seed, group_size, hessian is not None, refit)
        fitted = {}
        missing = []
        for request, variant in entries:
            if variant is None:
                missing.append(request)
            else:
                fitted[variant.bits] = variant
        if missing:
            check_budget()
            if not activations.numel() or activations.shape[-1:] != (source.in_features,):
                raise ValueError("expected nonempty calibration activations matching input width")
            if hessian is not None and hessian.shape != (source.in_features, source.in_features):
                raise ValueError("expected a square input Hessian")
            patch = PatchConfig(quant=_config(missing[0]), rotation="fwht", seed=seed)
            work, rotation, act_rotation, rotated_hessian, *_ = _candidate_context(
                source, patch, seed, hessian
            )
            weight = rotation.rotate_weight(work.weight.float())
            inputs = act_rotation.rotate_activation(
                activations.reshape(-1, source.in_features).to(weight)
            )
            bias = work.bias.float() if work.bias is not None else None
            reference, energy = _reference(inputs, weight, bias)
            for i, request in enumerate(missing):
                if i:
                    check_budget()
                packed = Quantizer(_config(request)).quantize_weight(weight, H=rotated_hessian)
                predicted = F.linear(inputs, packed.dequantize().float())
                if bias is not None:
                    predicted = predicted + bias
                score = _score(predicted, reference, energy)
                fitted[request["bits"]] = self._publish(
                    request, source, act_rotation, packed, score
                )
                del predicted, packed
        return [fitted[width] for width in bits]

    @torch.no_grad()
    def fit_ternary(
        self,
        name: str,
        source: nn.Linear,
        *,
        seed: int,
        block: int,
        activations: torch.Tensor,
        check_budget: Callable[[], None] = lambda: None,
    ) -> Variant:
        """Fit one PTQ1_0 candidate and score its actual forward on calibration inputs."""
        request = _ternary_request(name, seed, block)
        record = self._read(self._key(request))
        if record:
            return record[0]
        check_budget()
        if not activations.numel() or activations.shape[-1:] != (source.in_features,):
            raise ValueError("expected nonempty calibration activations matching input width")
        work = cpu_staging_linear(source) if source.weight.device.type == "mps" else source
        inputs = activations.reshape(-1, source.in_features).to(
            device=work.weight.device, dtype=torch.float32
        )
        bias = work.bias.float() if work.bias is not None else None
        reference, energy = _reference(inputs, work.weight.float(), bias)
        layer = TritLinear.from_linear(work, block=block, seed=seed, check_budget=check_budget)
        check_budget()
        score = _score(layer(inputs), reference, energy)
        return self._publish(request, source, layer.act_rotation, layer.blocks, score)

    def screening_variant(self, variant: Variant) -> Variant:
        """Screen using the identical pre-encoding fit, avoiding repeated CPU page decoding."""
        if not variant.encoded:
            return variant
        record = self._read(variant.key)
        if record is None or record[0] != variant:
            raise ValueError("missing or inconsistent coded variant")
        parent = self._read(record[1]["request"]["parent"])
        if parent is None:
            raise ValueError("missing parent fit for coded projection")
        raw = parent[0]
        if (raw.name, raw.bits, raw.score, raw.rotation_block, "huffman_" + raw.format) != (
            variant.name,
            variant.bits,
            variant.score,
            variant.rotation_block,
            variant.format,
        ):
            raise ValueError("inconsistent parent fit for coded projection")
        return raw

    def load(
        self, variant: Variant, device: torch.device | str = "cpu"
    ) -> QuantLinear | TritLinear | EntropyLinear:
        """Restore the exact saved rotation and scales, without an FP cache."""
        record = self._read(variant.key)
        if record is None:
            raise FileNotFoundError(f"missing bank entry {variant.key}")
        stored, metadata = record
        if stored != variant:
            raise ValueError("variant does not match its bank entry")
        safe_open, *_ = checkpoint._require_safetensors()
        path = self.root / variant.key / "variant.safetensors"
        dtype = checkpoint._resolve_dtype(metadata["dtype"])
        with safe_open(path, framework="pt", device="cpu") as handle:
            if variant.encoded:
                from .entropy_linear import load_entropy

                keys = handle.keys()
                layer = load_entropy(metadata["qweight"], {k: handle.get_tensor(k) for k in keys})
                if (
                    variant.nbytes != layer.nbytes
                    or variant.format != "huffman_" + layer.kind
                    or layer.act_rotation.block != variant.rotation_block
                ):
                    raise ValueError("inconsistent entropy projection metadata")
                return layer.to(device=device).eval()
            rotation = checkpoint._build_rotation(metadata["rotation"])
            signs = handle.get_tensor("signs")
            if (
                signs.dtype != torch.int8
                or signs.shape != (rotation.dim,)
                or not ((signs == -1) | (signs == 1)).all()
            ):
                raise ValueError("invalid stored FWHT signs")
            rotation.load_state_dict({"signs": signs})
            bias = checkpoint._read_tensor(handle, metadata["bias"])
            spec = metadata["qweight"]
            if variant.format == "ptq1_0":
                blocks = handle.get_tensor(spec["blocks"])
                layer = TritLinear(blocks, rotation, bias, dtype=dtype)
                nbytes = blocks.nbytes + signs.nbytes + (bias.nbytes if bias is not None else 0)
                expected_block = math.gcd(layer.in_features, metadata["request"]["block"])
                if (
                    variant.bits != 2
                    or variant.nbytes != nbytes
                    or variant.rotation_block != expected_block
                    or spec["in_features"] != layer.in_features
                    or spec["out_features"] != layer.out_features
                ):
                    raise ValueError("inconsistent PTQ1_0 projection metadata")
                return layer.to(device=device).eval()
            if variant.format != "scalar":
                raise ValueError(f"unsupported variant format: {variant.format}")
            weight = checkpoint._read_quantized_weight(handle, spec)
        layer = QuantLinear(
            weight,
            rotation,
            bias=bias,
            fallback=False,
            fallback_dtype=dtype,
        )
        layer._quant_config = _config(metadata["request"])
        return layer.to(device=device).eval()
