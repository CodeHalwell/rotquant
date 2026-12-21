"""Packed input correction for the direct Qwen4 CPU projection loader."""

import hashlib
from dataclasses import dataclass

import torch
from safetensors.torch import load_file

from scripts import qwen4_adaptive_check as check

FORMAT = "qwen4-channel-affine-v1"
VARIANT = "iq-activation"
SHAPE = (40, 2048)
FILENAME = "activation.safetensors"
SCOPES = ("experts", "router", "routed", "all")
CROSS_FORMAT = "qwen4-cross-residual-v1"
CROSS_LAYERS = (17, *range(20, 30))
CROSS_RANK = 3


def _normalize(z, x):
    norm = torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-12)
    return z * (torch.linalg.vector_norm(x, dim=-1, keepdim=True) / norm)


@dataclass(frozen=True)
class CrossCorrection:
    left: torch.Tensor
    right: torch.Tensor
    strength: float
    normalize: bool
    scope = "experts"

    def branches(self, x):
        z = x + self.strength * ((x @ self.left) @ self.right)
        return x, _normalize(z, x) if self.normalize else z, x


@dataclass(frozen=True)
class Correction:
    scale: torch.Tensor
    bias: torch.Tensor
    scope: str
    normalize: bool

    def branches(self, x):
        """Return the inputs for routing, routed experts and the shared expert."""
        z = x * self.scale + self.bias
        if self.normalize:
            z = _normalize(z, x)
        return (
            x if self.scope == "experts" else z,
            x if self.scope == "router" else z,
            z if self.scope == "all" else x,
        )


def encode(scale, bias):
    if (
        scale.shape != SHAPE
        or bias.shape != SHAPE
        or not torch.isfinite(scale).all()
        or not torch.isfinite(bias).all()
    ):
        raise ValueError("Invalid input calibration")
    step = bias.abs().amax(1, keepdim=True) / 127
    q = (bias / step.clamp_min(1e-20)).round().clamp(-127, 127).to(torch.int8)
    return {"scale": scale.half().contiguous(), "bias": q.contiguous(), "step": step.float()}


def decode(data):
    if set(data) != {"scale", "bias", "step"}:
        raise ValueError("Unexpected activation tensors")
    scale, bias, step = data["scale"], data["bias"], data["step"]
    if (
        scale.shape != SHAPE
        or bias.shape != SHAPE
        or step.shape != (SHAPE[0], 1)
        or scale.dtype != torch.float16
        or bias.dtype != torch.int8
        or step.dtype != torch.float32
        or not ((scale >= 0.25) & (scale <= 4)).all()
        or not ((step >= 0) & (step <= 1)).all()
        or (bias == -128).any()
    ):
        raise ValueError("Invalid packed input correction")
    return scale.float(), bias.float() * step


def fingerprint(scale, bias):
    """Identify the coefficients used at inference independent of file serialization."""
    return hashlib.sha256(
        torch.stack([scale, bias]).contiguous().numpy().astype("<f4").tobytes()
    ).hexdigest()


def cross_values(data, strength):
    """Read one compact pair per active layer, preserving the order of the product."""
    n, width = len(CROSS_LAYERS), SHAPE[1]
    if (
        type(strength) not in (float, int)
        or strength not in (0.25, 0.5, 1.0)
        or set(data) != {"left", "right"}
        or data["left"].shape != (n, width, CROSS_RANK)
        or data["right"].shape != (n, CROSS_RANK, width)
        or any(t.dtype != torch.float16 or not torch.isfinite(t).all() for t in data.values())
    ):
        raise ValueError("Invalid cross-channel factors")
    left, right = data["left"].float(), data["right"].float()
    if not left.any(dim=(1, 2)).all() or not right.any(dim=(1, 2)).all():
        raise ValueError("Expected a nonzero correction for each selected layer")
    # Powers of two are exact for these FP16 values promoted to FP32. Include
    # effective strength in scoring identity while keeping the original FP16 pair.
    digest = hashlib.sha256(CROSS_FORMAT.encode() + bytes(CROSS_LAYERS))
    for value in (left, right * strength):
        digest.update(value.contiguous().numpy().astype("<f4").tobytes())
    return left, right, digest.hexdigest()


def load(root, manifest):
    spec = manifest.get("activation")
    if "activation" not in manifest and manifest.get("variant") != VARIANT:
        return None
    cross = isinstance(spec, dict) and spec.get("format") == CROSS_FORMAT
    keys = {"format", "sha256", "values_sha256", "scope", "normalize"}
    if cross:
        keys.add("strength")
    if (
        manifest.get("variant") != VARIANT
        or manifest.get("direct_only") is not True
        or not isinstance(spec, dict)
        or set(spec) != keys
        or spec["format"] not in (FORMAT, CROSS_FORMAT)
        or (cross and spec["scope"] != "experts")
        or spec["scope"] not in SCOPES
        or type(spec["normalize"]) is not bool
    ):
        raise ValueError("Incompatible activation manifest")
    path = root / FILENAME
    check._pin(path, spec["sha256"])
    if path.stat().st_size > (268 if cross else 256) << 10:
        raise ValueError("Oversized correction")
    if cross:
        left, right, digest = cross_values(load_file(path), spec["strength"])
        if digest != spec["values_sha256"]:
            raise ValueError("Inconsistent cross-channel coefficients")
        layers = [None] * SHAPE[0]
        for i, lft, rgt in zip(CROSS_LAYERS, left, right, strict=True):
            layers[i] = CrossCorrection(lft, rgt, spec["strength"], spec["normalize"])
        return layers
    scale, bias = decode(load_file(path))
    if fingerprint(scale, bias) != spec["values_sha256"]:
        raise ValueError("Inconsistent effective activation controls")
    layers = [
        None
        if torch.all(s == 1) and not b.any()
        else Correction(s, b, spec["scope"], spec["normalize"])
        for s, b in zip(scale, bias, strict=True)
    ]
    if not any(layers):
        raise ValueError("Expected a non-identity activation correction")
    return layers
