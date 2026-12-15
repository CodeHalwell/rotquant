"""Entropy-constrained GPTQ with calibration-learned signed Hadamard blocks.

The pilot aims at a symbol entropy slightly below the nominal bit budget.
Only the serialised candidate can establish its true cost, including page
boundaries and lookup tables. No probability model is needed for inference.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn

from ._internal import expand_scales, group_scales_rms
from .codebooks import ScalarCodebook
from .linear import QuantLinear
from .quantize import QuantConfig, Quantizer
from .rotate import RandomizedHadamard, fwht


def _sample_rows(tensor, limit=64):
    """Evenly spaced observations, bounding rotation search and pilot memory."""
    rows = tensor.shape[0]
    if rows <= limit:
        return tensor
    indices = torch.arange(limit, device=tensor.device) * (rows - 1) // (limit - 1)
    return tensor.index_select(0, indices)


def _histogram(codes, levels):
    """One fixed-size histogram per row. All counts are exact in float32."""
    counts = torch.zeros((codes.shape[0], levels), device=codes.device, dtype=torch.float32)
    counts.scatter_add_(1, codes, torch.ones_like(codes, dtype=torch.float32))
    return counts


def _entropy(counts):
    p = counts / counts.sum(dim=-1, keepdim=True)
    return -(p * p.clamp_min(1e-30).log2()).sum(dim=-1)


def _indices(values, step, levels):
    return ((values / step).floor() + levels // 2).clamp_(0, levels - 1).long()


def _learn_signs(rotation, weight, inputs, levels, step, steps, seed, rate_lambda, check_budget):
    """Greedily accept sign changes independently for each Hadamard block.

    This cheap proxy ignores cross-block correlations. The final GPTQ fit
    below uses all calibration rows and the full rotated second moment.
    """
    if not steps or rotation.block == 1:
        return
    block = rotation.block
    x = _sample_rows(inputs).reshape(-1, rotation.dim // block, block).transpose(0, 1)
    w = _sample_rows(weight).reshape(-1, rotation.dim // block, block).transpose(0, 1)
    scale = w.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    unit = w.square().mean((1, 2)) * x.square().mean((1, 2))
    price = rate_lambda * math.log(2) / 6 * step**2 * unit

    def objective(signs):
        rotated = fwht(w * signs)
        codes = _indices(rotated / scale, step, levels)
        approx = (codes.float() - levels // 2 + 0.5) * step * scale
        residual = torch.bmm(fwht(x * signs), (rotated - approx).transpose(1, 2))
        distortion = residual.square().mean((1, 2)) / block
        rate = _entropy(_histogram(codes.flatten(1), levels))
        return distortion + price * rate

    signs = rotation.signs.view(-1, 1, block)
    best = objective(signs)
    generator = torch.Generator(device="cpu").manual_seed(seed ^ 0x4F574854)
    for _ in range(steps):
        check_budget()
        flip = torch.randint(8, signs.shape, generator=generator, device="cpu") == 0
        proposal = torch.where(flip.to(signs.device), -signs, signs)
        score = objective(proposal)
        improve = score < best
        signs.copy_(torch.where(improve[:, None, None], proposal, signs))
        best = torch.where(improve, score, best)


def _fit_grid(weight, bits, group_size):
    """Fit a symmetric mid-rise grid and a smoothed pilot rate per symbol."""
    sample = _sample_rows(weight)
    scales = group_scales_rms(sample, group_size)
    values = (sample / expand_scales(scales, group_size, sample.shape[1])).reshape(1, -1)
    levels = 2 ** (bits + 1)
    # Reserve some headroom for non-ideal Huffman lengths and page metadata.
    # Bounded steps avoid pathological grids on zero or tiny samples.
    low = weight.new_tensor(2.0 / 2**bits)
    high = weight.new_tensor(8.0 / 2**bits)
    for _ in range(10):
        step = (low + high) / 2
        counts = _histogram(_indices(values, step, levels), levels)
        too_wide = _entropy(counts)[0] > bits - 0.2
        low = torch.where(too_wide, step, low)
        high = torch.where(too_wide, high, step)
    centroids = (torch.arange(levels, device=weight.device) - levels // 2 + 0.5) * high
    counts = _histogram(_indices(values, high, levels), levels)[0] + 0.5
    return ScalarCodebook(centroids, name="uniform"), -(counts / counts.sum()).log2()


class _RateQuantizer(Quantizer):
    def __init__(self, config, codebook, rates, rate_lambda):
        super().__init__(config, codebook=codebook)
        self.rates = rates
        self.rate_lambda = rate_lambda

    def _gptq_penalty(self, scales, inverse_factor):
        if not self.rate_lambda:
            return None
        # Normalise the price across layers. For a fine uniform quantiser
        # D ~= step^2/12 and -dD/dR ~= 2 ln(2) D. Use the median conditional
        # curvature so a few high-energy columns cannot set every code price.
        step = self.codebook.centroids[1] - self.codebook.centroids[0]
        curvature = inverse_factor.diagonal().square().reciprocal().median()
        unit = scales.square().mean() * curvature
        penalty = self.rate_lambda * math.log(2) / 6 * step.square() * unit * self.rates
        if not torch.isfinite(penalty).all():
            raise ValueError("non-finite GPTQ rate penalty")
        return penalty


@torch.no_grad()
def fit_rate_gptq(
    module: nn.Linear,
    activations: torch.Tensor,
    *,
    bits: int,
    seed: int,
    group_size: int = 128,
    steps: int = 2,
    rate_lambda: float = 1.0,
    check_budget: Callable[[], None] = lambda: None,
) -> QuantLinear:
    """Fit a W3/W4/W5 target with twice the usual number of centroids.

    The returned scalar layer has *bits + 1* packed indices until entropy
    encoded. Zero steps preserves the original seeded rotation. Zero
    rate_lambda selects conventional nearest-centroid GPTQ on the same grid.
    """
    if type(bits) is not int or bits not in (3, 4, 5):
        raise ValueError("rate GPTQ requires target bits 3, 4 or 5")
    if type(steps) is not int or steps < 0 or type(group_size) is not int or group_size < 1:
        raise ValueError("steps must be nonnegative and group_size positive")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("invalid rate GPTQ seed")
    if type(rate_lambda) not in (float, int) or not math.isfinite(rate_lambda) or rate_lambda < 0:
        raise ValueError("rate_lambda must be finite and nonnegative")
    if not isinstance(module, nn.Linear) or min(module.in_features, module.out_features) <= 0:
        raise ValueError("expected a nonempty linear projection")
    width = module.in_features
    if not activations.numel() or activations.shape[-1:] != (width,):
        raise ValueError("expected nonempty calibration activations matching input width")
    check_budget()
    device = module.weight.device
    work = torch.device("cpu") if device.type == "mps" else device
    weight = module.weight.detach().to(device=work, dtype=torch.float32)
    inputs = activations.detach().reshape(-1, width).to(weight)
    if not torch.isfinite(inputs).all() or not torch.isfinite(weight).all():
        raise ValueError("weights and calibration activations must be finite")
    if module.bias is not None and not torch.isfinite(module.bias).all():
        raise ValueError("bias must be finite")

    with torch.autocast(device_type=work.type, enabled=False):
        rotation = RandomizedHadamard(width, block=math.gcd(width, 128), seed=seed, device=work)
        levels = 2 ** (bits + 1)
        # Entropy of a standard Gaussian minus log2(step) approximates rate.
        step = math.sqrt(2 * math.pi * math.e) * 2 ** (0.2 - bits)
        _learn_signs(rotation, weight, inputs, levels, step, steps, seed, rate_lambda, check_budget)
        check_budget()
        rotated = rotation.rotate_weight(weight)
        codebook, rates = _fit_grid(rotated, bits, group_size)
        x = rotation.rotate_activation(inputs)
        hessian = (x.T @ x) / x.shape[0]
        cfg = QuantConfig(
            bits=bits + 1,
            seed=seed,
            codebook="uniform",
            scale="rms",
            group_size=group_size,
            scale_bits=8,
            error_comp="gptq",
            gptq_recompute_scales=False,
        )
        quantizer = _RateQuantizer(cfg, codebook, rates, rate_lambda)
        check_budget()
        packed = quantizer.quantize_weight(rotated, H=hessian)
        check_budget()
    return (
        QuantLinear(packed, rotation, bias=module.bias, fallback_dtype=module.weight.dtype)
        .to(device=device)
        .eval()
    )
