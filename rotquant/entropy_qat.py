"""Ternary rate regularisation for projection fitting and global distillation.

Fit one bounded tile of latent weights at a time. The projection teacher and
softmax still span every output channel. Only canonical PTQ1_0 blocks survive
the fit. The entropy is a differentiable proxy for the rate, while the
allocator charges the encoded tensor bytes.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from .ternary import TernaryLinear, _TernarySTE
from .trits import GROUP_SIZE, TritLinear, _rows, pack_trits, unpack_trits


def _entropy(counts: torch.Tensor) -> torch.Tensor:
    p = counts.float() / counts.sum()
    return -(p * p.clamp_min(1e-12).log2()).sum()


def _histogram(codes: torch.Tensor) -> torch.Tensor:
    negative = (codes < 0).sum()
    positive = (codes > 0).sum()
    return torch.stack((negative, codes.numel() - negative - positive, positive))


def soft_ternary_entropy(
    normalized: torch.Tensor, *, other_counts: torch.Tensor | None = None
) -> torch.Tensor:
    """Smooth the two hard decision boundaries at ±0.5 over 0.1 scale units."""
    negative = torch.sigmoid((-normalized - 0.5) * 10).sum()
    positive = torch.sigmoid((normalized - 0.5) * 10).sum()
    zero = (normalized.numel() - negative - positive).clamp_min(0)
    counts = torch.stack((negative, zero, positive))
    return _entropy(counts if other_counts is None else counts + other_counts)


def symbol_stats(counts: torch.Tensor) -> dict:
    """Report signed trit frequencies excluding padded positions."""
    values = [int(x) for x in counts.tolist()]
    return {
        "counts_minus_zero_plus": values,
        "zero_fraction": values[1] / sum(values),
        "entropy_bits_per_trit": float(_entropy(counts)),
    }


def backward_entropy(model: nn.Module, beta: float) -> None:
    """Add a weight-averaged local entropy gradient after whole-model KL.

    Each tile has independent symbol frequencies. Accumulate directly into
    existing latent gradients, without retaining a second whole-model graph.
    Scales are held fixed for this term, as in the hard STE.
    """
    sites = [m for m in model.modules() if isinstance(m, TernaryLinear)]
    total = sum(m.latent_weight.numel() for m in sites)
    for site in sites:
        latent = site.latent_weight
        if latent.grad is None:
            continue
        step = _rows(site.in_features)
        with torch.no_grad():
            scales = site.stored_scales()
        for start in range(0, latent.shape[0], step):
            rows = slice(start, start + step)
            part = latent[rows].detach().requires_grad_()
            scale = scales[rows].repeat_interleave(site.config.group_size, 1)[:, : site.in_features]
            loss = soft_ternary_entropy(part / scale) * (beta * part.numel() / total)
            (grad,) = torch.autograd.grad(loss, part)
            latent.grad[rows].add_(grad)


def _terms(y, target, teacher_logp, temperature):
    mse = (y - target).square().mean() / target.square().mean().clamp_min(1e-12)
    logp = F.log_softmax(y / temperature, dim=-1)
    kl = F.kl_div(logp, teacher_logp, reduction="batchmean", log_target=True)
    return mse, kl


def _report(y, target, teacher_logp, temperature, counts, beta):
    mse, kl = _terms(y, target, teacher_logp, temperature)
    objective = mse + temperature**2 * kl + beta * _entropy(counts)
    if not torch.isfinite(objective):
        raise FloatingPointError("nonfinite hard ternary objective")
    return {
        **symbol_stats(counts),
        "relative_mse": float(mse),
        "teacher_kl": float(kl),
        "objective": float(objective),
    }


def _expand(scales, width):
    return scales.repeat_interleave(GROUP_SIZE, dim=1)[:, :width]


def _train_rows(
    rows,
    module,
    layer,
    inputs,
    target,
    teacher_logp,
    outputs,
    counts,
    steps,
    beta,
    temperature,
    check_budget,
):
    width = layer.in_features
    codes, scales = unpack_trits(layer.blocks[rows], width)
    outside = counts - _histogram(codes)
    weight = layer.act_rotation.rotate_weight(module.weight[rows].detach().float())
    latent = nn.Parameter(weight / _expand(scales.float(), width))
    log_scale = nn.Parameter(scales.float().log())
    bias = None if layer.bias is None else layer.bias[rows].float()
    optimiser = torch.optim.Adam(
        [
            {"params": [latent], "lr": 0.025},
            {"params": [log_scale], "lr": 0.01},
        ]
    )
    best_score = inputs.new_tensor(math.inf)
    best_codes, best_scales = codes, scales
    for step in range(steps + 1):
        check_budget()
        optimiser.zero_grad(set_to_none=True)
        symbols = _TernarySTE.apply(latent)
        raw = log_scale.clamp(-16.635532, 11.089866).exp()
        rounded = raw + (raw.half().float() - raw).detach()
        prediction = F.linear(inputs, symbols * _expand(rounded, width), bias)
        full = torch.cat((outputs[:, : rows.start], prediction, outputs[:, rows.stop :]), 1)
        mse, kl = _terms(full, target, teacher_logp, temperature)
        distortion = mse + temperature**2 * kl
        # Keep the best deployable hard assignment, including step zero.
        with torch.no_grad():
            score = distortion + beta * _entropy(outside + _histogram(symbols))
            improved = score < best_score
            best_score = torch.where(improved, score, best_score)
            best_codes = torch.where(improved, symbols.to(torch.int8), best_codes)
            best_scales = torch.where(improved, rounded.half(), best_scales)
        if step == steps:
            break
        loss = distortion
        if beta:
            loss = loss + beta * soft_ternary_entropy(latent, other_counts=outside)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([latent, log_scale], 1.0, error_if_nonfinite=True)
        optimiser.step()
    with torch.no_grad():
        layer.blocks[rows] = pack_trits(best_codes, best_scales)
        outputs[:, rows] = F.linear(
            inputs, best_codes.float() * _expand(best_scales.float(), width), bias
        )
    return outside + _histogram(best_codes)


@torch.inference_mode(False)
@torch.enable_grad()
def fit_entropy_qat(
    module: nn.Linear,
    activations: torch.Tensor,
    *,
    seed: int,
    block: int = 128,
    steps: int = 4,
    beta: float = 0.01,
    temperature: float = 2.0,
    max_tokens: int = 128,
    check_budget: Callable[[], None] = lambda: None,
) -> TritLinear:
    """Fit an independent PTQ1_0 candidate without updating the teacher.

    Minimise relative MSE + T² KL(teacher/T || student/T) + beta H(symbols).
    The distributions here are over projection outputs on calibration inputs.
    The separate global QAT stage uses the language model's token logits.
    """
    if not isinstance(module, nn.Linear) or min(module.weight.shape) < 1:
        raise ValueError("expected a nonempty nn.Linear")
    if type(seed) is not int or type(steps) is not int or steps < 0:
        raise ValueError("expected integer seed and nonnegative integer steps")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if not math.isfinite(beta) or beta < 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("expected finite nonnegative beta and positive temperature")
    if (
        activations.shape[-1:] != (module.in_features,)
        or not activations.numel()
        or not activations.is_floating_point()
    ):
        raise ValueError("expected nonempty floating calibration activations matching input width")
    check_budget()
    with torch.no_grad(), torch.autocast(device_type=module.weight.device.type, enabled=False):
        x = activations.detach().reshape(-1, module.in_features)
        if len(x) > max_tokens:
            index = torch.arange(max_tokens, device=x.device) * len(x) // max_tokens
            x = x.index_select(0, index)
        x = x.to(device=module.weight.device, dtype=torch.float32)
        if not torch.isfinite(x).all():
            raise ValueError("expected finite calibration activations")
        layer = TritLinear.from_linear(module, block=block, seed=seed, check_budget=check_budget)
        inputs = layer.act_rotation.rotate_activation(x)
        target = inputs.new_empty((len(x), module.out_features))
        outputs = torch.empty_like(target)
        counts = torch.zeros(3, device=inputs.device, dtype=torch.long)
        step = _rows(module.in_features)
        tiles = [
            slice(i, min(i + step, module.out_features))
            for i in range(0, module.out_features, step)
        ]
        for rows in tiles:
            check_budget()
            bias = None if layer.bias is None else layer.bias[rows].float()
            target[:, rows] = F.linear(x, module.weight[rows].float(), bias)
            codes, scales = unpack_trits(layer.blocks[rows], module.in_features)
            counts += _histogram(codes)
            weight = codes.float() * _expand(scales.float(), module.in_features)
            outputs[:, rows] = F.linear(inputs, weight, bias)
        teacher_logp = F.log_softmax(target / temperature, dim=-1)
        initial = _report(outputs, target, teacher_logp, temperature, counts, beta)

    with torch.autocast(device_type=inputs.device.type, enabled=False):
        if steps:
            for rows in tiles:
                counts = _train_rows(
                    rows,
                    module,
                    layer,
                    inputs,
                    target,
                    teacher_logp,
                    outputs,
                    counts,
                    steps,
                    beta,
                    temperature,
                    check_budget,
                )
        final = _report(outputs, target, teacher_logp, temperature, counts, beta)
    layer.qat_report = {
        "teacher": "source_projection",
        "steps_per_tile": steps,
        "tiles": len(tiles),
        "tokens": len(inputs),
        "temperature": temperature,
        "beta": beta,
        "initial": initial,
        "final": final,
    }
    return layer.eval()
