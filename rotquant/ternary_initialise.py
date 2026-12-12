"""Optional legal ternary fitting against captured rotated activation covariance."""
from __future__ import annotations

import torch

from ._internal import expand_scales
from .block_train import _tree_to


@torch.no_grad()
def rotated_covariance(source, site, rotation, records, device):
    covariance = torch.zeros(rotation.dim, rotation.dim, device=device, dtype=torch.float32)
    count = 0
    def capture(_module, args):
        nonlocal count
        values = rotation.rotate_activation(args[0]).reshape(-1, rotation.dim).float()
        covariance.add_(values.T @ values)
        count += values.shape[0]
    handle = source.get_submodule(site).register_forward_pre_hook(capture)
    try:
        for record in records:
            source(*_tree_to(record.args, device, None), **_tree_to(record.kwargs, device, None))
    finally:
        handle.remove()
    if not count or not torch.isfinite(covariance).all():
        raise ValueError("activation-aware ternary fitting requires finite captured activations")
    return covariance / count


def weighted_error(weight, quantized, covariance):
    residual = quantized - weight
    return ((residual @ covariance) * residual).sum(-1)


def legal_codes(weight, scales, group_size):
    expanded = expand_scales(scales, group_size, weight.shape[1])
    return torch.where(weight.abs() > expanded / 2, weight.sign(), 0)


def fit_scales(weight, codes, scales, covariance, group_size):
    quantized = codes * expand_scales(scales, group_size, weight.shape[1])
    original = scales.clone()
    before = weighted_error(weight, quantized, covariance)
    for group, start in enumerate(range(0, weight.shape[1], group_size)):
        end = min(start + group_size, weight.shape[1])
        selected = codes[:, start:end]
        direction = selected @ covariance[start:end]
        denominator = (direction[:, start:end] * selected).sum(-1)
        correlation = (direction * (weight - quantized)).sum(-1)
        numerator = correlation + scales[:, group] * denominator
        proposal = (numerator / denominator.clamp_min(1e-30)).clamp(2 ** -24, 65504)
        proposal = proposal.half().float()
        # Evaluate the actual rounded scale change with the scalar quadratic.
        # This avoids two full-width matrix products for every single group.
        delta = proposal - scales[:, group]
        accept = (denominator > 0) & (delta * (delta * denominator - 2 * correlation) < 0)
        scales[:, group] = torch.where(accept, proposal, scales[:, group])
        quantized[:, start:end] = selected * scales[:, group, None]
    improved = weighted_error(weight, quantized, covariance) < before
    scales.copy_(torch.where(improved[:, None], scales, original))
    return scales


def _refine_codes(weight, codes, scales, covariance, group_size):
    """Take the best improving one-symbol move per row in each group."""
    expanded = expand_scales(scales, group_size, weight.shape[1])
    residual = codes * expanded - weight
    gradient = residual @ covariance
    before = (gradient * residual).sum(-1)
    del residual
    diagonal = covariance.diagonal()
    refined = codes.clone()
    for start in range(0, weight.shape[1], group_size):
        group = slice(start, start + group_size)
        current = codes[:, group]
        direction = -gradient[:, group].sign()
        step = direction * expanded[:, group]
        # Changing q[j] by d changes r H r^T by 2 d (r H)[j] + d² H[j,j].
        change = step * (2 * gradient[:, group] + step * diagonal[group])
        change.masked_fill_((current + direction).abs() > 1, torch.inf)
        best, index = change.min(dim=1, keepdim=True)
        move = torch.where(best < 0, direction.gather(1, index), 0)
        refined[:, group].scatter_(1, index, current.gather(1, index) + move)
        # Account for all cross-group correlations before the next decision.
        delta = move * expanded[:, start:start + 1]
        gradient.addcmul_(delta, covariance.index_select(0, index.flatten() + start))
    del gradient
    # Rank-one updates accumulate rounding error. Recheck each row directly.
    accept = weighted_error(weight, refined * expanded, covariance) < before
    return torch.where(accept[:, None], refined, codes)


@torch.no_grad()
def activation_aware_initialise(module, covariance, *, iterations=4, row_batch=64):
    if covariance.shape != (module.in_features, module.in_features):
        raise ValueError("rotated covariance shape differs from ternary input width")
    covariance = covariance.to(module.latent_weight).float()
    if not torch.isfinite(covariance).all() or not torch.allclose(covariance, covariance.T):
        raise ValueError("rotated covariance must be finite and symmetric")
    # Calibration batches can have fewer independent tokens than channels.
    # Penalise weight error in unobserved directions at the average channel
    # energy. Always measure and accept against the unmodified covariance.
    observed = covariance
    covariance = observed.clone()
    ridge = observed.diagonal().mean().clamp_min(0)
    covariance.diagonal().add_(ridge)
    lipschitz = covariance.abs().sum(-1).max().clamp_min(1e-12)
    before, after = observed.new_zeros(()), observed.new_zeros(())
    initial_scales, initial_codes = module.stored_scales().detach(), module.hard_codes()
    for start in range(0, module.out_features, row_batch):
        end = min(start + row_batch, module.out_features)
        weight = module.latent_weight[start:end].detach()
        scales = initial_scales[start:end].clone()
        codes = initial_codes[start:end]
        quantized = codes * expand_scales(scales, module.config.group_size, module.in_features)
        initial_error = weighted_error(weight, quantized, observed)
        before += initial_error.sum()
        for _ in range(iterations):
            proposed = legal_codes(quantized - ((quantized - weight) @ covariance) / lipschitz,
                                   scales, module.config.group_size)
            candidate = proposed * expand_scales(scales, module.config.group_size, module.in_features)
            accept = weighted_error(weight, candidate, covariance) < weighted_error(weight, quantized, covariance)
            codes = torch.where(accept[:, None], proposed, codes)
            codes = _refine_codes(weight, codes, scales, covariance, module.config.group_size)
            # Frozen scales are absent from the block rollback snapshot.
            if module.log_scales.requires_grad:
                scales = fit_scales(weight, codes, scales, covariance, module.config.group_size)
            quantized = codes * expand_scales(scales, module.config.group_size, module.in_features)
        error = weighted_error(weight, quantized, observed)
        improved = error < initial_error
        after += torch.where(improved, error, initial_error).sum()
        module.latent_weight[start:end].copy_(torch.where(improved[:, None], quantized, weight))
        if module.log_scales.requires_grad:
            logs = module.log_scales[start:end]
            logs.copy_(torch.where(improved[:, None], scales.log(), logs))
    return {"covariance_basis": "captured_rotated_activations", "diagonal_ridge": float(ridge),
            "weighted_error_before": float(before), "weighted_error_after": float(after),
            "iterations": iterations}
