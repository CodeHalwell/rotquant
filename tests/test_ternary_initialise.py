import torch
from torch import nn

from rotquant._internal import expand_scales
from rotquant.block_train import BlockCall
from rotquant.ternary import TernaryConfig, TernaryLinear
from rotquant.ternary_initialise import (
    _refine_codes,
    activation_aware_initialise,
    fit_scales,
    weighted_error,
)
from rotquant.ternary_train import TernaryTrainConfig, initialise_from_activations


def test_refinement_accounts_for_cross_group_correlations_and_legal_symbols():
    # Either coordinate improves the first two rows. Moving both at once
    # increases the error, so the second group must see the first move.
    weight = torch.tensor([[.49, .49], [-.49, -.49], [2., -2.]])
    covariance = torch.tensor([[1., .9], [.9, 1.]])
    codes = weight.round().clamp(-1, 1)
    refined = _refine_codes(weight, codes, torch.ones_like(codes), covariance, 1)
    assert torch.equal(refined, torch.tensor([[1., 0.], [-1., 0.], [1., -1.]]))
    assert (weighted_error(weight, refined, covariance) <= weighted_error(weight, codes, covariance)).all()


def test_scale_updates_preserve_zero_curvature_groups_and_round_to_storage():
    weight = torch.tensor([[.24, -.9, 1.1, -.7, 2.1], [.36, .3, -.2, 0., -.5]])
    codes = weight.sign()
    scales = torch.ones(2, 3)
    covariance = torch.diag(torch.tensor([1., 2., 0., 0., 4.]))
    result = fit_scales(weight, codes, scales, covariance, 2)
    expected = torch.tensor([[.68, 1., 2.1], [.32, 1., .5]]).half().float()
    assert torch.equal(result, expected)


@torch.no_grad()
def test_zero_signal_leaves_latents_and_scales_unchanged():
    module = TernaryLinear(nn.Linear(16, 3, bias=False), TernaryConfig(8, 8))
    weight, scales = module.latent_weight.clone(), module.log_scales.clone()
    report = activation_aware_initialise(module, torch.zeros(16, 16), iterations=2)
    assert report["weighted_error_before"] == report["weighted_error_after"] == 0
    assert torch.equal(weight, module.latent_weight)
    assert torch.equal(scales, module.log_scales)


@torch.no_grad()
def test_rejection_restores_exact_outputs_with_frozen_scales():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(104)
        config = TernaryTrainConfig(quant=TernaryConfig(4, 4, learn_scales=False))
        source = nn.Sequential(nn.Linear(8, 8))
        student = nn.Sequential(TernaryLinear(source[0], config.quant))
        train, validation = torch.randn(24, 8), torch.randn(16, 8)
    # A perfect starting validation match forces the reject-and-restore path.
    baseline = student(validation)
    scales = student[0].log_scales.clone()
    report = initialise_from_activations(
        student, source, [BlockCall((train,), {}, source(train))],
        [BlockCall((validation,), {}, baseline)], config, "cpu")
    assert not report["accepted"]
    assert torch.equal(student[0].log_scales, scales)
    assert torch.equal(student(validation), baseline)


@torch.no_grad()
def test_correlated_initialisation_improves_unseen_activations_with_partial_groups():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        module = TernaryLinear(nn.Linear(128, 13, bias=False), TernaryConfig(30, 128))
        basis = torch.randn(12, 128)
        train, held_out = (torch.randn(n, 12) @ basis for n in (96, 70))
    rotated = module.act_rotation.rotate_activation(train)
    covariance = rotated.T @ rotated / len(train)
    weight = module.latent_weight.clone()
    target = module.act_rotation.rotate_activation(held_out) @ weight.T
    initial = module.to_quant_linear()(held_out)
    before = weighted_error(weight, module.quantized_weight(), covariance)

    original = covariance.clone()
    report = activation_aware_initialise(module, covariance, iterations=4, row_batch=5)
    packed = module.to_quant_linear()
    scales = expand_scales(packed.qweight.scales.float(), 30, 128)
    after = weighted_error(weight, module.hard_codes() * scales, covariance)
    assert torch.equal(covariance, original)
    assert report["diagonal_ridge"] == float(original.diagonal().mean())
    torch.testing.assert_close(torch.tensor(report["weighted_error_after"]), after.sum())
    assert (after <= before).all()
    assert torch.equal(packed(held_out), module(held_out))
    assert (packed(held_out) - target).square().sum() < (initial - target).square().sum()
