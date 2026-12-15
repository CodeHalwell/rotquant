"""Hard projection distillation, rate regularisation and symbol accounting."""

import json
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rotquant import entropy_qat
from rotquant.entropy_qat import backward_entropy, fit_entropy_qat, soft_ternary_entropy
from rotquant.ternary import TernaryConfig, TernaryLinear
from rotquant.trits import TritLinear, unpack_trits


def test_soft_entropy_gradients_and_streamed_global_penalty():
    torch.manual_seed(10)
    student = TernaryLinear(nn.Linear(8, 5), TernaryConfig(4, 4))
    inputs = torch.randn(3, 8)
    student(inputs).square().mean().backward()
    initial = student.latent_weight.grad.clone()
    scale_grad = student.log_scales.grad.clone()
    scales = student.stored_scales().detach().repeat_interleave(4, 1)
    loss = 0.25 * soft_ternary_entropy(student.latent_weight / scales)
    (expected,) = torch.autograd.grad(loss, student.latent_weight)
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    backward_entropy(student, beta=0.25)
    torch.testing.assert_close(student.latent_weight.grad, initial + expected)
    assert torch.equal(student.log_scales.grad, scale_grad)


def test_zero_steps_matches_ptq_and_excludes_tail_padding():
    torch.manual_seed(17)
    teacher = nn.Linear(132, 7)
    x = torch.randn(3, 6, 132)
    initial = TritLinear.from_linear(teacher, block=128, seed=1)
    fitted = fit_entropy_qat(teacher, x, seed=1, steps=0, max_tokens=7)
    assert torch.equal(fitted.blocks, initial.blocks)
    assert torch.equal(fitted.act_rotation.signs, initial.act_rotation.signs)
    report = fitted.qat_report
    assert report["initial"] == report["final"]
    assert report["tokens"] == 7
    codes, _ = unpack_trits(fitted.blocks, 132)
    counts = torch.bincount(codes.flatten().long() + 1, minlength=3).tolist()
    assert report["final"]["counts_minus_zero_plus"] == counts
    assert sum(counts) == teacher.weight.numel()
    p = [n / sum(counts) for n in counts if n]
    assert report["final"]["entropy_bits_per_trit"] == pytest.approx(
        -sum(v * math.log2(v) for v in p)
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
)
def test_distil_packed_projection_in_inference_mode(monkeypatch, device):
    # Force multiple row tiles while retaining full-channel KL normalisation.
    monkeypatch.setattr(entropy_qat, "_rows", lambda width: 11)
    torch.manual_seed(42)
    teacher = nn.Linear(128, 38).to(device)
    x = torch.randn((2, 4, 128), device=device, requires_grad=True)
    snapshot = {k: v.clone() for k, v in teacher.state_dict().items()}
    with torch.inference_mode():
        layer = fit_entropy_qat(teacher, x, seed=8, steps=3, temperature=1.5, beta=0.03)
    assert all(torch.equal(v, snapshot[k]) for k, v in teacher.state_dict().items())
    assert all(p.grad is None for p in teacher.parameters()) and x.grad is None
    assert not layer.training and not list(layer.parameters())
    report = layer.qat_report
    assert report["tiles"] == 4 and report["tokens"] == 8
    assert report["final"]["objective"] < report["initial"]["objective"]
    actual = layer(x).reshape(8, 38)
    target = teacher(x).reshape(8, 38)
    kl = F.kl_div(
        F.log_softmax(actual / 1.5, -1), F.softmax(target / 1.5, -1), reduction="batchmean"
    )
    mse = (actual - target).square().sum() / target.square().sum()
    assert report["final"]["teacher_kl"] == pytest.approx(kl.detach().item(), abs=2e-6)
    assert report["final"]["relative_mse"] == pytest.approx(mse.detach().item(), abs=2e-6)
    codes, _ = unpack_trits(layer.blocks, 128)
    counts = torch.bincount(codes.flatten().long() + 1, minlength=3).tolist()
    assert report["final"]["counts_minus_zero_plus"] == counts
    json.dumps(report, allow_nan=False)


def test_rate_weight_changes_hard_symbols_independently_of_reconstruction():
    torch.manual_seed(42)
    teacher = nn.Linear(128, 38)
    x = torch.randn(8, 128)
    free = fit_entropy_qat(teacher, x, seed=8, beta=0)
    biased = fit_entropy_qat(teacher, x, seed=8, beta=4)
    a, b = free.qat_report["final"], biased.qat_report["final"]
    assert b["entropy_bits_per_trit"] < a["entropy_bits_per_trit"]
    assert b["zero_fraction"] > a["zero_fraction"]


def test_all_zero_group_and_gradient_are_finite():
    teacher = nn.Linear(16, 2, bias=False)
    teacher.weight.data.zero_()
    layer = fit_entropy_qat(teacher, torch.zeros(2, 16), seed=2, steps=2)
    assert layer.qat_report["final"]["counts_minus_zero_plus"] == [0, 32, 0]
    assert layer.qat_report["final"]["objective"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"steps": -1},
        {"max_tokens": 0},
        {"seed": False},
        {"beta": math.nan},
        {"beta": -1},
        {"temperature": 0},
        {"temperature": math.inf},
        {"block": 3},
    ],
)
def test_invalid_settings_fail_before_training(bad):
    with pytest.raises(ValueError):
        fit_entropy_qat(nn.Linear(8, 3), torch.randn(1, 8), **({"seed": 42} | bad))


def test_bad_inputs_and_budget():
    teacher = nn.Linear(8, 4)
    for x in [torch.empty(0, 8), torch.zeros(2, 4), torch.full((1, 8), math.nan)]:
        with pytest.raises(ValueError):
            fit_entropy_qat(teacher, x, seed=8)

    def stop():
        raise TimeoutError("budget")

    with pytest.raises(TimeoutError, match="budget"):
        fit_entropy_qat(teacher, torch.randn(2, 8), seed=8, check_budget=stop)
