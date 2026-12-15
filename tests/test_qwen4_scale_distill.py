"""Regression checks for teacher-guided scale-only expert updates."""

import pytest
import torch

from rotquant.codebooks import build_scalar_codebook
from rotquant.moe_fit_cuda import PAYLOAD
from rotquant.pack import pack_indices
from rotquant.rotate import fwht
from scripts import qwen4_scale_distill as sd


def _problem(bits):
    gen = torch.Generator().manual_seed(853)
    b, n, rows, groups = 3, 23, 7, 4
    levels = 3 if bits == 1 else 1 << bits
    codes = torch.randint(levels, (b, rows, groups, 128), generator=gen)
    book = (
        torch.tensor([-1.0, 0.0, 1.0])
        if bits == 1
        else build_scalar_codebook("gaussian", levels).centroids
    )
    signs = torch.randint(2, (b, 1, groups, 128), generator=gen) * 2 - 1
    basis = book[codes]
    scales = torch.rand((b, rows, groups), generator=gen).mul_(0.1).add_(0.01).half()
    if bits == 1:
        padded = torch.nn.functional.pad(codes, (0, 2)).view(-1, 26, 5)
        data = (padded * torch.tensor([1, 3, 9, 27, 81])).sum(-1).byte()
    else:
        data = pack_indices(codes, bits).data.view(torch.uint8)
    assert data.numel() == b * rows * groups * PAYLOAD[bits]
    packed = torch.cat((scales.view(torch.uint8).flatten(1), data.view(b, -1)), 1)
    restored = (fwht(basis * scales.float().unsqueeze(-1)) * signs).flatten(2)
    gains = torch.rand(scales.shape, generator=gen).mul_(0.4).add_(0.8)
    gains[:, 0] = 1
    teacher = (restored.view_as(basis) * gains[..., None]).flatten(2)
    x = torch.randn((b, n, 128 * groups), generator=gen)
    target = torch.bmm(x, teacher.transpose(1, 2))
    weights = torch.rand((b, n), generator=gen).square()
    weights[:, :3] = 0
    weights[1] = 0
    return (x, target, weights, restored, packed), (basis, signs, scales)


def _loss(x, target, weights, w):
    error = target - torch.bmm(x, w.transpose(1, 2))
    return (error.square() * weights[..., None]).sum(1)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_codes_frozen_replay_matches_and_every_row_is_safe(bits, device):
    inputs, (basis, signs, scales) = _problem(bits)
    args = [v.to(device) for v in inputs]
    snap = [v.clone() for v in args]
    packed, updated = sd.distill(*args)
    for old, original in zip(args, snap, strict=True):
        assert torch.equal(old, original)
    x, target, weights, before, payload = args
    end = 2 * scales[0].numel()
    assert torch.equal(packed[:, end:], payload[:, end:])
    assert torch.equal(packed[1], payload[1])
    assert torch.equal(updated[1], before[1])
    assert packed.shape == payload.shape and updated.shape == before.shape
    new = packed[:, :end].view(torch.float16).view_as(scales).cpu()
    ratio = new.float() / scales.float()
    assert (ratio >= 0.5).all() and (ratio <= 1.5).all()
    replay = (fwht(basis * new.float().unsqueeze(-1)) * signs).flatten(2)
    torch.testing.assert_close(updated.cpu(), replay, rtol=2e-5, atol=2e-7)
    base = _loss(x, target, weights, before)
    trial = _loss(x, target, weights, updated)
    assert (trial <= base).all()
    assert trial.sum() < base.sum() / 2


def test_weighted_update_matches_direct_ridge_solution():
    (x, target, weights, restored, packed), (_, _, scales) = _problem(3)
    ridge = 0.4
    proposal, _ = sd.distill(x, target, weights, restored, packed, ridge=ridge)
    fitted = proposal[:, : 2 * scales[0].numel()].view(torch.float16).view_as(scales)
    groups = scales.size(-1)
    blocks = restored[0, 3].double().view(groups, 128)
    acts = x[0].double().view(-1, groups, 128)
    importance = weights[0, :, None].double()
    design = (acts * blocks).sum(-1)
    penalty = ridge * (acts.square().mean(-1) * importance).sum(0) * blocks.square().sum(-1)
    normal = design.T @ (design * importance) + torch.diag(penalty)
    residual = target[0, :, 3].double() - design.sum(-1)
    rhs = (design * importance).T @ residual
    expected = (scales[0, 3].double() * (1 + torch.linalg.solve(normal, rhs))).half()
    assert torch.equal(fitted[0, 3], expected)
    # Zero-weight targets are irrelevant even when their error is large.
    target[:, :3].add_(10000)
    assert torch.equal(proposal, sd.distill(x, target, weights, restored, packed, ridge=ridge)[0])


def test_post_rounding_guard_rejects_worse_rows(monkeypatch):
    args, (_, _, scales) = _problem(2)
    x, target, _, restored, packed = args
    monkeypatch.setattr(sd, "_correction", lambda *args: torch.full_like(scales.float(), 0.25))
    target.copy_(torch.bmm(x, restored.transpose(1, 2)) * 1.05)
    trial, new = sd.distill(*args)
    assert torch.equal(trial, packed)
    assert torch.equal(new, restored)


def test_preserves_fp32_objective_under_autocast():
    args, _ = _problem(3)
    expected = sd.distill(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = sd.distill(*args)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))


def test_subnormal_and_saturated_half_endpoints_remain_in_bounds():
    old = torch.tensor([2**-24, 3 * 2**-24, 1 + 2**-10, 65504], dtype=torch.float16)
    for delta in (-9.0, 9.0):
        new = sd._round(old, torch.full_like(old.float(), delta))
        assert torch.isfinite(new).all()
        assert (new.float() >= 0.5 * old.float()).all()
        assert (new.float() <= 1.5 * old.float()).all()


def test_degenerate_groups_and_validation():
    (x, target, weights, restored, packed), _ = _problem(4)
    for n in (0, len(x[0])):
        same, kept = sd.distill(
            x[:, :n] * 0, target[:, :n], weights[:, :n], restored, packed, ridge=0
        )
        assert torch.equal(same, packed)
        assert torch.equal(kept, restored)
    with pytest.raises(ValueError, match="128"):
        sd.distill(x, target, weights, restored[..., 1:], packed)
    with pytest.raises(ValueError, match="packed"):
        sd.distill(x, target, weights, restored, packed[:, 1:])
    with pytest.raises(ValueError, match="FP32"):
        sd.distill(x.half(), target, weights, restored, packed)
    with pytest.raises(ValueError, match="ridge"):
        sd.distill(x, target, weights, restored, packed, ridge=float("nan"))
