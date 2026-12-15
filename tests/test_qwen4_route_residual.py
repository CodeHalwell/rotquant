"""Independent dense and low-rank references for the Qwen4 routed residual."""

import math

import pytest
import torch

from scripts import qwen4_route_residual as residual


def _sample():
    gen = torch.Generator().manual_seed(31256)
    active = torch.tensor([0, 2, 13, 44, 67, 92, 109, 113, 153, 177, 245, 255])
    ids = active[torch.rand(37, len(active), generator=gen).topk(8).indices]
    scores = torch.randn(37, 8, generator=gen).softmax(1)
    p = torch.zeros(37, 256).scatter_(1, ids, scores)
    errors = p[:, active] @ torch.randn(len(active), 2048, generator=gen)
    errors += 0.05 * torch.randn(37, 2048, generator=gen)
    return ids, scores, errors, p, active


def _reference(p, errors, rank, ridge):
    # Solve the augmented ridge problem using QR and a direct truncated SVD,
    # independently of the fitter's normal equations and Cholesky whitening.
    penalty = math.sqrt(ridge) * torch.eye(p.size(1), dtype=torch.float64)
    q, r = torch.linalg.qr(torch.cat([p.double(), penalty]))
    u, s, vh = torch.linalg.svd(q[: len(p)].T @ errors.double(), full_matrices=False)
    return torch.linalg.solve(r, (u[:, :rank] * s[:rank]) @ vh[:rank])


@pytest.mark.parametrize(("rank", "ridge"), [(1, 0.01), (9, 0.5), (16, 2)])
def test_matches_augmented_svd_ridge_after_fp16_rounding(rank, ridge):
    ids, scores, errors, p, active = _sample()
    reference = _reference(p[:, active], errors, rank, ridge)
    coeff, basis = residual.fit(ids, scores, errors, rank=rank, ridge=ridge)
    assert coeff.shape == (256, rank) and basis.shape == (rank, 2048)
    assert coeff.dtype == basis.dtype == torch.float16
    assert coeff.is_contiguous() and basis.is_contiguous()
    assert not coeff[p.sum(0) == 0].count_nonzero()
    torch.testing.assert_close(coeff.abs().amax(0), basis.abs().amax(1), rtol=0.001, atol=0)
    actual = coeff[active].double() @ basis.double()
    assert (actual - reference).norm() / reference.norm() < 0.001
    if rank > len(active):
        assert not coeff[:, len(active) :].count_nonzero()
        assert not basis[len(active) :].count_nonzero()


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_apply_uses_sparse_runtime_routes_and_fp32_matmul(device):
    ids, scores, errors, _, _ = _sample()
    ids, scores, errors = (t.to(device) for t in (ids, scores, errors))
    coeff, basis = residual.fit(ids, scores, errors)
    assert coeff.device == basis.device == ids.device
    # Change the routed experts after fitting, including a previously unused expert.
    ids = (ids + 1) % 256
    p = scores.new_zeros((len(ids), 256)).scatter_(1, ids, scores)
    expected = (p @ coeff.float()) @ basis.float()
    for length in (1, len(ids)):
        with torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16):
            output = residual.apply(ids[:length], scores[:length], coeff.float(), basis.float())
        assert output.dtype == torch.float32 and output.device == ids.device
        torch.testing.assert_close(output, expected[:length], rtol=1e-5, atol=2e-6)


def test_zero_errors_and_rank_deficient_routes():
    ids, scores, errors, _, _ = _sample()
    ids = ids[:1].expand_as(ids)
    scores = scores[:1].expand_as(scores)
    for y in (errors, torch.zeros_like(errors)):
        coeff, basis = residual.fit(ids, scores, y)
        result = residual.apply(ids, scores, coeff.float(), basis.float())
        assert torch.isfinite(result).all()
        assert not basis[1:].count_nonzero()
        assert (result - y).norm() <= y.norm()
        if not y.count_nonzero():
            assert not coeff.count_nonzero() and not basis.count_nonzero()


def test_zero_probability_experts_are_excluded_from_the_fp64_solve(monkeypatch):
    ids, scores, errors, _, _ = _sample()
    scores.zero_()
    original = torch.linalg.cholesky
    systems = []

    def capture(normal):
        systems.append((normal.shape, normal.dtype))
        return original(normal)

    monkeypatch.setattr(torch.linalg, "cholesky", capture)
    coeff, basis = residual.fit(ids, scores, errors)
    assert not systems and not coeff.count_nonzero() and not basis.count_nonzero()

    scores[ids == 255] = 1
    coeff, basis = residual.fit(ids, scores, errors, rank=16, ridge=2)
    assert systems == [((1, 1), torch.float64)]
    assert not coeff[:-1].count_nonzero() and not coeff[:, 1:].count_nonzero()
    assert not basis[1:].count_nonzero()
    selected = (ids == 255).any(1)
    expected = errors[selected].double().sum(0) / (selected.sum() + 2)
    actual = coeff[-1].double() @ basis.double()
    assert (actual - expected).norm() / expected.norm() < 0.001


def test_rejects_invalid_routes_and_targets():
    ids, scores, errors, _, _ = _sample()
    for index, value in (
        (0, -1),
        (0, 256),
        (0, 2**32),
        (0, ids[0, 1]),
        (1, -0.01),
        (1, 1.01),
        (1, torch.inf),
        (2, torch.nan),
    ):
        args = [ids.clone(), scores.clone(), errors.clone()]
        args[index][0, 0] = value
        with pytest.raises(ValueError):
            residual.fit(*args)


def test_rejects_wrong_shapes_and_parameters():
    ids, scores, errors, _, _ = _sample()
    for args in (
        (ids[:0], scores[:0], errors[:0]),
        (ids.int(), scores, errors),
        (ids[:, :-1], scores, errors),
        (ids, scores.half(), errors),
        (ids, scores[:-1], errors),
        (ids, scores, errors[:, :-1]),
        (ids, scores, errors.half()),
    ):
        with pytest.raises(ValueError):
            residual.fit(*args)
    for rank in (0, 257, 1.5, True):
        with pytest.raises(ValueError, match="rank"):
            residual.fit(ids, scores, errors, rank=rank)
    for ridge in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError, match="ridge"):
            residual.fit(ids, scores, errors, ridge=ridge)
