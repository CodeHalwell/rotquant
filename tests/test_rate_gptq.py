"""Independent assignment, entropy, rotation and storage checks."""

import math

import pytest
import torch

from rotquant.linear import QuantLinear
from rotquant.pack import unpack_indices
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rate_gptq import fit_rate_gptq
from rotquant.rotate import RandomizedHadamard


def _example(width=32, rows=16, tokens=80):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(913)
        source = torch.nn.Linear(width, rows)
        data = torch.randn(tokens, width) * torch.linspace(0.1, 2.5, width)
    return source, data


@pytest.mark.parametrize("bits", (3, 4, 5))
def test_rate_gptq_reproducible_and_input_preserving(bits):
    source, data = _example(192)
    original = {k: v.clone() for k, v in source.state_dict().items()}
    copy = data.clone()
    state = torch.get_rng_state()
    a = fit_rate_gptq(source, data.view(4, 20, -1), bits=bits, seed=15)
    b = fit_rate_gptq(source, data, bits=bits, seed=15)
    assert isinstance(a, QuantLinear) and isinstance(a.act_rotation, RandomizedHadamard)
    assert a.qweight.codebook.levels == 2 ** (bits + 1)
    assert a.qweight.packed.bits == bits + 1
    assert a.qweight.scales.dtype == torch.uint8
    assert a.qweight.scales.shape == (16, 2)
    assert torch.equal(a.act_rotation.signs, b.act_rotation.signs)
    assert torch.equal(a.qweight.packed.data, b.qweight.packed.data)
    assert torch.equal(a(data), b(data)) and torch.isfinite(a(data)).all()
    assert a._fp_cache is None and a.bias.data_ptr() != source.bias.data_ptr()
    assert torch.equal(state, torch.get_rng_state())
    assert all(torch.equal(original[k], v) for k, v in source.state_dict().items())
    assert source.training and not a.training and torch.equal(copy, data)


def test_assignment_matches_serial_rotated_gptq_with_rate():
    source, data = _example()
    slope = 8.0
    layer = fit_rate_gptq(source, data, bits=3, group_size=8, seed=7, steps=0, rate_lambda=slope)
    rotation = RandomizedHadamard(32, block=32, seed=7)
    assert torch.equal(rotation.signs, layer.act_rotation.signs)
    w = rotation.rotate_weight(source.weight.detach())
    x = rotation.rotate_activation(data)
    h = x.T @ x / x.shape[0]
    order = h.diagonal().argsort(descending=True, stable=True)
    h = h[order][:, order]
    h.diagonal().add_(h.diagonal().mean() * 0.01)
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    scales = layer.qweight.main_scales()
    centroids = layer.qweight.codebook.centroids
    delta = centroids[1] - centroids[0]
    # Independently derive smoothed prices from pilot RMS assignments.
    groups = w.reshape(-1, 8)
    normalised = groups / groups.square().mean(dim=1, keepdim=True).sqrt()
    initial = (normalised.flatten()[:, None] - centroids).abs().argmin(dim=1)
    counts = initial.bincount(minlength=16).float() + 0.5
    price = slope * math.log(2) / 6 * delta.square() * scales.square().mean()
    price *= inverse.diagonal().square().reciprocal().median()
    rate = -(counts / counts.sum()).log2()
    residual = w[:, order].clone()
    expected = torch.empty_like(w, dtype=torch.long)
    for i, column in enumerate(order):
        choices = scales[:, column // 8, None] * centroids
        errors = (residual[:, i, None] - choices) / inverse[i, i]
        codes = (errors.square() + price * rate).argmin(dim=1)
        expected[:, column] = codes
        update = errors.gather(1, codes[:, None])
        residual[:, i + 1 :] -= update * inverse[i, i + 1 :]
    actual = unpack_indices(layer.qweight.packed).view_as(expected)
    assert torch.equal(expected, actual)


def test_zero_rate_reproduces_original_gptq_and_higher_price_reduces_entropy():
    source, _ = _example(width=128, rows=48)
    x = torch.eye(128)
    free = fit_rate_gptq(source, x, seed=3, steps=0, bits=4, rate_lambda=0)
    priced = fit_rate_gptq(source, x, seed=3, steps=0, bits=4, rate_lambda=10)
    control = Quantizer(
        QuantConfig(
            bits=5,
            codebook="uniform",
            scale_bits=8,
            error_comp="gptq",
            gptq_recompute_scales=False,
        ),
        codebook=free.qweight.codebook,
    )
    w = free.act_rotation.rotate_weight(source.weight.detach())
    xr = free.act_rotation.rotate_activation(x)
    plain = control.quantize_weight(w, H=xr.T @ xr / len(x))
    assert torch.equal(free.qweight.packed.data, plain.packed.data)
    assert torch.equal(free.qweight.codebook.centroids, priced.qweight.codebook.centroids)

    def entropy(layer):
        idx = unpack_indices(layer.qweight.packed)
        probs = idx.bincount().float() / idx.numel()
        return -(probs * probs.clamp_min(1e-30).log2()).sum()

    assert entropy(priced) < entropy(free)


def test_sign_search_learns_from_calibration_and_preserves_orthogonality():
    source, x = _example(width=512)
    fitted = fit_rate_gptq(source, x, bits=4, seed=3, steps=4)
    other = fit_rate_gptq(source, x.flip(-1), bits=4, seed=3, steps=4)
    rotation = fitted.act_rotation
    assert not torch.equal(rotation.signs, RandomizedHadamard(512, seed=3).signs)
    assert not torch.equal(rotation.signs, other.act_rotation.signs)
    torch.testing.assert_close(rotation.inverse_activation(rotation.rotate_activation(x)), x)


def test_dead_columns_and_empty_groups_are_finite():
    source, x = _example(width=17)
    with torch.no_grad():
        source.weight.zero_()
    layer = fit_rate_gptq(source, torch.zeros_like(x), bits=4, seed=3)
    assert torch.isfinite(layer(x)).all()


@pytest.mark.parametrize(
    "bad",
    [
        {"bits": 6},
        {"steps": -1},
        {"rate_lambda": -1},
        {"rate_lambda": float("nan")},
        {"seed": True},
        {"group_size": 0},
    ],
)
def test_bad_settings(bad):
    source, x = _example()
    with pytest.raises(ValueError):
        fit_rate_gptq(source, x, **({"bits": 4, "seed": 7} | bad))


def test_bad_inputs_and_budget():
    source, x = _example()
    for bad in (x[:0], x[:, :-1], x * torch.nan):
        with pytest.raises(ValueError):
            fit_rate_gptq(source, bad, bits=4, seed=7)

    def stop():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        fit_rate_gptq(source, x, bits=4, seed=7, check_budget=stop)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_rate_projection():
    source, data = _example(width=128)
    source = source.cuda().half()
    with torch.autocast(device_type="cuda"):
        fitted = fit_rate_gptq(source, data, bits=4, seed=0)
    assert fitted.qweight.packed.data.is_cuda
    assert fitted.qweight.codebook.centroids.dtype == torch.float32
    assert torch.isfinite(fitted(data.cuda().half())).all()
