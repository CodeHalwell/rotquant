"""Routing, prefill isolation and replay checks for the corrected one-token path."""

from types import SimpleNamespace

import pytest
import torch

from rotquant import moe_cuda
from scripts import qwen4_speed_fused as speed
from scripts import qwen4_speed_graph as graph
from scripts.qwen4_route_patch import Corrected
from scripts.qwen4_small_fit import GROUPS, books
from scripts.qwen4_small_runtime import SplitMoE
from scripts.qwen4_speed import _PackedAdapter


class _Spy:
    def __init__(self, target=None, offload=False):
        self.host_nbytes = int(offload)
        self.target = target

    def __call__(self, x, ids, scores):
        self.ids, self.scores = ids, scores
        if self.target is not None:
            return self.target(x, ids, scores)
        return x * scores[:, :1] + ids[:, :1].float() / 256


def _model(*branches):
    layers = [SimpleNamespace(mlp=_PackedAdapter(branch).eval()) for branch in branches]
    return SimpleNamespace(text=SimpleNamespace(layers=layers))


def _branch(offload=False, cuda=False):
    gen = torch.Generator().manual_seed(1931)
    router = torch.randn(8 if cuda else 256, 2048, generator=gen).mul_(0.02)
    weights = torch.randn(3 * 2048 * 512 + 2048, generator=gen).mul_(0.015)
    if cuda:
        pieces = []
        for i in range(8 * 3):
            parts = torch.full((GROUPS,), (i + 1) * 0.0005, dtype=torch.float16)
            words = torch.randint(256, (GROUPS * 32,), dtype=torch.uint8, generator=gen)
            pieces.extend([parts.view(torch.uint8), words])
        payload = {
            "bits": torch.full((8, 3), 2, dtype=torch.long),
            "codes": torch.cat(pieces),
            "router": router.bfloat16(),
            "shared": weights.bfloat16(),
            "signs": torch.ones(8, 2048, dtype=torch.int8),
            "down_signs": torch.ones(8, 512, dtype=torch.int8),
            **{f"book{b}": book for b, book in books().items()},
        }
        branch = SplitMoE(payload, "cuda", offload=offload)
        target = _Spy(branch.experts, offload)
    else:
        branch = SplitMoE.__new__(SplitMoE)
        branch.device = torch.device("cpu")
        branch.router = router
        n = 512 * 2048
        d, g, u, s = weights.split((n, n, n, 2048))
        branch.fixed = (d.view(2048, 512), g.view(512, 2048), u.view(512, 2048), s[None])
        target = _Spy(offload=offload)
    coeff = torch.randn(256, 9, generator=gen).mul_(0.1).to(branch.device)
    basis = torch.randn(9, 2048, generator=gen).mul_(0.1).to(branch.device)
    branch.experts = Corrected(target, coeff, basis)
    return branch


@torch.inference_mode()
def _check(model, original, x, *, exact=False):
    branch = original.branch
    spy = branch.experts.target
    reference = original(x)
    ids, scores = spy.ids.clone(), spy.scores.clone()
    actual = model.text.layers[0].mlp(x)
    assert actual.shape == x.shape and actual.dtype == x.dtype
    assert torch.equal(ids, spy.ids) and torch.equal(scores, spy.scores)
    if exact:
        assert torch.equal(actual, reference)
    elif x.dtype == torch.float32:
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
    else:
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=torch.finfo(x.dtype).eps)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_exact_route_slots_and_scores_with_ties_and_no_prefill_change(dtype):
    branch = _branch()
    model = _model(branch, _branch(offload=True))
    old = model.text.layers[0].mlp
    assert speed.install(model) == {"installed": 2, "resident": 1, "offloaded": 1}
    fused = model.text.layers[0].mlp
    assert fused.projection.data_ptr() == branch.fixed[1].data_ptr()
    x = torch.randn(1, 5, 2048).to(dtype)
    _check(model, old, x, exact=True)
    _check(model, old, x[:, :1])
    branch.router.zero_()
    _check(model, old, x[:, 2:3])
    with pytest.raises(TypeError, match="unwrapped"):
        speed.install(model)


def test_invalid_factors_or_nonadjacent_weights_rejected_before_replacement():
    model = _model(_branch(), _branch())
    first, second = model.text.layers
    original = first.mlp
    bad = second.mlp.branch
    bad.experts.basis = bad.experts.basis[:8]
    with pytest.raises(ValueError, match="layout"):
        speed.install(model)
    assert first.mlp is original
    bad.experts.basis = torch.zeros(9, 2048)
    bad.fixed = (*bad.fixed[:3], bad.fixed[-1].clone())
    with pytest.raises(ValueError, match="adjacent"):
        speed.install(model)
    assert first.mlp is original


@pytest.mark.skipif(
    not torch.cuda.is_available() or speed.triton is None or not moe_cuda._nvcc(),
    reason="needs CUDA, nvcc and Triton",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("offload", [False, True])
@torch.inference_mode()
def test_cuda_split_kernel_and_resident_graph_replay(dtype, offload):
    branch = _branch(offload=offload, cuda=True)
    model = _model(branch)
    original = model.text.layers[0].mlp
    speed.install(model)
    x = torch.randn(1, 3, 2048, device="cuda").to(dtype)
    _check(model, original, x, exact=True)
    _check(model, original, x[:, :1])
    if not offload:
        counters = graph.install(model, 1)
        for token in x.split(1, dim=1):
            expected = original(token)
            replayed = model.text.layers[0].mlp(token)
            torch.testing.assert_close(replayed, expected, atol=2e-5, rtol=1e-3)
        assert counters["captures"] == 1 and counters["replays"] == 3


@torch.inference_mode()
def test_exact_projection_matches_independent_reference_and_reuses_storage():
    model = _model(_branch(), _branch(offload=True))
    original = model.text.layers[0].mlp
    gen = torch.Generator(device="cpu").manual_seed(614)
    inputs = [
        torch.randn(1, n, 2048, generator=gen).to(dtype)
        for dtype in (torch.float32, torch.float16, torch.bfloat16)
        for n in (1, 1, 4)
    ]
    expected = [original(x) for x in inputs]
    counts = speed.install_exact(model)
    assert counts["installed"] == counts["router_gate_up"] + counts["gate_up"]
    assert counts["installed"] + counts["unchanged"] == 2
    assert counts["resident"] == counts["offloaded"]
    module = model.text.layers[0].mlp
    if counts["router_gate_up"]:
        branch = module.branch
        assert module.projection.shape == (1280, 2048)
        assert module.projection.data_ptr() == branch.router.data_ptr()
        assert all(
            w.untyped_storage().data_ptr() == module.projection.data_ptr() for w in branch.fixed
        )
    for x, reference in zip(inputs, expected, strict=True):
        assert torch.equal(module(x).view(torch.uint8), reference.view(torch.uint8))
        _check(model, original, x, exact=True)
    original.branch.router.zero_()
    _check(model, original, inputs[0], exact=True)


def test_exact_projection_rejects_one_bit_and_falls_back_per_layer(monkeypatch):
    model = _model(_branch(), _branch())
    old = [layer.mlp for layer in model.text.layers]
    # An exact check must reject a single-bit error even in one projection.
    probe = torch.eye(2)
    merged = probe.clone()
    merged.view(torch.int32)[0, 0] += 1
    assert not speed._matches(probe, probe.chunk(2), merged)
    choices = iter([False, True, False, False])
    monkeypatch.setattr(speed, "_matches", lambda *_: next(choices))
    counts = speed.install_exact(model)
    assert counts["gate_up"] == 1 and counts["unchanged"] == 1
    assert model.text.layers[1].mlp is old[1]
    assert model.text.layers[0].mlp.projection.data_ptr() == old[0].branch.fixed[1].data_ptr()
    _check(model, old[0], torch.randn(1, 1, 2048), exact=True)
    with pytest.raises(TypeError, match="unwrapped"):
        speed.install_exact(model)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not moe_cuda._nvcc(), reason="needs CUDA and nvcc"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@torch.inference_mode()
def test_cuda_exact_projection_and_graph(dtype):
    model = _model(_branch(cuda=True))
    original = model.text.layers[0].mlp
    x = torch.randn(1, 4, 2048, device="cuda").to(dtype)
    expected = [original(token) for token in x.split(1, dim=1)]
    counts = speed.install_exact(model)
    assert counts["installed"] + counts["unchanged"] == 1
    _check(model, original, x, exact=True)
    _check(model, original, x[:, :1], exact=True)
    replay = graph.install(model, 1)
    for token, reference in zip(x.split(1, dim=1), expected, strict=True):
        actual = model.text.layers[0].mlp(token)
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    assert replay["captures"] == 1 and replay["replays"] == 4


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_safe_projection_shapes_and_bitwise_output(dtype, monkeypatch):
    model = _model(_branch(), _branch(offload=True))
    original = model.text.layers[0].mlp
    counts = speed.install_safe(model)
    assert counts == {"installed": 2, "resident": 1, "offloaded": 1}
    wrapper = model.text.layers[0].mlp
    assert wrapper.original is original
    x = torch.randn(1, 3, 2048).to(dtype)
    _check(model, original, x, exact=True)
    _check(model, original, x[:, :1], exact=True)
    original.branch.router.zero_()
    calls = []
    linear = speed.F.linear

    def trace(rows, weight):
        calls.append(tuple(weight.shape))
        return linear(rows, weight)

    expected = original(x[:, 1:2])
    monkeypatch.setattr(speed.F, "linear", trace)
    actual = wrapper(x[:, 1:2])
    assert calls == [(256, 2048), (512, 2048), (512, 2048), (1, 2048), (2048, 512)]
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available() or speed.triton is None, reason="needs CUDA and Triton"
)
@torch.inference_mode()
def test_cuda_safe_clamping_products_and_uncontracted_sum():
    gate, up = torch.randn(2, 512, device="cuda")
    ids = torch.tensor([[-1, 0, 4, 2, 4, 17, 255, 256]], device="cuda")
    scores = torch.randn(1, 8, device="cuda")
    coeff = torch.randn(256, 9, device="cuda")
    middle = torch.empty_like(gate)
    products = torch.empty(1, 8, 9, device="cuda")
    speed._safe_products[(1,)](
        gate, up, ids, scores, coeff, middle, products, num_warps=2, enable_fp_fusion=False
    )
    assert torch.equal(middle, gate * up)
    assert torch.equal(products, coeff[ids.clamp(0, 255)] * scores.unsqueeze(-1))
    # A contracted multiply-add gives -2^-46 instead of the expected rounded zero.
    routed = torch.full((1, 2048), -1.0, device="cuda")
    correction = torch.zeros_like(routed)
    switch = routed.new_full((1,), 0.5 + 2**-24)
    down = torch.full_like(routed, 2 - 2**-22)
    output = torch.empty_like(routed)
    speed._safe_sum[(16,)](
        routed, correction, switch, down, output, num_warps=1, enable_fp_fusion=False
    )
    assert torch.equal(output.view(torch.int32), correction.view(torch.int32))


@pytest.mark.skipif(
    not torch.cuda.is_available() or speed.triton is None or not moe_cuda._nvcc(),
    reason="needs CUDA, nvcc and Triton",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("offload", [False, True])
@torch.inference_mode()
def test_cuda_safe_dispatch_and_bitwise_replay(dtype, offload):
    model = _model(_branch(offload=offload, cuda=True))
    old = model.text.layers[0].mlp
    speed.install_safe(model)
    x = torch.randn(1, 3, 2048, device="cuda").to(dtype)
    _check(model, old, x, exact=True)
    _check(model, old, x[:, :1], exact=True)
    if not offload:
        graph.install(model, 1)
    for token in x.split(1, dim=1):
        expected = old(token)
        result = model.text.layers[0].mlp(token)
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
