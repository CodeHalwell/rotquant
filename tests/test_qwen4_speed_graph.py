"""Check graph eligibility, replay safety and real split-kernel route changes."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import qwen4_speed_graph as speed


class _Adapter(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.branch = branch

    def forward(self, x):
        return self.branch(x.float()).to(x.dtype)


def _model(*branches):
    layers = [SimpleNamespace(mlp=_Adapter(branch).eval()) for branch in branches]
    return SimpleNamespace(text=SimpleNamespace(layers=layers))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.no_grad()
def test_only_resident_prefix_is_wrapped_and_cpu_prefill_stays_eager(dtype):
    model = _model(torch.sin, torch.cos)
    first, second = model.text.layers
    untouched = second.mlp
    counts = speed.install(model, 1)
    assert second.mlp is untouched and not first.mlp.training
    for length in (1, 8):
        x = torch.randn(1, length, 2048).to(dtype)
        assert torch.equal(first.mlp(x), x.float().sin().to(dtype))
    assert counts == {"installed": 1, "captures": 0, "replays": 0, "prefill": 1, "fallbacks": 1}
    with pytest.raises(TypeError, match="unwrapped"):
        speed.install(model, 2)


def test_invalid_prefix_and_host_weights_rejected_before_any_changes():
    model = _model(torch.sin, SimpleNamespace(host_nbytes=128))
    original = model.text.layers[0].mlp
    for count in (-1, 3, False, 1.0):
        with pytest.raises(ValueError, match="resident count"):
            speed.install(model, count)
    with pytest.raises(ValueError, match="offloaded"):
        speed.install(model, 2)
    assert speed.install(model, 0)["installed"] == 0
    assert model.text.layers[0].mlp is original


def test_replay_refreshes_input_and_preserves_earlier_outputs(monkeypatch):
    def capture(mlp, x, streams):
        static = torch.empty_like(x)
        output = torch.empty_like(x)
        graph = SimpleNamespace(replay=lambda: output.copy_(mlp(static)))
        return graph, static, output, 1

    monkeypatch.setattr(speed._Replay, "_eligible", lambda self, x: True)
    monkeypatch.setattr(speed, "_capture", capture)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 1)
    model = _model(torch.sin)
    counts = speed.install(model, 1)
    mlp = model.text.layers[0].mlp
    x = torch.randn(1, 1, 2048)
    first = mlp(x)
    second = mlp(-x)
    assert torch.equal(first, x.sin()) and torch.equal(second, (-x).sin())
    assert first.data_ptr() != second.data_ptr()
    assert mlp(x.half()).dtype == torch.float16
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 2)
    assert torch.equal(mlp(x), first)
    assert counts == {"installed": 1, "captures": 1, "replays": 2, "prefill": 0, "fallbacks": 2}


@pytest.fixture(scope="module")
def split_branch():
    from rotquant import moe_cuda
    from scripts.qwen4_route_patch import Corrected
    from scripts.qwen4_small_fit import GROUPS, books
    from scripts.qwen4_small_runtime import SplitMoE

    if not moe_cuda._nvcc() or torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("Requires nvcc and SM75+")
    gen = torch.Generator().manual_seed(817)
    n = 16
    scales = torch.full((3 * n, GROUPS), 0.01, dtype=torch.float16)
    payload = torch.randint(256, (3 * n, 32 * GROUPS), dtype=torch.uint8, generator=gen)
    data = {
        **{f"book{b}": book for b, book in books().items()},
        "codes": torch.cat((scales.view(torch.uint8), payload), dim=1).flatten(),
        "bits": torch.full((n, 3), 2, dtype=torch.long),
        "signs": torch.ones(n, 2048, dtype=torch.int8),
        "down_signs": torch.ones(n, 512, dtype=torch.int8),
        "router": torch.randn(n, 2048, generator=gen).mul_(0.01).bfloat16(),
        "shared": torch.randn(3 * 2048 * 512 + 2048, generator=gen).mul_(0.01).bfloat16(),
    }
    branch = SplitMoE(data)
    branch.experts = Corrected(
        branch.experts,
        torch.randn(256, 9, generator=gen).cuda(),
        torch.randn(9, 2048, generator=gen).cuda(),
    )
    return branch


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_split_graph_preserves_exact_dynamic_routes_and_rank_nine(split_branch, dtype):
    model = _model(split_branch)
    eager = model.text.layers[0].mlp
    counts = speed.install(model, 1)
    mlp = model.text.layers[0].mlp
    x = torch.randn(1, 1, 2048, device="cuda").to(dtype)
    # Negating the router input selects the opposite half of the 16 experts.
    steps = (x, -x, torch.cat((x, -x), dim=1), 0.5 * x)
    expected = [eager(step) for step in steps]
    result = [mlp(step) for step in steps]
    for actual, reference in zip(result, expected, strict=True):
        assert torch.equal(actual, reference)
    assert counts == {"installed": 1, "captures": 1, "replays": 3, "prefill": 1, "fallbacks": 0}
