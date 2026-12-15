"""Qwen4 BF16/FP16 expert reference, dispatch order and transfer bounds."""

import pytest
import torch
import torch.nn.functional as F

from scripts import qwen4_half_experts as half


def _source(count=11):
    g = torch.Generator().manual_seed(4851)
    d, h = half._WIDTH, half._INNER

    def weight(*shape):
        return (torch.randn(shape, generator=g) / shape[-1] ** 0.5).bfloat16()

    return {
        "gate.weight": weight(count, d),
        "experts.gate_up_proj": weight(count, h * 2, d),
        "experts.down_proj": weight(count, d, h),
        "shared_expert.down_proj.weight": weight(d, h),
        "shared_expert.gate_proj.weight": weight(h, d),
        "shared_expert.up_proj.weight": weight(h, d),
        "shared_expert_gate.weight": weight(1, d),
    }


@pytest.fixture
def source(monkeypatch):
    monkeypatch.setattr(half, "_WIDTH", 128)
    monkeypatch.setattr(half, "_INNER", 32)
    monkeypatch.setattr(half, "_TILE", 5)
    return _source()


def _reference(mlp, x):
    rows = x.reshape(-1, half._WIDTH)
    weights = {k: v.to(x) for k, v in mlp.items()}
    logits = F.linear(rows, weights["gate.weight"])
    s, ids = logits.float().softmax(-1).topk(8, dim=-1)
    scores = s / s.sum(-1, keepdim=True)
    experts = []
    for gate_up, down in zip(
        weights["experts.gate_up_proj"], weights["experts.down_proj"], strict=True
    ):
        gate, up = F.linear(rows, gate_up).chunk(2, -1)
        experts.append(F.linear(F.silu(gate) * up, down))
    all_outputs = torch.stack(experts, 1)
    selected = all_outputs[torch.arange(len(rows), device=x.device)[:, None], ids]
    routed = (selected * scores.to(x.dtype).unsqueeze(-1)).sum(1)
    gate = F.silu(F.linear(rows, weights["shared_expert.gate_proj.weight"]))
    up = F.linear(rows, weights["shared_expert.up_proj.weight"])
    shared = F.linear(gate * up, weights["shared_expert.down_proj.weight"])
    switch = F.linear(rows, weights["shared_expert_gate.weight"]).sigmoid()
    return (routed + shared * switch).reshape_as(x), ids, scores


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_native_gate_and_shared_with_sparse_routing_and_capture(source, dtype):
    module = half.HalfMoE(source, "cpu", dtype)
    calls = []
    experts = module.experts

    def capture(x, ids, scores):
        calls.append((ids, scores))
        return experts(x, ids, scores)

    module.experts = capture
    rows = torch.randn(2, 6, 256, generator=torch.Generator().manual_seed(943)).to(dtype)[..., ::2]
    for x in (rows, rows[0, 0]):
        expected, ids, scores = _reference(source, x)
        actual = module(x)
        assert actual.dtype == dtype and actual.shape == x.shape
        assert torch.equal(calls[-1][0], ids)
        assert torch.equal(calls[-1][1], scores)
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_staging_preserves_mapped_bf16_and_bounds_selected_experts(source, dtype, monkeypatch):
    module = half.HalfMoE(source, "cpu", dtype, offload=True)
    resident = half.HalfMoE(source, "cpu", dtype)
    assert module.experts.gate_up.data_ptr() == source["experts.gate_up_proj"].data_ptr()
    assert module.experts.down.data_ptr() == source["experts.down_proj"].data_ptr()
    assert module.host_nbytes == resident.experts.nbytes
    assert (
        module.host_nbytes + module.nbytes
        == resident.nbytes
        == sum(v.nbytes for v in source.values())
    )
    x = torch.randn(5, 128, generator=torch.Generator().manual_seed(982)).to(dtype)
    ids = (torch.arange(40) % 11).view(5, 8)
    ids[1] = 3
    scores = torch.arange(1, 9).expand(5, -1) / 36
    expected = resident.experts(x, ids, scores)
    selected = half._selected
    gathered = []

    def observe(x, weight, index):
        assert len(index) <= 8
        if weight is module.experts.gate_up:
            gathered.extend(index.tolist())
        return selected(x, weight, index)

    monkeypatch.setattr(half, "_selected", observe)
    actual = module.experts(x, ids, scores)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
    assert sorted(gathered) == list(range(11))
    gathered.clear()
    torch.testing.assert_close(module.experts(x[:1], ids[:1], scores[:1]), expected[:1])
    assert gathered == ids[0].tolist()


def test_grouped_projection_restores_slots_with_empty_experts(source, monkeypatch):
    def grouped_mm(x, weights, *, offs):
        assert offs.dtype == torch.int32 and offs[-1] == len(x)
        chunks = x.split(offs.diff(prepend=offs.new_zeros(1)).tolist())
        return torch.cat([a @ b for a, b in zip(chunks, weights, strict=True)])

    monkeypatch.setattr(F, "grouped_mm", grouped_mm, raising=False)
    module = half.HalfMoE(source, "cpu")
    x = torch.randn(5, 128, generator=torch.Generator().manual_seed(12)).bfloat16()
    ids = (torch.arange(40).reshape(5, 8) % 4) * 2
    scores = torch.arange(1, 9).expand(5, -1) / 36
    expected = module.experts(x, ids, scores)
    module.experts.grouped = True
    torch.testing.assert_close(module.experts(x, ids, scores), expected, atol=0.01, rtol=0.01)


def test_invalid_inputs_and_source(source):
    with pytest.raises(ValueError, match="BF16 or FP16"):
        half.HalfMoE(source, "cpu", torch.float32)
    with pytest.raises(ValueError, match="gate_up_proj"):
        half.HalfMoE({**source, "experts.gate_up_proj": torch.ones(1)}, "cpu")
    branch = half.HalfMoE(source, "cpu")
    for x in (torch.randn(2, 128), torch.empty(0, 128).bfloat16(), torch.ones(1, 127).bfloat16()):
        with pytest.raises(ValueError, match="input"):
            branch(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_full_width_native_grouped_and_offloaded(dtype):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Native BF16 requires SM80+")
    state = _source()
    resident = half.HalfMoE(state, "cuda", dtype)
    staged = half.HalfMoE(state, "cuda", dtype, offload=True)
    x = torch.randn(1, 6, 2048, generator=torch.Generator().manual_seed(991)).to("cuda", dtype)
    for value in (x, x[:, :1]):
        expected, _, _ = _reference(state, value)
        for branch in (resident, staged):
            actual = branch(value)
            relative = (actual.float() - expected.float()).norm() / expected.float().norm()
            assert relative < (0.01 if dtype == torch.bfloat16 else 0.002)
