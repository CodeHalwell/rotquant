"""CPU staging ABI and CUDA equivalence for offloaded Qwen4 experts."""

import pytest
import test_moe_cuda as fixtures
import torch

from rotquant import moe_cuda, moe_offload
from rotquant.quantize import QuantizedWeight

packed = fixtures.packed


@pytest.mark.parametrize("ids", [[8, 1, 6, 2, 0, 7, 5, 3], [0, 0, 8, 1, 7, 8, 2, 2]])
def test_selected_slots_equal_fresh_pack(packed, ids, monkeypatch):
    monkeypatch.setattr(QuantizedWeight, "dequantize", lambda _: pytest.fail("dense unpack"))
    bank = moe_offload._HostBank(packed.experts)
    original = bank.descriptors.clone()
    assert bank.nbytes == bank.data.nbytes + bank.descriptors.nbytes
    assert bank.descriptors.device.type == bank.data.device.type == "cpu"
    data, desc = bank.select(ids)
    expected, layout = moe_cuda._pack([packed.experts[i] for i in ids])
    assert torch.equal(data, expected)
    assert torch.equal(desc, layout)
    assert torch.equal(bank.descriptors, original)
    assert desc.shape == (16, 8)
    assert data.untyped_storage().nbytes() == expected.nbytes < bank.data.nbytes
    assert desc.untyped_storage().nbytes() == layout.nbytes


def test_reject_invalid_inputs_before_transfer(packed):
    bank = moe_offload._HostBank(packed.experts)
    for ids in ([-1] * 8, [9] * 8, [2**32] * 8, [0] * 7):
        with pytest.raises(IndexError, match="IDs"):
            bank.select(ids)
    with pytest.raises(ValueError, match="packed Qwen4"):
        moe_offload._HostBank([packed.experts[0][::-1], *packed.experts[1:]])
    source = fixtures._branch(packed)
    with pytest.raises(RuntimeError, match="CUDA"):
        moe_offload.OffloadedMoE(source, device="cpu")
    source.router[0, 7] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        moe_offload.OffloadedMoE(source)


@fixtures.requires_cuda
@torch.inference_mode()
def test_cuda_offloaded_matches_resident_and_observes_original_ids(packed, monkeypatch):
    monkeypatch.setattr(QuantizedWeight, "dequantize", lambda _: pytest.fail("dense unpack"))
    source = fixtures._branch(packed)
    resident = moe_cuda.FusedMoE(source)
    branch = moe_offload.OffloadedMoE(source)
    assert branch.experts.nbytes == 0
    assert branch.host_nbytes == resident.experts.nbytes
    assert branch.nbytes == 4 * (source.router.numel() + source.shared.numel())
    assert branch.nbytes + branch.host_nbytes == resident.nbytes

    staged = []
    original = moe_offload._StagedExperts.__call__

    def observe(self, x, ids, scores):
        staged.append((self.nbytes, ids.clone()))
        return original(self, x, ids, scores)

    monkeypatch.setattr(moe_offload._StagedExperts, "__call__", observe)
    x = torch.randn(3, 2048, device="cuda")
    ids = torch.tensor([[8, 1, 6, 2, 0, 7, 5, 3]], device="cuda")
    scores = torch.randn(1, 8, device="cuda").softmax(-1)
    with torch.autocast("cuda"):
        for value in (x[:1], x[0], x[None]):
            assert torch.equal(branch(value), resident(value))
    assert staged[0][0] < branch.host_nbytes
    assert staged[2][0] == branch.host_nbytes
    assert torch.equal(staged[2][1], moe_cuda.route(x, branch.router)[0])
    expected = resident.experts(x[:1], ids, scores)
    actual = branch.experts(x[:1], ids, scores)
    assert torch.equal(actual, expected)
    assert torch.equal(staged[-1][1], torch.arange(8, device="cuda")[None])
    assert ids[0, 0].item() == 8
    assert staged[-1][0] == sum(
        t.nbytes for t in moe_cuda._pack([source.experts[i] for i in ids[0].tolist()])
    )
    for invalid in (-1, 9, 2**32):
        bad = ids.clone()
        bad[0, 1] = invalid
        assert branch.experts(x[:1], bad, scores).isnan().all()
