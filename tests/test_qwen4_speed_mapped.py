"""Pinning and graph lifetime tests that do not require a CUDA device."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from scripts import qwen4_speed_blocks as blocks
from scripts import qwen4_speed_mapped as mapped
from scripts import qwen4_speed_stage as stage


def _model():
    target = object.__new__(mapped.OffloadedSplitExperts)
    data = torch.empty(4096, dtype=torch.uint8, device="cpu")
    target.bank = SimpleNamespace(data=data, nbytes=data.nbytes)
    target.device = torch.device("cuda:0")
    branch = SimpleNamespace(
        device=target.device, experts=SimpleNamespace(target=target), host_nbytes=data.nbytes
    )
    layer = SimpleNamespace(
        mlp=SimpleNamespace(branch=branch), forward=None, layer_type="linear_attention", ple=None
    )
    return SimpleNamespace(text=SimpleNamespace(layers=[layer])), branch, target


@pytest.mark.parametrize("fault", ["none", "construction", "decode"])
def test_registration_and_cleanup_synchronise_before_unpin(monkeypatch, fault):
    model, branch, original = _model()
    calls = []
    address = original.bank.data.data_ptr()
    runtime = SimpleNamespace(
        cudaHostRegister=lambda *args: calls.append(("pin", *args)),
        cudaHostUnregister=lambda p: calls.append(("unpin", p)),
    )

    def init(target):
        assert target == original
        if fault == "construction":
            raise RuntimeError("construction")
        return SimpleNamespace(nbytes=1024, scratch_nbytes=768)

    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: calls.append(("sync", d)))
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(torch.cuda, "check_error", lambda code: None)
    monkeypatch.setattr(stage, "Stage", init)
    check = nullcontext() if fault == "none" else pytest.raises(RuntimeError, match=fault)
    with check, mapped.active(model, 0, "mapped") as info:
        assert info["host_mapped_bytes"] == info["newly_registered_bytes"] == 4096
        assert info["device_bytes"] == 1024 and info["device_scratch_bytes"] == 768
        assert branch.experts.target.bank is original.bank
        assert blocks.install(model, 0, partial=True)["partial"] == 0
        if fault == "decode":
            raise RuntimeError("decode")
    assert branch.experts.target is original
    assert getattr(model.text.layers[0], "forward", None) is None
    assert calls == [("pin", address, 4096, 2), ("sync", original.device), ("unpin", address)]


def test_no_registration_for_normal_or_fully_resident_modes():
    model, branch, original = _model()
    with mapped.active(model, 0, "combined") as info:
        assert info is None and not mapped.permits_capture(branch)
        assert blocks.install(model, 0, partial=True)["partial"] == 1
    with pytest.raises(ValueError, match="offloaded"), mapped.active(model, 1, "mapped_combined"):
        pytest.fail("Expected no mapped run")
    assert branch.experts.target is original
