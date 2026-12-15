"""Bitwise verification, lifetime and selected-row checks for mapped embeddings."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import qwen4_speed_embedding as embedding
from scripts.qwen4_full_context import _TextLM


class _Text(nn.Module):
    def __init__(self, device, rows):
        super().__init__()
        self.embed_tokens = nn.Embedding(rows, 2048, device=device, dtype=torch.bfloat16)

    def forward(self, inputs_embeds, ple_input_ids, cache, **kwargs):
        assert inputs_embeds.device == ple_input_ids.device == self.embed_tokens.weight.device
        return SimpleNamespace(last_hidden_state=inputs_embeds, cache=cache)


def _model(device="cpu", rows=17):
    return _TextLM(_Text(device, rows), nn.Linear(2048, 8, device=device, bias=False)).eval()


def _bits(x):
    return x.view(torch.int16)


def test_rejects_training_modified_and_tied_input():
    model = _model()
    original = model.text.embed_tokens
    with pytest.raises(ValueError, match="evaluation"):
        embedding._validate(model.train(), original)
    model.eval()
    original.max_norm = 2
    with pytest.raises(ValueError, match="frozen"):
        embedding._validate(model, original)
    original.max_norm = None
    model.lm_head.weight = original.weight
    with pytest.raises(ValueError, match="untied"):
        embedding._validate(model, original)


def _mock_mapping(monkeypatch, calls, corrupt):
    monkeypatch.setattr(embedding, "_validate", lambda *args: None)
    monkeypatch.setattr(embedding, "_CHUNK", 6)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append("sync"))
    monkeypatch.setattr(embedding, "_address", lambda host: host.data_ptr())

    def pin(host, stack):
        calls.append("pin")
        stack.callback(calls.append, "unpin")

        def gather(ids, address, rows):
            assert rows == len(host) and address.item() == host.data_ptr()
            calls.append(ids.tolist())
            values = host[ids]
            if corrupt and int(ids[-1]) == rows - 1:
                # A single signed-zero bit in the final short chunk must fail.
                _bits(values)[-1, -1] = -32768
            return values

        monkeypatch.setattr(embedding, "_gather", gather)
        return host.nbytes

    monkeypatch.setattr(embedding, "_pin", pin)


@torch.inference_mode()
@pytest.mark.parametrize("failure", ("none", "verify", "decode"))
def test_whole_table_verified_before_swap_and_restored_on_failure(monkeypatch, failure):
    model = _model()
    module = model.text.embed_tokens
    weight = module.weight
    weight[-1, -1] = 0.0
    before = weight.clone()
    calls = []
    _mock_mapping(monkeypatch, calls, failure == "verify")
    match = "verification" if failure == "verify" else "decode"
    check = nullcontext() if failure == "none" else pytest.raises(RuntimeError, match=match)
    with check, embedding.hosted(model) as stats:
        assert failure != "verify"
        lookup = model.text.embed_tokens
        assert lookup.weight.numel() == 0 and lookup is not module
        assert stats["verified_rows"] == 17 and stats["verified_bytes"] == weight.nbytes
        assert stats["calls"] == stats["requested_rows"] == 0
        ids = torch.tensor([0, 16, 16, 2])
        assert torch.equal(_bits(lookup(ids)), _bits(before[ids]))
        assert stats["requested_rows"] == 4 and stats["calls"] == 1
        json.dumps(stats)
        if failure == "decode":
            raise RuntimeError("decode")
    assert calls[:4] == ["pin", list(range(6)), list(range(6, 12)), list(range(12, 17))]
    assert calls[-2:] == ["sync", "unpin"]
    assert model.text.embed_tokens is module and module.weight is weight
    assert torch.equal(_bits(weight), _bits(before))
    if failure != "verify":
        with pytest.raises(RuntimeError, match="no longer registered"):
            lookup(torch.tensor([1]))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda or embedding.triton is None,
    reason="Requires NVIDIA CUDA and Triton",
)
@torch.inference_mode()
def test_cuda_host_read_all_patterns_validates_ids_and_restores_after_error():
    model = _model("cuda", rows=4097)
    module = model.text.embed_tokens
    weight = module.weight
    _bits(weight)[:32].copy_(torch.arange(65536, device="cuda").short().view(32, -1))
    original = weight.cpu()
    probe = torch.tensor([[47, 88, 4096]])
    expected, _ = model(probe)
    with pytest.raises(RuntimeError, match="deliberate"), embedding.hosted(model) as stats:
        lookup = model.text.embed_tokens
        assert weight.device.type == "cpu" and lookup.weight.is_cuda
        assert stats["verified_bytes"] == original.nbytes and stats["device_bytes"] == 8
        assert stats["released_device_bytes"] > original.nbytes * 0.9
        actual, _ = model(probe)
        assert torch.equal(expected, actual)
        ids = torch.tensor([[0, 4096, 7], [4, 4096, 31]], device="cuda").T
        for indices in (ids, ids.int(), ids[1, 0], ids[:0]):
            assert torch.equal(_bits(lookup(indices)).cpu(), _bits(original[indices.cpu()]))
        for bad in (-1, 4097, 2**63 - 1, -(2**63)):
            with pytest.raises(IndexError, match="vocabulary"):
                lookup(torch.tensor([0, bad, 1], device="cuda"))
        assert torch.equal(_bits(lookup(ids)).cpu(), _bits(original[ids.cpu()]))
        raise RuntimeError("deliberate")
    assert model.text.embed_tokens is module and module.weight is weight and weight.is_cuda
    assert torch.equal(_bits(weight).cpu(), _bits(original))
