"""Single-step expert residency, independent mutable caches and parity gates."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from scripts import qwen4_speed_replay as replay


class _Weights:
    def __init__(self, shape):
        self.weights = torch.randn(shape)
        self.selections = []

    def index_select(self, dim, ids):
        self.selections.append(ids)
        return self.weights.index_select(dim, ids)


def _gemv(x, weights, slots, shared_input):
    rows = x.expand(8, -1) if shared_input else x
    return torch.bmm(weights[slots], rows.unsqueeze(-1)).squeeze(-1)


def _forward(branch, ids, cache=None, *, use_cache):
    utils = pytest.importorskip("transformers.cache_utils")
    assert use_cache
    if cache is None:
        cache = utils.DynamicCache()
        cache.layers = [utils.LinearAttentionLayer(), utils.DynamicLayer()]
    else:
        selected = (ids + torch.arange(8)[None]) % 16
        scores = torch.full((1, 8), 0.125)
        projected = branch.experts(torch.ones(1, 3), selected, scores)
        assert projected.isfinite().all()
    # Both recurrent storage and dynamically growing KV must be independent
    # for both trials. Use an actual Transformers cache with tiny CPU states.
    linear, attention = cache.layers
    linear.update_conv_state(ids[None], conv_kernel_size=2)
    linear.update_recurrent_state(ids[-1:].float())
    keys = ids[None, None, :, None]
    attention.update(keys, keys)
    return torch.nn.functional.one_hot((ids + 1) % 16, 16).float(), cache


def _check(cache, consumed):
    linear, attention = cache.layers
    assert int(cache.get_seq_length()) == len(consumed)
    assert torch.equal(attention.keys.flatten(), consumed)
    assert torch.equal(linear.conv_states[0].flatten(), consumed[-2:])
    assert torch.equal(linear.recurrent_states[0], consumed[-1:].float())
    return {"length": len(consumed)}


def test_profile_reuses_only_the_current_eight_slots_and_clones_dynamic_cache(monkeypatch):
    source = SimpleNamespace(gate_up=_Weights((16, 4, 3)), down=_Weights((16, 3, 2)))
    branch = SimpleNamespace(router=None, experts=source)
    monkeypatch.setattr(replay, "_sources", lambda *args: [branch])
    monkeypatch.setattr(replay, "_warmup", lambda *args: None)
    monkeypatch.setattr(replay.half, "_WIDTH", 3)
    monkeypatch.setattr(replay.half, "_gemv", _gemv)
    monkeypatch.setattr(replay.metrics, "_forward", _forward)
    monkeypatch.setattr(replay.metrics, "_check_cache", _check)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    report = replay.profile(branch, torch.tensor([0, 1]), steps=3)
    json.dumps(report, allow_nan=False)
    assert report["prefill_cache"] == {"length": 2}
    assert report["cache"] == {"length": 5}
    assert report["generated_ids"] == [2, 3, 4]
    assert report["staged"]["seconds"] > 0 and report["warm_replay"]["seconds"] > 0
    assert all(row["warm_replay"]["bitwise_equal"] for row in report["steps"])
    assert all(row["staged_expert_bytes"] == 8 * (4 * 3 + 3 * 2) * 4 for row in report["steps"])
    assert branch.experts is source
    for weights in (source.gate_up, source.down):
        assert len(weights.selections) == 3
        assert [int(ids[0]) for ids in weights.selections] == [2, 3, 4]


def _trial():
    return replay._Trial(0.1, torch.tensor([1]), torch.ones(5), None, torch.zeros(40, 8))


def test_invalid_routes_never_produce_a_replay_speed_and_restore_branches():
    branch = SimpleNamespace(experts=object())
    original = branch.experts
    a, b = _trial(), _trial()
    b.ids[19, 5] = 3
    assert replay._compare(a, b, strict=False) == {"valid": False, "first_route_mismatch": 19}
    with pytest.raises(RuntimeError, match="layer 19"), replay._selected([branch], None):
        replay._compare(a, b, strict=True)
    assert branch.experts is original


def test_compare_validates_input_output_and_finiteness():
    a, b = _trial(), _trial()
    b.token.add_(1)
    with pytest.raises(RuntimeError, match="different token"):
        replay._compare(a, b, strict=True)
    b.token.copy_(a.token)
    b.logits[2] += 0.1
    with pytest.raises(RuntimeError, match="changed logits"):
        replay._compare(a, b, strict=True)
    assert not replay._compare(a, b, strict=False)["greedy_equal"]
    b.logits[0] = torch.inf
    with pytest.raises(RuntimeError, match="Non-finite"):
        replay._compare(a, b, strict=True)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda or replay.half.triton is None,
    reason="NVIDIA CUDA and Triton",
)
@torch.inference_mode()
def test_staged_and_warm_match_resident_triton():
    source = SimpleNamespace(
        gate_up=torch.randn(12, 1024, 2048, dtype=torch.bfloat16).mul_(0.01),
        down=torch.randn(12, 2048, 512, dtype=torch.bfloat16).mul_(0.01),
    )
    x = torch.randn(1, 2048, device="cuda", dtype=torch.float16)
    ids = torch.tensor([[3, 0, 11, 7, 10, 4, 6, 9]], device="cuda")
    scores = torch.randn_like(ids, dtype=torch.float32).softmax(-1)
    resident = replay.half._HalfExperts.__new__(replay.half._HalfExperts)
    resident.gemv = True
    resident.gate_up, resident.down = source.gate_up.to(x), source.down.to(x)
    expected = resident(x, ids, scores)
    bank = replay._Selected(source, torch.arange(8, device=x.device))
    assert torch.equal(bank(x, ids, scores), expected)
    assert bank.selected_bytes == 8 * 3 * 2048 * 512 * 2
    bank.ids = None
    bank.source = None
    assert torch.equal(bank(x, ids, scores), expected)
