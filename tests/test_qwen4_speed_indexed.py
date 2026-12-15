"""Short-context indexed projection replay and the transition to normal top-k."""

import copy

import pytest
import torch

from scripts import qwen4_speed_indexed as indexed

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

from test_qwen4_speed_blocks import _cache_equal, _forward, _model


class _CPU:
    def __init__(self, attn):
        self.attn = attn

    def replay(self, args):
        return indexed._project(self.attn, *args)


def _verify_cache(a, b):
    _cache_equal(a, b)
    left, right = a.layers[-1], b.layers[-1]
    for key in ("compression_tails", "compressed_states"):
        l, r = getattr(left, key), getattr(right, key)
        assert l.keys() == r.keys()
        assert all(torch.equal(l[name], r[name]) for name in l)


@torch.inference_mode()
def _compare(device, dtype):
    eager = _model(device, dtype)
    candidate = copy.deepcopy(eager)
    counts = indexed.install(candidate)
    with pytest.raises(ValueError):
        indexed.install(candidate)
    pairs = []
    for prompt in ([3, 7, 8], [11, 12, 13, 14]):
        ids = torch.tensor([prompt], device=device)
        left, a = _forward(eager, ids)
        right, b = _forward(candidate, ids)
        assert torch.equal(left, right)
        _verify_cache(a, b)
        pairs.append((a, b))
    # Stop using the graph after token 8. Later top-k needs the groups
    # completed during replay, including the tail from a different request.
    for step in range(10):
        for row, (a, b) in enumerate(pairs):
            token = torch.tensor([[2 + step + row]], device=device)
            left, a = _forward(eager, token, a)
            right, b = _forward(candidate, token, b)
            assert torch.equal(left, right)
            _verify_cache(a, b)
    assert counts == {"installed": 1, "captures": 1, "replays": 9, "prefill": 2, "fallbacks": 11}


def test_one_token_exact_to_and_past_budget(monkeypatch):
    monkeypatch.setattr(
        indexed._Indexed,
        "_eligible",
        lambda self, x, cache, mask: indexed._within_budget(self.attn, x, cache, mask),
    )
    monkeypatch.setattr(indexed._Indexed, "_compatible", lambda *_: True)
    monkeypatch.setattr(indexed, "_capture", lambda attn, args: _CPU(attn))
    _compare("cpu", torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_live_indexed_graph(dtype):
    _compare("cuda", dtype)
