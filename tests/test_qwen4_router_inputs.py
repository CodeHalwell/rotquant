"""Range mapping and activation capture without model downloads."""

from types import SimpleNamespace

import pytest
import torch

from scripts import qwen4_router_inputs as inputs


def test_layer_zero_selects_only_prefix_and_distinct_rows(monkeypatch):
    tensor = {"shard": "part", "start": 100, "stop": 200, "dtype": "BF16", "shape": [50]}
    tensors = {
        inputs.EMBED: dict(tensor, shape=[248320, 2048]),
        inputs.BLOCK + "mlp.gate.weight": tensor,
        inputs.BLOCK + "mlp_hyper_connection.hc_norm.weight": tensor,
        inputs.BLOCK + "linear_attn.A_log": tensor,
        inputs.BLOCK.replace(".0.", ".1.") + "linear_attn.A_log": tensor,
    }
    monkeypatch.setattr(inputs, "_sources", lambda *args, **kwargs: ({}, {}))
    monkeypatch.setattr(inputs, "_inventory", lambda *args: (tensors, {}))
    spans = list(inputs._spans(None, [5, 3, 5]))
    assert spans[:2] == [(i, "part", 100 + 4096 * i, 4096, (2048,)) for i in (3, 5)]
    assert [v[0] for v in spans[2:]] == ["mlp_hyper_connection.hc_norm.weight", "linear_attn.A_log"]
    with pytest.raises(ValueError, match="rows"):
        list(inputs._spans(None, [248320]))


def test_prefix_collects_pre_router_inputs_in_prompt_order():
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Identity()
    layer.forward = lambda x, **kw: layer.mlp(x[..., :2].cumsum(1)) + 100
    rows = {1: torch.tensor([1, 2]), 2: torch.tensor([4, 5])}
    result = inputs._collect(layer, rows, [[1, 2], [1]], 4)
    assert result.dtype == torch.float32
    assert result.tolist() == [[1, 2], [5, 7], [1, 2]]
    assert not layer.mlp._forward_pre_hooks


def test_server_ignoring_range_rejected_before_body_read(monkeypatch):
    from contextlib import nullcontext

    response = SimpleNamespace(status=200, headers={})
    monkeypatch.setattr(inputs, "urlopen", lambda *a, **kw: nullcontext(response))
    with pytest.raises(ValueError, match="requested range"):
        inputs._get("https://example.com/test", 1, 4)
