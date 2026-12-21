"""Batched teacher parity on recurrent, sparse PLE and indexed attention layers."""

import pytest
import torch

pytest.importorskip("safetensors")
qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
from test_qwen4_layer_context import CONFIG

from scripts import optimise_qwen4_prefix as reference
from scripts import qwen4_batched as batched
from scripts.qwen4_layer_context import make_layer, ple_rows
from scripts.qwen4_layer_pack import SHARED

CONFIG8 = {**CONFIG, "num_experts": 12, "num_experts_per_tok": 8}


@pytest.fixture(scope="module")
def example():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(313)
        config = qwen.Qwen4MoeTextConfig(**CONFIG8, attn_implementation="eager")
        model = qwen.Qwen4MoeTextModel(config).eval()
        model.layers.bfloat16().float()
        docs = list(torch.randint(0, config.vocab_size, (3, 128)).unbind(0))
        states = list(torch.randn(3, 128, config.hidden_size * config.hc_count).unbind(0))
        return model, docs, states


def _weights(model, docs, index):
    state = {}
    mlp = {}
    for name, v in model.layers[index].state_dict().items():
        if name.startswith("mlp."):
            mlp[name[4:]] = v.bfloat16()
        else:
            state[name] = v.bfloat16() if v.is_floating_point() else v
    if index == 1:
        rows = ple_rows(CONFIG8, index, state, docs)
        table = state.pop("ple.ple_embedding.ngram_embedding.weight")
        state.update(ple_row_ids=rows, ple_row_weights=table[rows])
    return state, mlp


@pytest.mark.parametrize("index", [0, 1, 3])
@torch.inference_mode()
def test_batched_matches_individual_replay_and_routes(example, index):
    model, docs, hidden = example
    state, mlp = _weights(model, docs, index)
    old = make_layer(CONFIG8, index, state, "cpu")
    layer = batched.make_layer(CONFIG8, index, state, "cpu")
    router = mlp["gate.weight"].float()
    fixed = [mlp[name].float() for name in SHARED]
    experts = batched._DeviceOriginal(mlp, torch.device("cpu"))
    expected, (_, routes, _, _) = reference.advance(old, docs, hidden, router, fixed, experts)
    found, ids = batched.advance(layer, mlp, docs, hidden, batch_size=2)
    assert len(found) == len(docs) and all(x.dtype == torch.float32 for x in found)
    assert ids.shape == (3, 128, 8) and ids.device.type == "cpu"
    torch.testing.assert_close(ids, routes.reshape_as(ids), rtol=0, atol=0)
    torch.testing.assert_close(torch.stack(found), torch.stack(expected), rtol=1e-5, atol=2e-6)

    # Identical documents must be independent of the adjacent document, even at
    # the left boundaries of PLE, causal convolution and recurrent state.
    alternate, other_ids = batched.advance(
        layer, mlp, [docs[2], docs[1]], [hidden[2], hidden[1]], batch_size=8
    )
    torch.testing.assert_close(alternate[1], found[1], rtol=0, atol=0)
    torch.testing.assert_close(other_ids[1], ids[1], rtol=0, atol=0)


def test_invalid_inputs_and_callback_cleanup(example):
    model, docs, hidden = example
    state, mlp = _weights(model, docs, 1)
    layer = batched.make_layer(CONFIG8, 1, state, "cpu")
    with pytest.raises(ValueError, match="batch size"):
        batched.advance(layer, mlp, docs, hidden, batch_size=0)
    with pytest.raises(ValueError, match="matching document"):
        batched.advance(layer, mlp, docs, hidden[:-1])
    with pytest.raises(ValueError, match="equal-length"):
        batched.advance(layer, mlp, [docs[0][:-1], *docs[1:]], hidden)
    stacks, tokens = torch.stack(hidden), torch.stack(docs)
    with pytest.raises(ValueError, match="flattened token"):
        layer(stacks, tokens, lambda x: x[:1])
    with pytest.raises(ValueError, match="vocabulary"):
        layer(stacks, tokens - 100, torch.neg)
    seen = []

    def transform(x):
        seen.append(x.shape)
        return -x

    assert layer(stacks, tokens, transform).shape == stacks.shape
    assert seen == [(3 * 128, 16)]


def test_linear_observer_preserves_forward_and_document_order(example):
    model, docs, hidden = example
    state, _ = _weights(model, docs, 0)
    expected = batched.make_layer(CONFIG8, 0, state, "cpu")
    seen = {}
    observed = batched.make_layer(
        CONFIG8, 0, state, "cpu", observe_linear=lambda k, v: seen.setdefault(k, v)
    )
    x, ids = torch.stack(hidden), torch.stack(docs)
    a, b = expected(x, ids, torch.neg), observed(x, ids, torch.neg)
    assert torch.equal(a, b)
    assert seen.keys() == {"in_proj_qkv", "out_proj"}
    assert seen["in_proj_qkv"].shape[:2] == ids.shape
    assert all(v.numel() == ids.numel() * v.shape[-1] for v in seen.values())
