"""Compare sparse block replay against the full Transformers text-model forward."""

from copy import deepcopy

import pytest
import torch

from scripts.qwen4_layer_context import make_layer, ple_rows

qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

CONFIG = {
    "vocab_size": 47,
    "hidden_size": 16,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 2,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 8,
    "indexer_n_heads": 2,
    "indexer_head_dim": 8,
    "indexer_budget": 4,
    "indexer_compress_ratio": 2,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000,
        "mrope_section": [1, 1, 0],
        "partial_rotary_factor": 0.5,
    },
    "hc_count": 4,
    "hc_lowrank": 8,
    "num_experts": 3,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 8,
    "shared_expert_intermediate_size": 8,
    "output_gate_type": "sigmoid",
    "ple_layer_ids": [2],
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 97,
    "eos_token_id": 1,
}
DOCS = [[3, 4, 2, 1, 8, 3, 15, 14, 3], [2, 4, 2, 9, 3]]


@pytest.fixture(scope="module")
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        cfg = qwen.Qwen4MoeTextConfig(**CONFIG, attn_implementation="eager")
        ref = qwen.Qwen4MoeTextModel(cfg).eval()
        ref.layers.bfloat16().float()
        return ref


def _state(model, index):
    state = {
        key: value.bfloat16() if value.is_floating_point() else value
        for key, value in model.layers[index].state_dict().items()
        if not key.startswith("mlp.")
    }
    rows = ple_rows(CONFIG, index, state, DOCS)
    if index == 1:
        table = state.pop("ple.ple_embedding.ngram_embedding.weight")
        assert 0 < len(rows) < len(table)
        state.update(ple_row_ids=rows, ple_row_weights=table[rows])
    else:
        assert rows.numel() == 0
    return state


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@torch.inference_mode()
def test_four_blocks_match_full_model_including_ple_and_indexer(model, device):
    blocks = [make_layer(CONFIG, i, _state(model, i), device) for i in range(4)]
    model = deepcopy(model).to(device)
    for doc in DOCS:
        ids = torch.tensor(doc, device=device)
        expected = []
        hooks = [
            layer.register_forward_hook(lambda _, args, out, rows=expected: rows.append(out[0]))
            for layer in model.layers
        ]
        try:
            result = model(ids[None], use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        hidden = model.embed_tokens(ids).repeat(1, CONFIG["hc_count"])
        for i, block in enumerate(blocks):
            hidden = block(hidden, ids, lambda x, i=i: model.layers[i].mlp(x[None])[0])
            assert hidden.dtype == torch.float32
            assert torch.equal(hidden, expected[i])
        assert torch.equal(model.hyper_connection_mixer(hidden[None]), result.last_hidden_state)


@torch.inference_mode()
def test_missing_ple_rows_rejected(model):
    state = _state(model, 1)
    state["ple_row_ids"] = state["ple_row_ids"][:-1]
    state["ple_row_weights"] = state["ple_row_weights"][:-1]
    layer = make_layer(CONFIG, 1, state, "cpu")
    with pytest.raises(ValueError, match="Missing PLE row"):
        for doc in DOCS:
            layer(torch.ones(len(doc), 64), torch.tensor(doc), torch.neg)
    state["ple_row_ids"] = state["ple_row_ids"].flip(0)
    with pytest.raises(ValueError, match="sorted"):
        make_layer(CONFIG, 1, state, "cpu")


def test_mlp_cleanup_and_bad_inputs(model):
    layer = make_layer(CONFIG, 0, _state(model, 0), "cpu")
    ids = torch.tensor(DOCS[0])
    hidden = torch.ones(len(ids), 64)
    with pytest.raises(ValueError, match="MLP callback"):
        layer(hidden, ids, lambda x: x[0])
    assert layer(hidden, ids, torch.neg).shape == hidden.shape
    with pytest.raises(ValueError, match="streams"):
        layer(hidden[:, :16], ids, torch.neg)
    with pytest.raises(ValueError, match="vocabulary"):
        layer(hidden, ids - 100, torch.neg)
