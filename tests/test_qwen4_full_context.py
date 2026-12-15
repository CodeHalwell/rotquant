"""Check full text replay, stateful decoding and streamed final logits."""

import pytest
import torch
from torch import nn

from scripts.qwen4_full_context import build, finish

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
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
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
IDS = torch.tensor([[3, 4, 2, 1, 8, 3, 15, 14, 3, 2, 6, 11, 27]])


class _RowLookup(nn.Module):
    """An external CPU or GPU lookup with packed storage and no .weight."""

    def __init__(self, weight):
        super().__init__()
        self.register_buffer("table", weight.bfloat16())

    def forward(self, ids):
        return self.table[ids]


@pytest.fixture(scope="module", params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def fixture(request):
    device = request.param
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(234)
        cfg = qwen.Qwen4MoeTextConfig(**CONFIG, attn_implementation="eager")
        ref = qwen.Qwen4MoeForCausalLM(cfg).eval()
        # Exercise actual delayed PLE taps, which default to zero at init.
        ref.model.layers[1].ple.conv1d.weight.normal_(0, 0.1)
        for p in ref.parameters():
            p.copy_(p.bfloat16())
        state = {
            name: tensor.bfloat16() if tensor.is_floating_point() else tensor
            for name, tensor in ref.model.state_dict().items()
            if ".mlp." not in name and ".ngram_embedding." not in name
        }
        state["lm_head.weight"] = ref.lm_head.weight.bfloat16()
        ref.to(device)
        branches = [layer.mlp for layer in ref.model.layers]
        table = ref.model.layers[1].ple.ple_embedding.ngram_embedding
        model = build(CONFIG, state, branches, _RowLookup(table.weight), device)
    return device, ref, state, branches, table, model


@torch.inference_mode()
def test_logits_and_streamed_final_mixer_match_official_lm(fixture):
    device, ref, state, _, _, model = fixture
    captured = []
    hook = ref.model.layers[-1].register_forward_hook(lambda _, args, out: captured.append(out[0]))
    try:
        expected = ref(IDS.to(device), use_cache=False).logits
    finally:
        hook.remove()
    logits, cache = model(IDS)
    assert cache is None and logits.dtype == torch.float32
    assert torch.equal(logits, expected)
    tail = {k: v for k, v in state.items() if k.startswith(("hyper_connection_mixer.", "lm_head."))}
    assert torch.equal(finish(CONFIG, tail, captured[0], device), expected[0])
    assert model.text.embed_tokens.weight.dtype == torch.bfloat16
    assert not any(t.is_meta for t in model.state_dict().values())


@torch.inference_mode()
@pytest.mark.parametrize("prefix", [1, 5])
def test_cache_preserves_kv_recurrence_and_ngram_history(fixture, prefix):
    _, _, _, _, _, model = fixture
    expected, _ = model(IDS)
    first, cache = model(IDS[:, :prefix], use_cache=True)
    pieces = [first]
    for i in range(prefix, IDS.size(1)):
        logits, updated = model(IDS[:, i : i + 1], cache=cache)
        assert updated is cache
        assert cache.get_seq_length() == i + 1
        pieces.append(logits)
    torch.testing.assert_close(torch.cat(pieces, 1), expected, atol=2e-6, rtol=2e-5)
    assert cache.get_recurrent_state(0) is not None
    assert torch.equal(cache.get_conv_state(1, state_idx=2).cpu(), IDS[:, -2:])
    assert cache.layers[3].keys.shape[-2] == IDS.shape[1]
    assert torch.equal(model(IDS)[0], expected)


@torch.inference_mode()
def test_greedy_cache_with_explicit_weight_device(fixture):
    device, ref, state, branches, table, _ = fixture
    model = build(CONFIG, state, branches, table, device)
    sequence = IDS[:, :7].to(device)
    logits, cache = model(sequence, use_cache=True)
    for _ in range(4):
        expected = ref(sequence, use_cache=False).logits[:, -1]
        torch.testing.assert_close(logits[:, -1], expected, atol=2e-6, rtol=2e-5)
        token = logits[:, -1].argmax(-1, keepdim=True)
        assert torch.equal(token, expected.argmax(-1, keepdim=True))
        sequence = torch.cat([sequence, token], 1)
        logits, cache = model(token, cache=cache, use_cache=True)


def test_invalid_model_and_input_rejected(fixture):
    device, _, state, branches, table, model = fixture
    with pytest.raises(ValueError, match="one MLP"):
        build(CONFIG, state, branches[:-1], table, device)
    with pytest.raises(ValueError, match="PLE lookup"):
        build(CONFIG, state, branches, None, device)
    with pytest.raises(RuntimeError, match="Missing key"):
        build(
            CONFIG,
            {k: v for k, v in state.items() if k != "embed_tokens.weight"},
            branches,
            table,
            device,
        )
    with pytest.raises(ValueError, match="int64 token"):
        model(IDS[0])
    with pytest.raises(ValueError, match="streams"):
        finish(CONFIG, state, torch.ones(5, 16), device)
