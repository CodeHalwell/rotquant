"""Check Qwen4 block replay against real DynamicCache updates across requests."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import qwen4_speed_blocks as blocks

qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda, reason="Requires NVIDIA CUDA"
)


def _model(device, dtype):
    cfg = qwen.Qwen4MoeTextConfig(
        vocab_size=47,
        hidden_size=16,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "mrope_section": [1, 1, 0],
            "partial_rotary_factor": 0.5,
        },
        hc_count=4,
        hc_lowrank=8,
        num_experts=3,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        output_gate_type="sigmoid",
        ple_layer_ids=[2],
        heads_per_ngram=2,
        ngram_vocab_size_base=97,
        eos_token_id=1,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(347)
        model = qwen.Qwen4MoeForCausalLM(cfg)
        model.model.layers[1].ple.conv1d.weight.normal_(0, 0.1)
        for layer in model.model.layers:
            # Dynamic expert selection in the generic HF module is not graphable.
            # The real speed runner supplies a fixed-shape resident adapter.
            layer.mlp = nn.Linear(16, 16)
        model.eval().to(device=device, dtype=dtype)
    return SimpleNamespace(text=model.model, head=model.lm_head)


def _forward(model, ids, cache=None):
    output = model.text(ids, cache=cache, use_cache=True)
    if cache is not None:
        assert output.cache is cache
    return model.head(output.last_hidden_state), output.cache


def _cpu_capture(layer, index, inputs, cache, pools, partial):
    # Emulate replay by re-executing the captured suffix on the same static buffers.
    local = blocks._shadow(cache, index) if layer.layer_type == "linear_attention" else None
    state = blocks._state(local.layers[index]) if local is not None else ()
    static = tuple(x.clone() for x in inputs)
    output = blocks._suffix(layer, static, local, partial)
    graph = SimpleNamespace(
        replay=lambda: blocks._copy(output, blocks._suffix(layer, static, local, partial))
    )
    return blocks._Captured(graph, None, static, output, state)


def _cache_equal(actual, expected):
    for a, b in zip(actual.layers, expected.layers, strict=True):
        assert int(a.get_seq_length()) == int(b.get_seq_length())
        if hasattr(a, "conv_states"):
            for left, right in zip(blocks._state(a), blocks._state(b), strict=True):
                assert torch.equal(left, right)
        else:
            assert torch.equal(a.keys, b.keys)
            assert torch.equal(a.values, b.values)
    for i in (1, 2):
        assert torch.equal(actual.layers[1].conv_states[i], expected.layers[1].conv_states[i])


def _outside_capture(module, args):
    assert not args[0].is_cuda or not torch.cuda.is_current_stream_capturing()
    module.calls += 1


def _eager_modules(model, resident):
    layers = model.text.layers
    eager = [layers[3].self_attn]
    for layer in layers[resident:]:
        layer.mlp.host_nbytes = 123
        eager.append(layer.mlp)
    for module in eager:
        module.calls = 0
        module.register_forward_pre_hook(_outside_capture)
    return eager


@torch.inference_mode()
def _compare(device, dtype, resident, *, prefix=False):
    model = _model(device, dtype)
    ids = torch.tensor([[3, 4, 2, 1, 8, 3, 15, 14, 3, 2, 6, 11, 27]], device=device)
    prefixes = (ids[:, :6], ids[:, 2:10])
    initial = [_forward(model, prompt) for prompt in prefixes]
    references = [pair[1] for pair in initial]
    expected = []
    for i in range(6):
        token = ids[:, 4 + i : 5 + i]
        logits, cache = _forward(model, token, references[i % 2])
        expected.append((logits, copy.deepcopy(cache)))
    eager = _eager_modules(model, resident)
    counts = blocks.install(model, resident, partial=resident < 4)
    if prefix:
        mix = blocks.capture_prefixes(model)
    caches = []
    for prompt, (ref, _) in zip(prefixes, initial, strict=True):
        logits, cache = _forward(model, prompt)
        assert torch.equal(logits, ref)
        caches.append(cache)
    for i, (ref, state) in enumerate(expected):
        token = ids[:, 4 + i : 5 + i]
        cache = caches[i % 2]
        before = [blocks._state(layer) for layer in cache.layers[:3]]
        logits, _ = _forward(model, token, cache)
        assert torch.equal(logits, ref)
        assert torch.equal(logits.argmax(-1), ref.argmax(-1))
        _cache_equal(cache, state)
        for old, layer in zip(before, cache.layers[:3], strict=True):
            assert all(a is b for a, b in zip(old, blocks._state(layer), strict=True))
    _cache_equal(caches[0], references[0])
    # No extra invocation during capture or warm-up of a graphable suffix.
    assert all(module.calls == 8 for module in eager)
    assert counts == {
        "installed": 4,
        "partial": 4 - resident,
        "linear": 3,
        "indexed": 1,
        "ple": 1,
        "captures": 4,
        "replays": 24,
        "prefill": 8,
        "fallbacks": 0,
    }
    json.dumps(counts)
    if prefix:
        assert mix == {"installed": 1, "captures": 1, "replays": 6, "fallbacks": 0}


def test_indexed_prefix_requires_fresh_graphs():
    model = _model("cpu", torch.float32)
    with pytest.raises(ValueError, match="fresh"):
        blocks.capture_prefixes(model)
    blocks.install(model, 4)
    counts = blocks.capture_prefixes(model)
    with pytest.raises(ValueError, match="fresh"):
        blocks.capture_prefixes(model)
    assert all(layer.forward.prefix is None for layer in model.text.layers[:3])
    _forward(model, torch.tensor([[1, 2, 3]]))
    assert counts == {"installed": 1, "captures": 0, "replays": 0, "fallbacks": 0}


@cuda
@pytest.mark.parametrize("resident", [1, 4])
def test_live_prefix_on_interleaved_requests(resident):
    _compare("cuda", torch.float16, resident, prefix=True)


@pytest.mark.parametrize("resident", [0, 1, 4])
def test_dynamic_cache_with_interleaved_requests_on_cpu(monkeypatch, resident):
    monkeypatch.setattr(blocks, "_capture", _cpu_capture)
    monkeypatch.setattr(
        blocks._Block,
        "_eligible",
        lambda self, x, kwargs: blocks._ready(kwargs["cache"].layers[self.index], x.device),
    )
    monkeypatch.setattr(blocks._Block, "_compatible", lambda self, x: True)
    _compare("cpu", torch.float32, resident)


@cuda
@pytest.mark.parametrize("resident", [1, 4])
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_live_cuda_graph_decode(dtype, resident):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Requires native BF16")
    _compare("cuda", dtype, resident)


@torch.inference_mode()
def test_cpu_eager_and_offloaded_suffix_untouched():
    model = _model("cpu", torch.float32)
    ids = torch.tensor([[3, 4, 2, 1, 8]])
    model.text.layers[2].mlp.host_nbytes = 123
    with pytest.raises(ValueError, match="offloaded"):
        blocks.install(model, 4)
    counts = blocks.install(model, 2)
    with pytest.raises(TypeError, match="Nested"):
        blocks.install(model, 2)
    assert not isinstance(model.text.layers[2].forward, blocks._Block)
    _, cache = _forward(model, ids)
    _forward(model, ids[:, -1:], cache)
    assert counts["prefill"] == counts["fallbacks"] == 2
    assert counts["captures"] == counts["replays"] == 0
    assert int(cache.get_seq_length()) == 6
