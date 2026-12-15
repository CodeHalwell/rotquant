"""CPU integration coverage for the same callbacks and cache used in the GPU study."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from rotquant import packed_inference
from rotquant.linear import QuantLinear
from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard
from scripts.benchmark_packed_inference import CACHE, _check_counts, _request, compare, summarize
from scripts.preflight_packed_validation import tiny_model
from scripts.qwen35_inference_model import PLAN, PREFIX, _assemble, _fresh_vocab, verify_recipe


def tiny_packed():
    torch.manual_seed(42)
    original = tiny_model(dtype=torch.float16)
    cfg = original.config.text_config
    source = original.state_dict()
    owner = _fresh_vocab(source[PREFIX + "embed_tokens.weight"], "cpu")
    recipe = {
        PREFIX + f"layers.{i}.mlp.{name}_proj": b
        for i in range(2)
        for name, b in (("gate", 3), ("up", 4), ("down", 5))
    }

    def build(name, bits):
        weight = source[name + ".weight"]
        rotation = RandomizedHadamard(weight.shape[1], 128, seed=0)
        q = Quantizer(QuantConfig(bits=bits, scale_bits=8)).quantize_weight(
            rotation.rotate_weight(weight.float())
        )
        return QuantLinear(q, rotation)

    return _assemble(cfg, source.__getitem__, owner, recipe, build, "cpu")


def test_cpu_full_request_and_generation():
    with torch.inference_mode():
        model = tiny_packed()
        prompt = torch.arange(41)[None]
        expected, _ = _request(model, prompt, 3, "portable", "cuda", greedy=True)
        original = model.model.layers[1].self_attn.config
        with packed_inference(model, kv_config=CACHE) as run:
            actual = model.generate(
                input_ids=prompt[:, :-3],
                attention_mask=torch.ones_like(prompt[:, :-3]),
                max_new_tokens=3,
                do_sample=False,
                use_cache=True,
                **run.model_kwargs(model),
            )
            assert run.scalar["fallback"] >= 7
            assert run.kv["fallback"] == actual.size(1) - 39
            assert actual[0, 38:].tolist() == expected.argmax(-1)[: actual.size(1) - 38].tolist()
        assert model.model.layers[1].self_attn.config is original
        with (
            pytest.raises(RuntimeError),
            packed_inference(model, kv_config=CACHE, strict=True) as run,
        ):
            model(input_ids=prompt, **run.model_kwargs(model))
        assert model.model.layers[1].self_attn.config is original


def test_scoped_inference_validates_arguments_and_restores_grad():
    model = torch.nn.Linear(5, 4)
    with pytest.raises(ValueError, match="eval"), packed_inference(model):
        pass
    model.eval()
    with pytest.raises(ValueError, match="cuda"), packed_inference(model, backend="unknown"):
        pass
    for opts in ({"scalar": False}, {"backend": "triton"}):
        with (
            pytest.raises(ValueError, match="replay"),
            packed_inference(model, replay=True, **opts),
        ):
            pass
    with torch.enable_grad():
        with packed_inference(model) as run:
            assert run.model_kwargs(model) == {} and torch.is_inference_mode_enabled()
        assert torch.is_grad_enabled()


@pytest.mark.parametrize(
    "dtype,options,expected",
    [
        (torch.float16, {}, True),
        (torch.float16, {"backend": "cuda"}, True),
        (torch.float16, {"replay": False}, False),
        (torch.float16, {"backend": "triton"}, False),
        (torch.float32, {}, False),
    ],
)
def test_fp16_defaults_to_replay_on_native_backends(monkeypatch, dtype, options, expected):
    from contextlib import nullcontext

    from rotquant import scalar_cuda

    monkeypatch.setattr(scalar_cuda, "fused_scalar", lambda **kwargs: nullcontext(kwargs))
    with packed_inference(SimpleNamespace(training=False, dtype=dtype), **options) as run:
        assert run.scalar["replay"] is expected


def test_frozen_recipe_cannot_silently_change():
    recipe = json.loads(PLAN.read_text())["winner_recipe"]
    widths = verify_recipe(recipe)
    assert len(widths) == 200 and list(widths.values()).count(4) == 145
    recipe.pop(next(iter(recipe)))
    with pytest.raises(ValueError, match="allocation"):
        verify_recipe(recipe)


def test_conformance_requires_both_kernel_counters():
    session = SimpleNamespace(
        scalar={"linear": 1000, "head": 5, "cuda": 1005, "fallback": 0},
        kv={"cuda": 32, "fallback": 0},
    )
    _check_counts(session, (True, True), 200, 8, 4, "cuda")
    session.kv["cuda"] -= 1
    with pytest.raises(RuntimeError, match="KV"):
        _check_counts(session, (True, True), 200, 8, 4, "cuda")
    session.scalar["head"] -= 1
    with pytest.raises(RuntimeError, match="projection"):
        _check_counts(session, (True, False), 200, 8, 4, "cuda")


def test_speed_summary_rejects_invalid_samples_and_logit_drift():
    x = torch.tensor([[0.0, 1.0, -1.0], [1.0, 0.0, 0.0]])
    assert compare(x, x)["passed"]
    assert not compare(x.flip(1), x)["passed"]
    sample = {"prefill_seconds": 1, "decode_seconds": 0.5, "peak_allocated_bytes": 12}
    assert summarize([sample], 128, 4)["decode_tps"] == 8
    with pytest.raises(ValueError):
        summarize([dict(sample, decode_seconds=float("nan"))], 128, 4)


@pytest.mark.parametrize("continuation,expected", [([1, 0], True), ([1], False), ([1, 1], False)])
def test_benchmark_rejects_partial_or_different_generation(
    tmp_path, monkeypatch, continuation, expected
):
    from contextlib import nullcontext

    from scripts import benchmark_packed_inference as bench

    model = SimpleNamespace(
        modules=lambda: (),
        config=SimpleNamespace(layer_types=[]),
        generate=lambda **kwargs: torch.tensor([[0, 0, *continuation]]),
    )
    session = SimpleNamespace(
        scalar={"cuda": len(continuation), "fallback": 0, "linear": 0, "head": len(continuation)},
        kv={"cuda": 0, "fallback": 0},
        model_kwargs=lambda model: {},
    )
    monkeypatch.setattr(bench, "packed_inference", lambda *a, **kw: nullcontext(session))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    logits = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])

    def request(*args, **kwargs):
        return logits, {
            "scalar": {},
            "kv": {},
            "prefill_seconds": 1.0,
            "decode_seconds": 1.0,
            "peak_allocated_bytes": 1,
        }

    monkeypatch.setattr(bench, "_request", request)
    args = SimpleNamespace(
        decode=2, prompt=2, output=tmp_path, repeats=1, replay=True, backend="cuda"
    )
    result = bench.benchmark(model, {}, torch.zeros((1, 4), dtype=torch.long), args)
    assert result["greedy_matches"] is expected
    assert result["parity_passed"] is expected
