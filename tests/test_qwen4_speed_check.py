"""Exercise replay checks against a small real Qwen4 cache and routed layers."""

import json

import pytest
import torch

from scripts import qwen4_speed_check as check
from scripts import qwen4_speed_graph as graphs
from scripts.qwen4_full_context import _TextLM


@pytest.fixture
def fixture(monkeypatch):
    from test_qwen4_full_context import CONFIG, IDS, qwen

    monkeypatch.setattr(check.metrics, "_LAYERS", 4)
    monkeypatch.setattr(check.metrics, "_VOCAB", CONFIG["vocab_size"])
    cfg = qwen.Qwen4MoeTextConfig(
        **{**CONFIG, "num_experts": 9, "num_experts_per_tok": 8}, attn_implementation="eager"
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        src = qwen.Qwen4MoeForCausalLM(cfg).eval()
    return _TextLM(src.model, src.lm_head).eval(), IDS[0]


def test_eager_and_wrapped_greedy_agree(fixture):
    model, prompt = fixture
    original = [b.experts for b in check._branches(model)]
    reference = check.capture(model, prompt, updates=2)
    assert [b.experts for b in check._branches(model)] == original
    counts = graphs.install(model, 4)
    report = check.compare(model, prompt, reference)
    # The tiny CPU fixture never takes the 2048-wide CUDA fast path.
    assert counts["prefill"] == 4 * 2 * 3
    assert counts["replays"] == 0
    assert [b.experts for b in check._branches(model)] == original
    assert report["passed"] and report["bitwise_equal"] and report["identical_tokens"]
    assert len(report["cases"]) == 2
    for c in report["cases"]:
        assert c["prefill_routes"]["slots"] == 4 * 8 * c["prompt_tokens"]
        assert len(c["steps"]) == 3
        assert c["steps"][0]["logits"]["argmax_matches"] == c["prompt_tokens"]
        assert c["steps"][-1]["cache_tensors"] == 12
    json.dumps(report, allow_nan=False)


def test_stale_final_cache_detected_without_logit_drift(fixture, monkeypatch):
    model, prompt = fixture
    reference = check.capture(model, prompt, updates=2)
    forward = check.metrics._forward
    n = 0

    def stale(*args, **kwargs):
        nonlocal n
        out, cache = forward(*args, **kwargs)
        n += 1
        if n == 6:  # Last decode of the second request
            cache.layers[0].recurrent_states[0].zero_()
            cache.layers[3].keys.zero_()
        return out, cache

    monkeypatch.setattr(check.metrics, "_forward", stale)
    report = check.compare(model, prompt, reference)
    assert report["identical_tokens"] and not report["passed"]
    a, b = report["cases"]
    assert a["bitwise_equal"] and not b["bitwise_equal"]
    assert all(s["logits"]["bitwise_equal"] for s in b["steps"])
    assert b["steps"][-1]["changed_cache_tensors"] == ["0.recurrent", "3.keys"]


def test_router_and_nonfinal_prefill_logit_drift(fixture, monkeypatch):
    model, prompt = fixture
    reference = check.capture(model, prompt, updates=1)
    prefill = check._prefill

    def drift(*args):
        out, cache, ids, scores = prefill(*args)
        out[0, 0] += 1
        ids[0, 0, 1] = ids[0, 0, 0]
        scores[1, 0, 0] += 0.25
        return out, cache, ids, scores

    monkeypatch.setattr(check, "_prefill", drift)
    result = check.compare(model, prompt, reference)
    assert not result["passed"] and result["identical_tokens"]
    for c in result["cases"]:
        assert c["prefill_routes"]["changed_ids"] == 1
        assert not c["prefill_routes"]["identical_scores"]
        assert c["steps"][0]["logits"]["max_abs"] == pytest.approx(1)


def test_reject_changed_weights_and_prompt(fixture):
    model, prompt = fixture
    reference = check.capture(model, prompt, updates=1)
    with pytest.raises(ValueError, match="same prompt"):
        check.compare(model, prompt.flip(0), reference)
    with torch.no_grad():
        model.lm_head.weight.add_(0.1)
    with pytest.raises(ValueError, match="weights"):
        check.compare(model, prompt, reference)


def test_exception_restores_dispatch(fixture, monkeypatch):
    model, prompt = fixture
    original = [b.experts for b in check._branches(model)]

    def broken(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(check.metrics, "_forward", broken)
    with pytest.raises(RuntimeError, match="interrupted"):
        check.capture(model, prompt)
    assert [b.experts for b in check._branches(model)] == original


def test_external_bank_identity_and_duplicate_wrapper_branch(fixture):
    from scripts.optimise_qwen4_full import _Adapter
    from scripts.qwen4_speed_fused import _Fused

    model, prompt = fixture

    class External:
        def __init__(self, mlp):
            self.router = mlp.gate.weight
            self.fixed = ()
            self.experts = mlp.experts
            self.experts._data = torch.arange(4, dtype=torch.uint8)

        def __call__(self, x):
            flat = x.view(-1, x.size(-1))
            scores, ids = (flat @ self.router.T).softmax(-1).topk(8)
            return self.experts(flat, ids, scores).view_as(x)

    for layer in model.text.layers:
        layer.mlp = _Adapter(External(layer.mlp)).eval()
    reference = check.capture(model, prompt, updates=1)

    # The fused wrapper and its child expose one underlying branch. The tiny
    # model uses its eager path without needing the large real projection.
    for layer in model.text.layers:
        wrapper = _Fused.__new__(_Fused)
        torch.nn.Module.__init__(wrapper)
        wrapper.original = layer.mlp
        layer.mlp = wrapper.eval()
    assert check.compare(model, prompt, reference)["passed"]
    bank = model.text.layers[0].mlp.branch.experts
    bank._data = bank._data.clone()
    with pytest.raises(ValueError, match="placement"):
        check.compare(model, prompt, reference)
