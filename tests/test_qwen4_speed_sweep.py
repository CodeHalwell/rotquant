"""The benchmark must not mask dispatch drift or leak wrappers across runs."""

from types import SimpleNamespace

import pytest
from torch import nn

from scripts import qwen4_speed_sweep as sweep


def _model():
    layer = nn.Module()
    layer.mlp = nn.Identity()
    layer.self_attn = nn.Identity()
    layer.eval()
    return SimpleNamespace(text=SimpleNamespace(layers=[layer])), layer


def test_restores_each_forward_after_failure_and_merged_preparation(monkeypatch):
    model, layer = _model()
    old = layer.mlp
    original = lambda x: x + 1
    layer.self_attn.forward = original

    def bind(_):
        layer.mlp = nn.Linear(1, 1)
        return {"installed": 1}

    monkeypatch.setattr(sweep.fused, "install_exact", bind)
    merged = sweep._prepare_merged(model)
    assert layer.mlp is old and isinstance(merged[0][0], nn.Linear)
    with pytest.raises(RuntimeError, match="forced"), sweep._restore(model):
        layer.forward = original
        layer.self_attn.forward = lambda x: x - 1
        layer.mlp = merged[0][0]
        raise RuntimeError("forced")
    assert "forward" not in vars(layer)
    assert layer.self_attn.forward is original and layer.mlp is old


def test_counter_snapshot_does_not_include_correctness_requests():
    timing = {"warmup_requests": 1, "rounds": [{}, {}, {}], "updates": 32}
    counts = {"installed": 10, "replays": 1280, "captures": 10, "fallbacks": 0}
    saved = sweep._projection_counts(counts, timing)
    counts["replays"] += 1
    assert saved["replays"] == 1280
    with pytest.raises(RuntimeError, match="dispatch"):
        sweep._projection_counts(counts, timing)


@pytest.mark.parametrize(
    "passed,ids,ok", [(True, [2, 3], True), (False, [2, 3], False), (True, [2, 4], False)]
)
def test_full_generation_and_two_prompt_checks_are_both_required(passed, ids, ok):
    result = {
        "mode": "merged",
        "check": {"passed": passed},
        "timing": {"rounds": [{"generated_ids": ids}]},
    }
    sweep._verdict(result, [2, 3])
    assert result["accepted"] is ok
    if not ok:
        result["mode"] = "eager"
        with pytest.raises(RuntimeError, match="repeatability"):
            sweep._verdict(result, [2, 3])


def test_install_variants_and_revert_without_rebinding_weights(monkeypatch):
    model, layer = _model()
    base = layer.mlp
    monkeypatch.setattr(
        sweep.blocks, "install", lambda m, n, partial: {"installed": n, "partial": partial}
    )
    monkeypatch.setattr(sweep.indexed, "install", lambda m: {"installed": 10})
    wrapper = nn.Identity()
    with sweep._restore(model):
        graphs, attention, combined = sweep._install(
            "merged", model, 1, ([wrapper], {"router_gate_up": 1})
        )
        assert layer.mlp is wrapper and attention["installed"] == 10
        assert graphs["partial"] and combined["router_gate_up"] == 1
    assert layer.mlp is base
    monkeypatch.setattr(sweep.fused, "install_safe", lambda m: {"installed": 1})
    with sweep.accelerated(model, 1, "combined") as stats:
        assert stats["fusion"] == {"installed": 1}
        assert stats["graphs"]["partial"] and stats["projections"]["installed"] == 10
    assert sweep._install("eager", model, 1, None) == (None, None, None)
    with pytest.raises(ValueError):
        sweep._install("unknown", model, 1, None)


def test_acceleration_scope_restores_original_expert_views(monkeypatch):
    model, layer = _model()
    layer.mlp.branch = branch = SimpleNamespace(router=object(), fixed=object())
    originals = branch.router, branch.fixed
    wrapper = nn.Identity()

    def bind(_):
        branch.router = object()
        branch.fixed = object()
        layer.mlp = wrapper
        return {"installed": 1}

    monkeypatch.setattr(sweep.fused, "install_exact", bind)
    monkeypatch.setattr(sweep.blocks, "install", lambda *a, **kw: None)
    monkeypatch.setattr(sweep.indexed, "install", lambda *a: None)
    with sweep.accelerated(model, 1, "merged") as count:
        assert layer.mlp is wrapper and count["fusion"]["installed"] == 1
        assert branch.router is not originals[0]
    assert (branch.router, branch.fixed) == originals
    assert layer.mlp.branch is branch
