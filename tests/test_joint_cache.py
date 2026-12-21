"""Joint preflight and cache selection under a fixed packed weight budget."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rotquant import auto_runtime
from rotquant.auto import CompressionConfig
from rotquant.auto_plan import plan_model
from rotquant.auto_runtime import choose_cache_plan, estimate_cache, select_cache


def _config(**overrides):
    return {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "layer_types": ["full_attention"],
        **overrides,
    }


def _settings(**values):
    return CompressionConfig(joint=True, **values)


def _fake_model(**overrides):
    model = torch.nn.Module().eval()
    model.config = _config(**overrides)
    return model


def _ids(length=128):
    return torch.zeros((1, length), dtype=torch.long)


def test_joint_planning_preserves_legacy_and_requested_policies():
    cfg = _config()
    opts = _settings(context_length=256)
    assert choose_cache_plan(cfg, opts)["policy"] == "adaptive"
    assert choose_cache_plan(cfg, replace(opts, joint=False)) == estimate_cache(cfg, 256, "auto")
    assert choose_cache_plan(_config(head_dim=24), opts)["policy"] == "k4v4"
    assert choose_cache_plan(_config(model_type="llama"), opts)["policy"] == "fp16"
    assert choose_cache_plan(cfg, replace(opts, context_length=36))["policy"] == "fp16"
    for policy in ("fp16", "k4v4", "adaptive"):
        explicit = replace(opts, kv_cache=policy)
        plan = choose_cache_plan(cfg, explicit)
        assert plan == estimate_cache(cfg, 256, policy)
        assert select_cache(_fake_model(), _ids(4), explicit, 4000)[0] == plan
    with pytest.raises(ValueError, match="adaptive"):
        choose_cache_plan(_config(model_type="llama"), replace(opts, kv_cache="adaptive"))


def test_metadata_defers_fixed_width_storage_but_keeps_unknown_capacity():
    hf = pytest.importorskip("transformers")
    config = hf.LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=32,
        max_position_embeddings=512,
    )
    settings = _settings(context_length=128, max_bytes=1, max_vram=1, vocabulary="keep")
    result = plan_model(config, settings)
    assert result["estimate_basis"] == "fixed_width_before_entropy"
    assert len(result["deferred_budget_conflicts"]) == 2
    assert result["minimum_serving_bytes"] > result["minimum_tensor_bytes"] > 1
    assert not result["budget_conflicts"]
    legacy = plan_model(config, replace(settings, joint=False))
    assert len(legacy["budget_conflicts"]) == 2
    too_long = plan_model(config, replace(settings, context_length=513))
    assert too_long["budget_conflicts"] == ["Unknown cache capacity for --max-vram"]


@pytest.mark.parametrize("length", [2, 12, 36, 37])
def test_short_selection_never_promotes_an_unmeasured_cache(length):
    plan, trials = select_cache(_fake_model(), _ids(length), _settings(), 100)
    assert plan["policy"] == "fp16"
    assert [row["status"] for row in trials] == ["identity", "skipped", "skipped"]
    assert all("perplexity" not in row for row in trials)
    assert (
        select_cache(_fake_model(model_type="llama"), _ids(length), _settings(), 100)[0]["policy"]
        == "fp16"
    )


def test_unknown_layout_with_vram_budget_cannot_pass():
    model = SimpleNamespace(config={})
    plan, trials = select_cache(model, _ids(), _settings(max_vram=300000000), 1024)
    assert plan is None
    assert trials[0]["status"] == "rejected"
    assert trials[0]["estimated_serving_bytes"] is None


@pytest.mark.parametrize("fault", ["drift", "empty", "unsupported", "nonfinite"])
def test_one_dense_control_and_next_best_cache_after_rejection(monkeypatch, fault):
    order = []

    def replay(model, ids, prompt, policy, check):
        order.append(policy)
        logits = torch.zeros((ids.size(1) - prompt + 1, 2), dtype=torch.float64)
        result = {"cache_bytes": 1024, "packed_tokens": 0 if policy == "fp16" else 92}
        if policy == "adaptive":
            if fault == "drift":
                logits[:, 1] = 0.6
            elif fault == "empty":
                result["packed_tokens"] = 0
            elif fault == "nonfinite":
                logits[:, 0] = float("nan")
            else:
                raise ValueError("unsupported backend")
        return result, logits

    monkeypatch.setattr(auto_runtime, "_replay", replay)
    plan, trials = select_cache(_fake_model(), _ids(), _settings(), 123)
    assert order == ["fp16", "k4v4", "adaptive"]
    assert plan["policy"] == "k4v4"
    assert trials[1]["perplexity"] == trials[1]["dense_perplexity"] == 2
    assert not trials[2]["passed"]
    assert trials[2]["status"] == (
        "failed" if fault in ("unsupported", "nonfinite") else "rejected"
    )
    json.dumps(trials, allow_nan=False)


def test_vram_includes_workspace_and_weight_bytes_and_no_dense_fallback_over_cap(monkeypatch):
    model = _fake_model()
    opts = _settings(workspace_bytes=8192, context_length=2048)
    cost = choose_cache_plan(model.config, opts)["cache_bytes"] + opts.workspace_bytes + 1024
    orders = []

    def replay(model, ids, prompt, policy, check):
        orders.append(policy)
        return {"cache_bytes": 1024, "packed_tokens": 92}, torch.zeros((ids.size(1) - prompt + 1, 2)).double()

    monkeypatch.setattr(auto_runtime, "_replay", replay)
    plan, trials = select_cache(model, _ids(), replace(opts, max_vram=cost - 1), 1024)
    assert plan is None and not orders
    assert all(row["reason"] == "estimated_serving_bytes" for row in trials)
    plan, trials = select_cache(model, _ids(), replace(opts, max_vram=cost), 1024)
    assert plan["policy"] == "adaptive"
    assert [r["passed"] for r in trials] == [False, False, True]
    assert orders == ["fp16", "adaptive"]
    assert trials[-1]["estimated_serving_bytes"] == cost
    assert select_cache(model, _ids(16), replace(opts, max_vram=cost), 1024)[0] is None


def test_real_qwen_paired_cache_selection_restores_attention_route():
    pytest.importorskip("transformers.models.qwen3_5")
    from scripts.preflight_packed_validation import tiny_model

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = tiny_model(dtype=torch.float16)
        ids = torch.randint(1, 120, (1, 128))
    layer = model.model.language_model.layers[1].self_attn
    original = layer.config
    plan, trials = select_cache(model, ids, _settings(context_length=512), 4096)
    assert layer.config is original
    assert plan["policy"] == "adaptive"
    assert trials[-1]["precision"]["code_bytes"] > 0
    assert trials[-1]["measured_cache_bytes"] < trials[0]["measured_cache_bytes"]
    assert all(r["packed_tokens"] == 92 for r in trials[1:])
    assert all(r["dense_perplexity"] == trials[0]["perplexity"] for r in trials)
    assert all(r["passed"] for r in trials)
    json.dumps((plan, trials), allow_nan=False)

    def interrupt():
        if layer.config is not original:
            raise TimeoutError("budget")

    with pytest.raises(TimeoutError, match="budget"):
        select_cache(model, ids, _settings(), 4096, interrupt)
    assert layer.config is original


def test_cuda_cache_identity_tracks_matmul_flags(monkeypatch):
    pytest.importorskip("transformers")
    from rotquant.auto import _identity

    model = _fake_model()
    monkeypatch.setattr(
        model, "parameters", lambda: iter([SimpleNamespace(device=torch.device("cuda"))])
    )
    flags = SimpleNamespace()
    monkeypatch.setattr(torch.backends.cuda, "matmul", flags)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "T4")
    dataset = {"splits": {"calibration": {"digest": "ids"}}}

    def keys():
        return _identity(model, _settings(), "weights", dataset)[1:]

    original = keys()
    for field in (
        "allow_fp16_reduced_precision_reduction_split_k",
        "allow_bf16_reduced_precision_reduction_split_k",
        "allow_fp16_accumulation",
    ):
        setattr(flags, field, False)
        disabled = keys()
        setattr(flags, field, True)
        enabled = keys()
        delattr(flags, field)
        assert all(len(set(values)) == 3 for values in zip(original, disabled, enabled))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
def test_joint_vocabulary_stays_on_device_and_reuses_chunks(monkeypatch, tmp_path, device):
    from rotquant import auto, vocabulary

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(1025, 128)
            self.head = torch.nn.Linear(128, 1025, bias=False)
            self.head.weight = self.emb.weight

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.head

    import copy

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(32)
        template = Tiny().half().to(device).eval()
    original = vocabulary.quantize_vocabulary
    fits = []

    def track(weight, config, *, cache_dir, progress):
        assert weight.device.type == device
        expected = tmp_path / "vocabulary"
        assert cache_dir == (expected / "scope" if weight.is_cuda else expected)

        def on_progress(row):
            fits.append(row["resumed"])
            progress(row)

        return original(weight, config, cache_dir=cache_dir, progress=on_progress)

    monkeypatch.setattr(vocabulary, "quantize_vocabulary", track)
    logs, outputs = [], []
    for _ in range(2):
        model = copy.deepcopy(template)
        vocab = auto._vocabulary(
            model, _settings(), tmp_path, lambda: None, base="scope", progress=logs.append
        )
        assert vocab["mode"] == 6
        outputs.append(model.head(model.emb(torch.tensor([[0, 1, 1024]], device=device))))
    assert fits == [False, False, True, True]
    assert len(logs) == 2 and "1025/1025" in logs[0]
    assert torch.equal(*outputs)


@pytest.mark.parametrize("reverse", [False, True])
def test_cache_selection_checks_every_scored_document(monkeypatch, reverse):
    observed = []

    def replay(model, ids, prompt, policy, check):
        marker = ids[0, 0].item()
        observed.append((marker, policy))
        scores = torch.zeros((ids.size(1) - prompt + 1, 2), dtype=torch.float64)
        if marker and policy == "adaptive":
            scores[:, 1] = 0.12
        return {"cache_bytes": 1024, "packed_tokens": 92}, scores

    monkeypatch.setattr(auto_runtime, "_replay", replay)
    docs = [_ids(), _ids(), _ids(10)]
    docs[1][0, 0] = 1
    if reverse:
        docs.reverse()
    selected, attempts = auto_runtime.select_cache_documents(_fake_model(), docs, _settings(), 1024)
    # A single unlucky PPL window is not a cache rejection. The paired KL is small.
    assert selected["policy"] == "adaptive"
    assert [a["passed"] for a in attempts] == [True, True, True]
    assert attempts[2]["fidelity"]["mean_teacher_kl"] < 0.001
    assert attempts[2]["fidelity"]["top1_agreement"] == 0.5
    assert len(attempts[2]["documents"]) == 2
    assert attempts[2]["worst_increase_vs_dense"] > 0.02
    assert len(observed) == 6 and len(set(observed)) == 6
    assert (
        auto_runtime.select_cache_documents(_fake_model(), [_ids(8)], _settings(), 1024)[0][
            "policy"
        ]
        == "fp16"
    )
    assert (
        auto_runtime.select_cache_documents(_fake_model(), docs, _settings(max_vram=1), 1024)[0]
        is None
    )
    assert len(observed) == 6


def test_non_joint_auto_selects_dense_before_lock_on_packed_drift(monkeypatch):
    def replay(model, ids, prompt, policy, check):
        logits = torch.zeros((ids.size(1) - prompt + 1, 2), dtype=torch.float64)
        if policy == "k4v4":
            logits[:, 1] = 2
        return {"cache_bytes": 128, "packed_tokens": 92}, logits

    monkeypatch.setattr(auto_runtime, "_replay", replay)
    settings = CompressionConfig(context_length=512)
    model = _fake_model()
    assert choose_cache_plan(model.config, settings)["policy"] == "k4v4"
    selected, screens = auto_runtime.select_cache_documents(model, [_ids(), _ids()], settings, 500)
    assert [row["policy"] for row in screens] == ["fp16", "k4v4"]
    assert selected["policy"] == "fp16" and screens[1]["reason"] == "cache_fidelity"
