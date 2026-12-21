"""Offline release layouts, expert round trips and real tiny Transformers decoder blocks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rotquant.special_eval import _images, _inkling_prediction, _question
from rotquant.special_experts import (
    pack_experts,
    restore_experts,
    routing_drift,
    trace_routes,
)
from rotquant.special_sources import CLEF, INKLING, INKLING_BASE, SOURCES, _describe, digest
from scripts import special_models as cli

RECIPES = Path(__file__).resolve().parents[1] / "recipes"


def _layout(loop):
    return {
        "experts": 3,
        "hidden_size": 128,
        "intermediate_size": 128,
        "top_k": 2,
        "unique_layers": 3,
        "core_start": 1 if loop else 0,
        "core_end": 2 if loop else 0,
        "passes": 3 if loop else 1,
        "applications": 5 if loop else 3,
        "expert_parameters": 3 * 128 * 128 * 3 * 3,
        "verified_inference_bytes": 2_100_000,
        "expert_source_bytes": 884736,
    }


@pytest.mark.parametrize("model", [INKLING, INKLING_BASE])
def test_mixed_metadata(model):
    text = {
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "num_experts_per_tok": 1,
        "n_routed_experts": 4,
        "intermediate_size": 128,
        "loop_config": {"core_start": 1, "core_end": 2, "num_passes": 3},
    }
    cfg = {
        "model_type": "inkling2_loop",
        "text_config": text,
        "quantization_config": {"quant_algo": "NVFP4"},
    }
    names = [
        f"model.llm.layers.{i}.mlp.experts.{role}{part}"
        for i in range(2)
        for role in ("w13_weight", "w2_weight")
        for part in (["", "_scale"] + ([] if i else ["_amax", "_outer_scale_denominator"]))
    ]
    index = {"weight_map": dict.fromkeys(names, "layer"), "metadata": {"total_size": 2_000_000}}
    info = _describe(model, cfg, index)
    assert info["applications"] == 4
    assert info["expert_source_formats"] == ["NVFP4", "MXFP8"]
    assert info["expert_source_bytes"] == 196608 * (9 / 16 + 33 / 32) + 40
    del index["weight_map"][names[-1]]
    with pytest.raises(ValueError, match="coverage"):
        _describe(model, cfg, index)


def test_inkling_base_is_separately_pinned(tmp_path):
    path = RECIPES / "inkling-2-mini-base.json"
    recipe = cli._recipe(path, 1)
    base, chat = SOURCES[INKLING_BASE], SOURCES[INKLING]
    assert recipe["model"] == INKLING_BASE and recipe["revision"] == base.revision
    assert recipe["bits"] == recipe["core_bits"] == 1
    assert "chat_template.jinja" not in base.extras
    assert base.index_sha == chat.index_sha
    assert base.config_sha != chat.config_sha and base.tree_sha != chat.tree_sha
    with pytest.raises(ValueError, match="revision"):
        cli.inspect_source({**recipe, "revision": chat.revision}, tmp_path)


@pytest.mark.parametrize(("bits", "floor"), [(None, 14_748_275_712), (1, 7_104_156_672)])
def test_inkling_base_plan_counts_shared_weights_once(bits, floor, tmp_path, monkeypatch):
    layout = {
        "unique_layers": 24,
        "applications": 48,
        "core_start": 6,
        "core_end": 18,
        "expert_parameters": 24_461_180_928,
        "source_tensor_bytes": 19_525_870_752,
        "expert_source_bytes": 15_670_464_672,
    }
    monkeypatch.setattr(cli, "inspect_source", lambda *a, **kw: layout)
    report = cli.run_recipe(
        RECIPES / "inkling-2-mini-base.json",
        source=tmp_path / "source",
        output=tmp_path / "plan",
        bits=bits,
    )
    assert report["status"] == "metadata_only" and not report["qualified"]
    assert report["plan"]["tensor_lower_bound_bytes"] == floor
    assert report["plan"]["protected_tensor_bytes"] == 3_855_406_080
    assert report["plan"]["expert_scale_code_bytes"] == 191_102_976


@pytest.mark.parametrize("rounds", [1, 3])
def test_inkling_base_is_inspection_only(rounds, tmp_path):
    with pytest.raises(ValueError, match="inspection only"):
        cli.run_recipe(
            RECIPES / "inkling-2-mini-base.json",
            source=tmp_path / "missing",
            output=tmp_path / "trial",
            stage="experiment",
            prompts=tmp_path / "dev.jsonl",
            device="cpu",
            rounds=rounds,
        )
    assert not (tmp_path / "trial").exists()


def test_clef_typed_and_ordered():
    options = [str(i) for i in range(20)]
    result = _question({"options": options})
    assert [result["criteria"][k] for k in sorted(result["criteria"])] == options
    for kind in ("noul", "score"):
        assert _question({"question": {"type": kind}})["type"] == kind
    with pytest.raises(ValueError, match="two options"):
        _question({"options": ["wrong"]})


@pytest.mark.parametrize("level", [1, 4, 8])
def test_packed_coverage_aliasing_and_corruption(level, tmp_path):
    layout = _layout(True)
    layers = [
        SimpleNamespace(
            mlp=SimpleNamespace(
                experts=SimpleNamespace(
                    gate_up_proj=torch.randn(3, 256, 128), down_proj=torch.randn(3, 128, 128)
                )
            )
        )
        for _ in range(3)
    ]
    recipe = {"bits": level, "core_bits": 4}
    root = tmp_path / "experts"
    info = pack_experts(layers, layout, recipe, root, seed=0)
    assert info["bytes"] == sum(p.stat().st_size for p in root.iterdir())
    assert info["estimated_payload_bytes"] == info["bytes"] + 2_100_000 - 884736
    pin = info["manifest_sha256"]
    original = layers[0].mlp.experts.down_proj.clone()
    restore_experts(layers, layout, recipe, root, pin)
    restored = layers[0].mlp.experts.down_proj.clone()
    assert (restored - original).square().mean() < 0.5
    restore_experts(layers, layout, recipe, root, pin)
    torch.testing.assert_close(layers[0].mlp.experts.down_proj, restored, rtol=0, atol=0)
    with pytest.raises(ValueError, match="digest"):
        restore_experts(layers, layout, recipe, root, "0" * 64)
    next(root.glob("*.safetensors")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupted"):
        restore_experts(layers, layout, recipe, root, pin)
    with pytest.raises(ValueError, match="distinct"):
        pack_experts([layers[0]] * 3, layout, recipe, tmp_path / "dupes", 0)


def test_order_invariant_trace_and_validation():
    layout = _layout(True)
    ids = torch.tensor([[0, 1], [2, 0]])
    routes = {(1, 1): ids, (1, 2): ids, (1, 3): ids}
    other = {key: ids.flip(-1) for key in routes}
    other[1, 3] = torch.tensor([[0, 2], [2, 0]])
    result = routing_drift([routes], [other], layout)
    assert result["core_pass_1"]["top_k_overlap"] == 1
    assert result["core_pass_3"]["top_k_overlap"] == 0.75
    assert result["all"]["assignments"] == 12
    with pytest.raises(ValueError, match="traces"):
        routing_drift([routes], [{(1, 1): ids}], layout)
    layer = SimpleNamespace(mlp=SimpleNamespace(gate=nn.Identity()))
    with pytest.raises(ValueError, match="loop schedule"), trace_routes([layer], layout):
        pass
    assert not layer.mlp.gate._forward_hooks


def test_cannot_use_final_cases_or_unsafe_media(tmp_path):
    prompt = tmp_path / "prompts.jsonl"
    prompt.write_text(json.dumps({"id": "a", "prompt": "x", "answer": 0}))
    with pytest.raises(ValueError, match="label-free"):
        cli._records(prompt)
    prompt.write_text(json.dumps({"id": "a", "prompt": "x"}))
    info = {
        "format": "rotquant-task-suite-v1",
        "role": "confirmation",
        "files": {"prompts.jsonl": digest(prompt)},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="selection"):
        cli._records(prompt)
    with pytest.raises(ValueError, match="local"):
        _images(tmp_path, [__file__])


def test_selection_media_is_pinned_without_access_to_labels(tmp_path):
    from rotquant.eval import suite

    prompt = tmp_path / "prompts.jsonl"
    image = tmp_path / "frame.png"
    image.write_bytes(b"example")
    row = {"id": "a", "prompt": "what", "images": ["frame.png"]}
    prompt.write_text(json.dumps(row))
    before = cli._input_digest(prompt, [row])
    image.write_bytes(b"other")
    assert cli._input_digest(prompt, [row]) != before
    spec = {
        "format": "rotquant-task-suite-v1",
        "role": "selection",
        "sources": {},
        "files": {"prompts.jsonl": digest(prompt), "frame.png": digest(image)},
    }
    spec["reservation"] = suite._sha(suite._canonical(spec))
    (tmp_path / "manifest.json").write_bytes(suite._canonical(spec) + b"\n")
    assert cli._records(prompt) == [row]
    image.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Digest"):
        cli._records(prompt)


def test_source_pins_and_fresh_output(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    for key in ("config.json", "model.safetensors.index.json"):
        (root / key).write_text("{}")
    recipe = RECIPES / "inkling-2-mini.json"
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="metadata"):
        cli.run_recipe(recipe, source=root, output=out)
    receipt = (out / "report.json").read_bytes()
    assert not json.loads(receipt)["qualified"]
    with pytest.raises(FileExistsError):
        cli.run_recipe(recipe, source=root, output=out)
    assert (out / "report.json").read_bytes() == receipt


@pytest.mark.parametrize(
    ("eos", "suffix", "truncated"),
    [
        (2, [21, 22], True),
        (2, [21, 2], False),
        ([2, 5], [21, 5], False),
        ([2, 5], [21, 7], True),
        (torch.tensor([2, 5]), [21, 2], False),
        (None, [21, 7], False),
        (2, [21], False),
    ],
)
def test_inkling_generation_cap_is_scored_before_decoding(eos, suffix, truncated):
    from rotquant.eval.suite_metrics import _grade

    def generate(input_ids, do_sample, max_new_tokens):
        assert do_sample is False and max_new_tokens == 2
        return torch.cat((input_ids, torch.tensor([suffix])), dim=1)

    def decode(tokens, skip_special_tokens):
        assert tokens.tolist() == suffix and skip_special_tokens
        return "#### 42"

    model = SimpleNamespace(
        generate=generate,
        generation_config=SimpleNamespace(eos_token_id=eos),
        config=SimpleNamespace(text_config=SimpleNamespace(eos_token_id=7)),
    )
    inputs = {"input_ids": torch.tensor([[1, 2, 5, 7]])}
    result = _inkling_prediction(model, SimpleNamespace(decode=decode), inputs, 2)
    assert result["truncated"] is truncated
    assert _grade("gsm8k", {"answer": "42"}, result)[0] == float(not truncated)


def _inkling():
    hf = pytest.importorskip("transformers")
    pytest.importorskip("transformers.models.inkling2_loop")
    text = hf.Inkling2LoopTextConfig(
        num_hidden_layers=3,
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        swa_head_dim=64,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        vocab_size=128,
        unpadded_vocab_size=128,
        eos_token_id=2,
        n_routed_experts=3,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=2,
        loop_num_passes=3,
        local_layer_ids=[],
        rel_extent=16,
        sliding_window_size=32,
    )
    config = hf.Inkling2LoopConfig(
        text_config=text.to_dict(),
        vision_config={
            "hidden_size": 64,
            "num_attention_heads": 1,
            "num_hidden_layers": 1,
            "projection_hidden_dim": 128,
            "text_hidden_size": 128,
        },
    )
    model = hf.Inkling2LoopForConditionalGeneration(config).eval()

    class TinyProcessor:
        def apply_chat_template(self, *args, **kwargs):
            return hf.BatchEncoding({"input_ids": torch.tensor([[4, 5, 6, 7]])})

        def decode(self, ids, **kwargs):
            return str(ids.tolist())

    return (model, TinyProcessor(), None), model.model.language_model.layers


def _clef():
    hf = pytest.importorskip("transformers")
    mod = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    text = hf.Qwen4MoeTextConfig(
        hidden_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=3,
        num_experts_per_tok=2,
    )
    text._experts_implementation = "eager"

    class TinyClef(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(128, 3)
            self.layers = nn.ModuleList(nn.Module() for _ in range(3))
            for layer in self.layers:
                layer.mlp = mod.Qwen4MoeTextSparseMoeBlock(text)
            for p in self.parameters():
                nn.init.normal_(p, std=0.03)

        def forward(self, batch):
            hidden = torch.ones(1, 3, 128)
            for layer in self.layers:
                hidden = hidden + layer.mlp(hidden)
            return [[self.head(hidden[0, -1])]]

    model = TinyClef().eval()
    fake = SimpleNamespace(
        encode_record=lambda *a, **kw: SimpleNamespace(
            input_ids=(1, 2, 3), questions=[SimpleNamespace(option_ids=("0", "1", "2"))]
        ),
        collate_records=lambda *a, **kw: {},
    )
    return (model, SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)), fake), model.layers


@pytest.mark.parametrize("loop", [False, True])
def test_development_run_uses_true_decoder_blocks_and_logs_advice(loop, tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        runtime, layers = _inkling() if loop else _clef()
    protected = {
        k: p.detach().clone() for k, p in runtime[0].named_parameters() if ".mlp.experts." not in k
    }
    monkeypatch.setattr(cli, "_load", lambda *a: (runtime, layers))
    monkeypatch.setattr(cli, "inspect_source", lambda *a, **kw: _layout(loop))
    requests = []
    recipe = json.loads((RECIPES / ("inkling-2-mini.json" if loop else "clef-2.json")).read_text())
    if loop:
        recipe["max_new_tokens"] = 1
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "dev", "prompt": "x", "options": ["a", "b", "c"]}))
    dest = tmp_path / "output"
    report = cli.run_recipe(
        recipe,
        source=tmp_path / "model",
        output=dest,
        prompts=prompts,
        stage="experiment",
        device="cpu",
        adviser=lambda obs: requests.append(obs) or cli.advise(obs),
    )
    assert report["model"] == (INKLING if loop else CLEF)
    assert report["status"] == "development_only" and not report["qualified"]
    assert len(requests) == 1 and report["agent"] == cli.advise(requests[0])
    assert requests[0]["bytes"] == report["overlay"]["estimated_payload_bytes"]
    assert "prompt" not in str(requests)
    assert 0 <= report["quality"]["top1_agreement"] <= 1
    assert 0 <= report["routing"]["all"]["top_k_overlap"] <= 1
    for name, param in runtime[0].named_parameters():
        if name in protected:
            assert torch.equal(param, protected[name])
    outputs = json.loads((dest / "candidate.jsonl").read_text())
    if loop:
        assert "core_pass_3" in report["routing"]
        assert "text" in outputs
        assert isinstance(outputs["truncated"], bool)
        assert isinstance(json.loads((dest / "teacher.jsonl").read_text())["truncated"], bool)
        assert report["quality"]["tokens"] == 3
    else:
        assert report["quality"]["decision_kl"] >= 0
        assert sum(outputs["probabilities"]) == pytest.approx(1)


@pytest.mark.parametrize("loop", [False, True])
def test_iterative_agent_reloads_each_round_and_avoids_cycles(loop, tmp_path, monkeypatch):
    observations, loaded = [], []

    def reload_source(*args):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2)
            runtime, layers = _inkling() if loop else _clef()
        loaded.append(layers[0].mlp.experts.down_proj.detach().clone())
        return runtime, layers

    def policy(obs):
        observations.append(obs)
        return [
            {"action": "shrink", "bits": [2, 3, 4]},
            {"action": "refine", "bits": [2, 3]},
            {"action": "shrink", "bits": [2, 3]},
        ][len(observations) - 1]

    monkeypatch.setattr(cli, "_load", reload_source)
    monkeypatch.setattr(cli, "inspect_source", lambda *a, **kw: _layout(loop))
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"id": "dev", "prompt": "x", "options": ["a", "b", "c"]}))
    recipe = json.loads((RECIPES / ("inkling-2-mini.json" if loop else "clef-2.json")).read_text())
    if loop:
        recipe["max_new_tokens"] = 1
    result = cli.run_recipe(
        recipe,
        source=tmp_path / "source",
        output=tmp_path / "study",
        stage="experiment",
        prompts=prompts,
        device="cpu",
        rounds=5,
        adviser=policy,
    )
    assert len(observations) == len(loaded) == 3 and result["stop"] == "duplicate"
    assert all(torch.equal(loaded[0], t) for t in loaded)
    assert result["trials"][1]["recipe"]["bits"] == 2
    if loop:
        assert result["trials"][1]["recipe"]["core_bits"] == 3
    assert result["trials"][2]["seed"] == 1
    assert result["frontier"] and not result["qualified"]
    assert (tmp_path / "study/trial-000/experts/manifest.json").exists()


def test_invalid_agent_and_pareto_frontier():
    trial = {"bits": 3, "core_bits": 4, "model": INKLING}
    assert cli._proposal(trial, 3, {"action": "recover", "bits": [3, 4, 5]})[0]["core_bits"] == 5
    assert cli._proposal(trial, 3, {"action": "inspect"}) is None
    with pytest.raises(ValueError, match="integer widths"):
        cli._proposal(trial, 3, {"action": "recover", "bits": [9]})
    assert cli._frontier(
        [
            {"run": "a", "loss": 1, "estimated_payload_bytes": 2},
            {"run": "b", "loss": 3, "estimated_payload_bytes": 1},
            {"run": "c", "loss": 4, "estimated_payload_bytes": 1},
            {"run": "d", "loss": 3, "estimated_payload_bytes": 3},
        ]
    ) == ["b", "a"]
