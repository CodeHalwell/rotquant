"""Offline checks for the URL → Studio draft boundary."""

import hashlib
import io
import json
import sys

import pytest

from scripts import hub_recipe as hub
from scripts import plan_recipe

MODEL = "other/Tiny"
REV = "a" * 40
CFG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "max_position_embeddings": 1024,
    "quantization_config": None,
}


def metadata(monkeypatch, **changes):
    info = {
        "model": MODEL,
        "revision": REV,
        "config": json.dumps(CFG).encode(),
        "files": ["model.safetensors", "config.json"],
        "pipeline_tag": "text-generation",
        **changes,
    }
    monkeypatch.setattr(hub, "fetch_metadata", lambda _: info)
    return info


def test_cli_stdin_to_non_catalogue_draft(monkeypatch, tmp_path, capsys):
    pytest.importorskip("transformers")
    raw = metadata(monkeypatch)["config"]
    draft = tmp_path / "draft"
    source = f"https://huggingface.co/{MODEL}/blob/main/model.safetensors?token=discard-me"
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(source.encode())))
    plan_recipe.main(["--url-stdin", "--output", str(draft)])
    out = capsys.readouterr()
    assert "discard-me" not in out.out + out.err
    plan = json.loads(out.out)
    recipe = plan["recipe"]
    assert plan == json.loads((draft / "plan.json").read_bytes())
    assert recipe == json.loads((draft / "recipe.json").read_bytes())
    assert recipe["revision"] == REV and recipe["plan_only"] is True
    assert recipe["settings"]["context_length"] == 1024
    assert plan["config_sha256"] == hashlib.sha256(raw).hexdigest()
    assert plan["projections"] == 14
    assert plan["stage"] == "metadata" and plan["hub"]["model_class"] == "LlamaForCausalLM"
    assert set(plan["tensor_bytes"]) == {"3", "4", "5", "6", "8"}
    assert "fresh" in plan["optimisation"][-1]
    assert "source_warning" not in plan


@pytest.mark.parametrize(
    ("change", "blocker"),
    [
        ({"gated": True, "config": None}, "access"),
        ({"config": None, "files": ["fp16.gguf"]}, "packed"),
        (
            {"config": None, "files": ["adapter_config.json", "adapter_model.safetensors"]},
            "adapter",
        ),
        ({"config": None}, "missing_config"),
        ({"config": b"{}"}, "config"),
        ({"pipeline_tag": "fill-mask"}, "task"),
        ({"config": b'{"model_type":"x","quantization":{"bits":4}}'}, "packed"),
        ({"config": b'{"model_type":"x","load_in_8bit":true}'}, "packed"),
        ({"config": b'{"model_type":"x","auto_map":{"a":"user.external"}}'}, "language_loader"),
    ],
)
def test_blockers_do_not_reach_the_estimator(monkeypatch, change, blocker):
    metadata(monkeypatch, **change)
    monkeypatch.setattr(hub, "_estimate", lambda *_: pytest.fail("estimate attempted"))
    outcome = hub.plan_from_url(MODEL, {})
    assert outcome["recipe"]["blocker"] == blocker
    assert outcome["stage"] == "blocked"
    assert "tensor_bytes" not in outcome and "settings" not in outcome["recipe"]
    assert outcome["recipe"]["plan_only"] and outcome["optimisation"]


def test_fused_experts_describe_routing_check(monkeypatch):
    config = {
        "model_type": "future_moe",
        "text_config": {"num_experts": 16, "num_hidden_layers": 10},
    }
    metadata(monkeypatch, config=json.dumps(config).encode())

    def unsupported(*_):
        raise ValueError("Fused MoE experts")

    monkeypatch.setattr(hub, "_estimate", unsupported)
    plan = hub.plan_from_url(MODEL, {})
    assert plan["recipe"]["blocker"] == "experts"
    assert plan["hub"]["experts"] == 16 and plan["layers"] == 10
    assert "router" in plan["check"]


def test_catalogue_requires_both_pins(monkeypatch):
    catalogue = plan_recipe.catalogue()
    name = "google/gemma-4-12B"
    row = catalogue[name]
    rev = row["recipe"]["revision"]
    info = metadata(monkeypatch, model=name, revision=rev)
    with pytest.raises(ValueError, match="differs"):
        hub.plan_from_url(name, catalogue)
    row["config_sha256"] = hashlib.sha256(info["config"]).hexdigest()
    result = hub.plan_from_url(name, catalogue)
    assert result["hub"]["catalogue_match"]
    assert result["recipe"] == row["recipe"] and "hub" not in row
    info.update(revision=REV, config=None)
    changed = hub.plan_from_url(name, catalogue)
    assert changed["stage"] == "blocked"
    assert changed["recipe"]["revision"] == REV and "tensor_bytes" not in changed


@pytest.mark.parametrize("files", [["config.json"], ["config.json", "pytorch_model.bin"]])
def test_shape_only_estimate_requires_source_notice(monkeypatch, files):
    pytest.importorskip("transformers")
    metadata(monkeypatch, files=files)
    plan = hub.plan_from_url(MODEL, {})
    assert plan["status_label"] == "Config estimate only"
    assert "safetensors" in plan["optimisation"][0]


@pytest.mark.parametrize("raw", [b'{"x":1,"x":2}', b"[]", b"{", b'{"x":NaN}'])
def test_malformed_config_cannot_create_a_draft(monkeypatch, tmp_path, raw):
    metadata(monkeypatch, config=raw)
    with pytest.raises(SystemExit):
        plan_recipe.main(["--url", MODEL, "--output", str(tmp_path / "draft")])
    assert not (tmp_path / "draft").exists()
