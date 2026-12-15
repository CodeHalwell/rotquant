"""Offline, randomly initialised Qwen checkpoints. No downloads."""

import json
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("safetensors")
pytest.importorskip("transformers")

from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from rotquant import stream_qwen as sq
from rotquant.checkpoint import load_packed_model


def _example(root, tied=False):
    cfg = Qwen3_5TextConfig(
        vocab_size=129,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=128,
        tie_word_embeddings=tied,
        eos_token_id=128,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        dense = Qwen3_5ForCausalLM(cfg).eval()
        dense.save_pretrained(root, max_shard_size="64KB")
    assert (root / "model.safetensors.index.json").is_file()
    data = {
        "calibration": [torch.tensor([4, 9, 13, 27, 31]), torch.tensor([55, 1, 2])],
        "test": [torch.tensor([33, 26, 8, 41]), torch.tensor([7, 9, 1])],
        "long_test": [torch.tensor([1, 2, 54, 12, 102, 124, 8, 2, 69])],
    }
    return dense, data


@torch.no_grad()
def _loss(model, rows):
    total = 0.0
    for ids in rows:
        logits = model(ids.unsqueeze(0), use_cache=False).logits[0, :-1]
        total += F.cross_entropy(logits.float(), ids[1:], reduction="sum").item()
    return total


SETTINGS = sq.StreamConfig(
    target_device="cpu", dtype="float32", bits=("ternary", 2, 3), ternary_blocks=(32, 64), trials=4
)


@pytest.mark.parametrize("tied", [True, False])
def test_block_stream_replay_checkpoint_and_full_loss(tmp_path, monkeypatch, tied):
    src = tmp_path / "src"
    out = tmp_path / "run"
    model, rows = _example(src, tied)
    monkeypatch.setattr(sq, "_TILE_ROWS", 41)

    def forbidden(*args, **kwargs):
        pytest.fail("attempted full model load")

    with monkeypatch.context() as mp:
        mp.setattr(Qwen3_5ForCausalLM, "from_pretrained", forbidden)
        mp.setattr(Qwen3_5ForCausalLM, "__init__", forbidden)
        result = sq.stream_compress(src, out, rows, settings=SETTINGS)
    assert len(result["blocks"]) == 2
    assert result["packed"]["test"]["tokens"] == 5
    assert result["tensor_bytes"] < result["artifact_bytes"]
    assert all(not x["reused"] and x["probes"] > 2 for x in result["blocks"])
    assert sq.export_checkpoint(out / "model", tmp_path / "v4")["format_version"] == 4
    packed = load_packed_model(tmp_path / "v4")
    assert (packed.model.embed_tokens.owner is packed.lm_head.owner) == tied
    for split in ("test", "long_test"):
        assert _loss(model, rows[split]) == pytest.approx(
            result["baseline"][split]["nll"], abs=2e-5
        )
        assert _loss(packed, rows[split]) == pytest.approx(result["packed"][split]["nll"], abs=2e-5)
    with pytest.raises(FileExistsError):
        sq.stream_compress(src, out, rows, settings=SETTINGS)
    monkeypatch.setattr(sq, "_fit_layer", forbidden)
    replay = sq.stream_compress(src, out, rows, settings=SETTINGS, resume=True)
    assert replay["packed"] == result["packed"]
    assert all(x["reused"] for x in replay["blocks"])
    with pytest.raises(ValueError, match="cannot resume"):
        sq.stream_compress(src, out, rows, settings=replace(SETTINGS, seed=4), resume=True)
    assert (out / "replay-1.json").is_file()
    assert json.loads((out / "report.json").read_text()) == result


def test_interrupted_stages_reuse_and_tampering(tmp_path, monkeypatch):
    src = tmp_path / "src"
    out = tmp_path / "run"
    _, rows = _example(src)
    options = replace(SETTINGS, bits=("ternary",), ternary_blocks=(64,), trials=1)
    plan = sq.plan_stream(src, options)
    options = replace(options, max_tensor_bytes=plan["minimum_tensor_bytes"])
    calls = []
    fit = sq._fit_layer

    def interrupt(*args):
        i = args[7]
        calls.append(i)
        if i == 1:
            raise KeyboardInterrupt
        return fit(*args)

    with monkeypatch.context() as mp:
        mp.setattr(sq, "_fit_layer", interrupt)
        with pytest.raises(KeyboardInterrupt):
            sq.stream_compress(src, out, rows, settings=options)
    assert calls == [0, 1]
    assert not (out / "model" / "stream.json").exists()
    result = sq.stream_compress(src, out, rows, settings=options, resume=True)
    assert [v["reused"] for v in result["blocks"]] == [True, False]
    assert result["tensor_bytes"] == plan["minimum_tensor_bytes"]
    state = out / "model" / "layer-0000" / "state.safetensors"
    with state.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        sq.evaluate_stream(out / "model", {"test": rows["test"]}, target_device="cpu")


def test_text_only_from_conditional_and_budget_preflight(tmp_path):
    from safetensors.torch import save_file

    root = tmp_path / "mm"
    model, rows = _example(tmp_path / "text")
    root.mkdir()
    cfg = {
        "model_type": "qwen3_5",
        "text_config": model.config.to_dict(),
        "vision_config": {"model_type": "qwen3_5"},
        "architectures": ["Qwen3_5ForConditionalGeneration"],
    }
    (root / "config.json").write_text(json.dumps(cfg))
    plan = sq.plan_stream(root, SETTINGS)
    with pytest.raises(ValueError, match="below"):
        sq.plan_stream(root, replace(SETTINGS, max_tensor_bytes=plan["minimum_tensor_bytes"] - 1))
    # No shards exist when planning. An unrelated vision array must not
    # enter the decoder state or the tensor budget.
    tensors = {
        k.replace("model.", "model.language_model."): v for k, v in model.state_dict().items()
    }
    tensors["model.visual.dummy"] = torch.randn(7, 7)
    tensors["mtp.dummy"] = torch.randn(19)
    save_file(tensors, root / "model.safetensors")
    opts = replace(
        SETTINGS,
        max_tensor_bytes=(plan["minimum_tensor_bytes"] + plan["maximum_tensor_bytes"]) // 2,
    )
    result = sq.stream_compress(root, tmp_path / "out", rows, settings=opts, smoke=True)
    assert result["tensor_bytes"] <= opts.max_tensor_bytes
    assert not result["passed_text_limit"]
    assert result["baseline"]["test"]["nll"] == pytest.approx(_loss(model, rows["test"]), abs=2e-5)


def test_refuse_malformed_index_and_source_drift(tmp_path):
    src = tmp_path / "src"
    _, rows = _example(src)
    index = src / "model.safetensors.index.json"
    original = json.loads(index.read_text())
    bad = json.loads(index.read_text())
    bad["weight_map"]["lm_head.weight"] = "../escape.safetensors"
    index.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="shard name"):
        sq.DenseSource(src)
    index.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="duplicate"):
        sq.stream_compress(
            src, tmp_path / "out", {**rows, "test": rows["calibration"]}, settings=SETTINGS
        )
    opts = replace(SETTINGS, bits=("ternary",), ternary_blocks=(32,))
    sq.stream_compress(src, tmp_path / "out", rows, settings=opts)
    shard = src / original["weight_map"]["lm_head.weight"]
    with shard.open("ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="different source"):
        sq.stream_compress(src, tmp_path / "out", rows, settings=opts, resume=True)
