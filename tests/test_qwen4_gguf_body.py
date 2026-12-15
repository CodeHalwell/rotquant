"""Checks for the Qwen4 split body cache, independent of the multi-GB weights."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from scripts import qwen4_gguf_body as cache


def test_hash_protected_before_splitting_and_preserve_router_and_shared_order(tmp_path):
    digest = hashlib.sha256()
    layers = []
    for i in range(2):
        router = torch.full((256, 2048), 1.125 + i, dtype=torch.bfloat16)
        shared = torch.cat(
            [
                torch.full((w,), n + 2.5 + i, dtype=torch.bfloat16)
                for n, w in enumerate([512 * 2048] * 3 + [2048])
            ]
        )
        for t in (router, shared):
            digest.update(t.view(torch.uint8).numpy())
        path = tmp_path / f"layer{i:02}.safetensors"
        save_file({"shared": shared, "router": router, "codes": torch.ones(3)}, path)
        layers.append(
            {"name": path.name, "bytes": path.stat().st_size, "sha256": cache._sha256(path)}
        )
    actual, tensors = cache._protected(tmp_path, layers)
    assert actual == digest.hexdigest()
    assert len(tensors) == 10
    assert tensors["blk.0.ffn_gate_inp.weight"][0, 0] == 1.125
    assert tensors["blk.1.ffn_down_shexp.weight"].shape == (2048, 512)
    assert tensors["blk.1.ffn_gate_shexp.weight"].shape == (512, 2048)
    for i, name in enumerate(["down", "gate", "up", "gate_inp"]):
        assert tensors[f"blk.1.ffn_{name}_shexp.weight"].flatten()[0] == 3.5 + i
    layers[0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        cache._protected(tmp_path, layers)


def test_geometry_keeps_45_bit_multipliers_and_rejects_changed_offsets():
    state, metadata, digest = {}, {}, hashlib.sha256()
    for i, (name, suffix) in enumerate(cache.PLE.items()):
        x = torch.tensor([23703573157769 + i], dtype=torch.long)
        state[f"layers.1.ple.ple_embedding.{name}"] = x
        metadata[f"qwen4exp.ple.{suffix}"] = x.tolist()
        digest.update(x.numpy())
    assert cache._geometry(state, metadata) == digest.hexdigest()
    metadata["qwen4exp.ple.head_offsets"][0] += 1
    with pytest.raises(ValueError, match="geometry"):
        cache._geometry(state, metadata)


def test_header_removes_mtp_and_quantization_without_changing_tokenizer(tmp_path, monkeypatch):
    template = tmp_path / "template"
    template.write_bytes(b"header")
    monkeypatch.setattr(cache, "HEADER_SIZE", 6)
    monkeypatch.setattr(cache, "HEADER_SHA", cache._sha256(template))
    values = {
        "general.file_type": 24,
        "split.count": 2,
        "qwen4exp.block_count": 41,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.attention.recurrent_layers": [True] * 40 + [False],
        "qwen4exp.attention.compress_ratios": [0] * 40 + [4],
        "qwen4exp.ple.layer_multipliers": [23703573157769],
        "qwen4exp.ple.eos_token_id": 248044,
        "tokenizer.ggml.eos_token_id": 248046,
        "tokenizer.ggml.pre": "qwen4",
    }
    fields = {
        k: SimpleNamespace(contents=lambda x=v: x, types=("array", "uint64"))
        for k, v in values.items()
    }
    reader = SimpleNamespace(fields=fields, data_offset=6)
    gguf = SimpleNamespace(GGUFReader=lambda _: reader)
    written = {}
    writer = SimpleNamespace(
        add_key_value=lambda k, v, *a: written.update({k: (v, a)}), add_string=lambda *_: None
    )
    cache._metadata(gguf, writer, template)
    assert {"general.file_type", "split.count", "qwen4exp.nextn_predict_layers"}.isdisjoint(written)
    assert written["qwen4exp.block_count"][0] == 40
    assert written["qwen4exp.attention.recurrent_layers"][0] == [True] * 40
    assert written["qwen4exp.attention.compress_ratios"][0] == [0] * 40
    assert written["qwen4exp.ple.layer_multipliers"] == ([23703573157769], ("array", "uint64"))
    assert written["qwen4exp.ple.eos_token_id"][0] == 248044
    assert written["tokenizer.ggml.eos_token_id"][0] == 248046
    assert written["tokenizer.ggml.pre"][0] == "qwen4"
    template.write_bytes(b"wrong!")
    with pytest.raises(ValueError, match="header"):
        cache._metadata(gguf, writer, template)


def test_pinned_mapping_reorders_v_heads_splits_indexer_and_applies_norm_once():
    if not (cache.LLAMA / "conversion/qwen4exp.py").is_file():
        pytest.skip("Optional local llama.cpp checkout absent")
    gguf, text = cache._modules()
    config = {
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 1,
        "linear_value_head_dim": 1,
        "indexer_n_heads": 2,
        "indexer_head_dim": 1,
    }
    converter = cache._converter(gguf, text, config)
    qkv = torch.arange(16, dtype=torch.bfloat16).view(8, 2)
    state = {
        "layers.0.linear_attn.in_proj_qkv.weight": qkv,
        "layers.0.linear_attn.A_log": torch.zeros(4, dtype=torch.bfloat16),
        "layers.0.linear_attn.norm.weight": torch.tensor([0.25], dtype=torch.bfloat16),
        "layers.3.self_attn.indexer.index_qk_proj.weight": qkv[:3],
        "layers.3.self_attn.indexer.k_layernorm.weight": torch.tensor([0.25], dtype=torch.bfloat16),
        "layers.1.ple.ple_embedding.layer_multipliers": torch.tensor([2**45 + 1]),
    }
    out = dict(cache._mapped(converter, state))
    assert len(out) == 6
    assert torch.equal(out["blk.0.attn_qkv.weight"], qkv[[0, 1, 2, 3, 4, 6, 5, 7]])
    assert torch.equal(out["blk.0.ssm_a"], -torch.ones(4))
    assert out["blk.0.ssm_norm.weight"].item() == 0.25
    assert out["blk.3.indexer.k_norm.weight"].item() == 1.25
    assert torch.equal(out["blk.3.indexer.q_proj.weight"], qkv[:2])
    assert torch.equal(out["blk.3.indexer.k_proj.weight"], qkv[2:3])


def test_bf16_raw_and_f32_control_storage():
    values = {}
    writer = SimpleNamespace(
        add_tensor=lambda k, v, raw_dtype=None: values.update({k: (v, raw_dtype)})
    )
    types = SimpleNamespace(GGMLQuantizationType=SimpleNamespace(BF16=30))
    matrix = torch.tensor([[1, 0.125], [0.5, -0.75]], dtype=torch.bfloat16)
    cache._store(types, writer, "output.weight", matrix)
    cache._store(types, writer, "blk.1.ffn_gate_inp.weight", matrix)
    assert values["output.weight"][1] == 30
    assert values["output.weight"][0].tobytes() == matrix.view(torch.int16).numpy().tobytes()
    control, raw_type = values["blk.1.ffn_gate_inp.weight"]
    assert raw_type is None and control.dtype == np.float32
    np.testing.assert_array_equal(control, matrix.float().numpy())


def test_fresh_destination_is_checked_before_opening_model(tmp_path):
    marker = tmp_path / "exists.gguf"
    marker.write_bytes(b"prior")
    with pytest.raises(FileExistsError):
        cache.export(tmp_path / "model", tmp_path / "template", marker, "0" * 64)
    assert marker.read_bytes() == b"prior"
