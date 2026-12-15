"""Small CPU checks of the GGUF reader and the data-free reference transformations."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from scripts import qwen4_hybrid_teacher as replay

_LLAMA = Path(__file__).resolve().parents[1] / "third_party/llama.cpp"


def test_confidence_formula_uses_original_distribution_at_each_position():
    rng = np.random.default_rng(1)
    z = np.array([[0, 0.75, -80, 1], [-1, 3, 2, -6]], dtype=np.float32)
    head = rng.normal(size=(8, 4)).astype("f")
    expected = []
    for row in z.astype(np.float64):
        p = np.exp(row + head[0])
        p /= p.sum()
        h = head.astype(np.float64)
        a = row * h[1] + h[2]
        a += np.maximum(np.log(p), -10) * h[3] + p * h[4]
        a += (p @ p) * h[5] + (p @ h[6]) * h[7]
        expected.append(a)
    out = replay.output_logits(torch.from_numpy(z), torch.from_numpy(head), "confidence-v1")
    np.testing.assert_allclose(out.numpy(), expected, atol=2e-6, rtol=2e-6)


def test_output_modes_are_distinct():
    z, h = torch.randn(4, 23), torch.randn(23)
    assert replay.output_logits(z, None) is z
    assert torch.equal(replay.output_logits(z, h), z + h)
    for invalid, tag in [(h, "confidence-v1"), (None, "bad"), (h[None], None)]:
        with pytest.raises(ValueError):
            replay.output_logits(z, invalid, tag)


def test_restore_linear_attention_and_norm_conventions():
    cfg = {
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 6,
        "linear_key_head_dim": 1,
        "linear_value_head_dim": 1,
    }
    qkv = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    for name, shape in [("in_proj_qkv", (10, 2)), ("conv1d", (10, 1, 2))]:
        restored = replay._restore(
            f"linear_attn.{name}.weight", qkv[[0, 1, 2, 3, 4, 7, 5, 8, 6, 9]], shape, cfg
        )
        assert torch.equal(restored, qkv.reshape(shape))
    v = qkv[:6]
    perm = [0, 3, 1, 4, 2, 5]
    for key in ("in_proj_a", "in_proj_b", "in_proj_z"):
        assert torch.equal(replay._restore(f"linear_attn.{key}.weight", v[perm], v.shape, cfg), v)
    restored = replay._restore("linear_attn.out_proj.weight", v[perm].T, v.T.shape, cfg)
    assert torch.equal(restored, v.T)
    a = torch.arange(6).float()
    actual = replay._restore("linear_attn.A_log", -a[perm].exp(), a.shape, cfg)
    torch.testing.assert_close(actual, a)
    with pytest.raises(ValueError, match="decay"):
        replay._restore("linear_attn.A_log", a, a.shape, cfg)
    assert torch.equal(replay._restore("linear_attn.norm.weight", a, a.shape, cfg), a)
    for key in (
        "self_attn.indexer.q_layernorm.weight",
        "attn_hyper_connection.hc_norm.weight",
        "hyper_connection_mixer.hc_norm.weight",
        "ple.norm_conv.weight",
    ):
        assert torch.equal(replay._restore(key, a, a.shape, cfg), a - 1)
    with pytest.raises(ValueError, match="dimensions"):
        replay._restore("self_attn.q_proj.weight", v, v.T.shape, cfg)


def test_trellis_lookup_across_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(replay.dense, "ROWS", 3)
    monkeypatch.setattr(replay.dense, "PARTS", 2)
    parts = [{"sha256": str(i)} for i in range(2)]
    (tmp_path / "manifest.json").write_text(json.dumps({"parts": parts}))
    for i in range(2):
        rows = np.zeros((3, 17), dtype="u1")
        rows[:, 16] = [0, 100, 200]
        save_file(
            {"rows": rows, "book": np.ones(2048, "f"), "bias": np.full(128, i, "f")},
            tmp_path / f"{i:03d}-{i}.safetensors",
        )
    actual = replay._lookup(tmp_path, torch.tensor([0, 2, 3, 4]))
    assert torch.equal(actual, torch.tensor([0.0, 0.5, 1.0, 1.25])[:, None].expand(-1, 128))
    for bad in ([0, 0], [1, 0], [-1], [6]):
        with pytest.raises(ValueError, match="addresses"):
            replay._lookup(tmp_path, torch.tensor(bad))


def test_mixed_lookup_matches_native_reference_including_single_row(tmp_path, monkeypatch):
    table = replay.mixed
    bits = [1, 2, 3, 2]
    for module in (replay.dense, table.base):
        monkeypatch.setattr(module, "ROWS", 7)
        monkeypatch.setattr(module, "PARTS", len(bits))
    books = {b: table._book(b) * 1.125 for b in (2, 3)}
    rng = torch.Generator().manual_seed(42)
    config = {
        "layout": table._layout(bits),
        "centroids": {str(k): v.tolist() for k, v in books.items()},
    }
    parts = [{"sha256": str(i)} for i in range(len(bits))]
    (tmp_path / "manifest.json").write_text(json.dumps({"config": config, "parts": parts}))
    reference = []
    for i, b in enumerate(bits):
        signs = torch.randint(2, (128,), dtype=torch.int8, generator=rng) * 2 - 1
        rows, _ = table._fit(torch.randn(7, 128, generator=rng), signs, b, books.get(b))
        # table._decode is covered independently by the C++ NGram::row parity tests.
        reference.append(table._decode(rows, b, signs, books.get(b)).float())
        if i != 3:  # No lookup in this shard, no file needed by the gather.
            save_file(
                {"rows": rows.numpy(), "signs": signs.numpy()},
                tmp_path / f"{i:03d}-{i}.safetensors",
            )
    ids = torch.tensor([0, 6, 7, 13, 20])
    with torch.inference_mode():
        actual = replay._lookup(tmp_path, ids, table.FORMAT)
    assert torch.equal(actual, torch.cat(reference)[ids])
    with pytest.raises(ValueError, match="addresses"):
        replay._lookup(tmp_path, torch.tensor([28]), table.FORMAT)


def test_table_route_requires_supported_verified_bindings():
    bindings = {"RQ4_NGRAM_DIR": ".", "RQ4_NGRAM_SHA256": "f" * 64}
    assert replay.table_encoding(bindings) == replay.mixed.FORMAT
    assert replay.table_encoding(dict(bindings, RQ4_DENSE17="trellis10")) == "trellis10"
    for extra in ({"RQ4_DENSE17": "mixed"}, {"RQ4_SPARSE_PLE": "1"}, {"RQ4_HOT_FILE": "path"}):
        with pytest.raises(ValueError):
            replay.table_encoding({**bindings, **extra})


def test_ggml_dequantizes_synthetic_blocks_and_selected_embedding_rows(monkeypatch):
    libs = list(_LLAMA.glob("build*/bin/libggml-base.*"))
    if not libs or not (_LLAMA / "gguf-py").is_dir():
        pytest.skip("Optional pinned GGML build absent")
    monkeypatch.syspath_prepend(str(_LLAMA / "gguf-py"))
    import gguf

    dec = replay.Decoder(libs[0])
    kind = gguf.GGMLQuantizationType
    q = np.zeros((3, 34), np.uint8)
    q[:, :2] = np.array([1, 2, 4], dtype="<f2").view("u1").reshape(3, 2)
    q[:, 2:] = np.arange(-16, 16, dtype="i1").view("u1")
    tensor = SimpleNamespace(tensor_type=kind.Q8_0, shape=(32, 3), data=q, name="test")
    x = dec(tensor, np.array([2, 0]))
    assert torch.equal(x, torch.tensor([4, 1])[:, None] * torch.arange(-16, 16))
    tensor.data = q[:, :33]
    with pytest.raises(ValueError, match="packed length"):
        dec(tensor)


def test_both_verifies_native_selection_before_loading_and_splits_one_pass(tmp_path, monkeypatch):
    def checksum(path, obj):
        path.write_text(json.dumps(obj))
        return replay.sha(path)

    model = tmp_path / "sealed"
    model.mkdir()
    top = model / "manifest.json"
    body = "d" * 64
    digest = checksum(top, {"backbone": {"sha256": body}})
    data = SimpleNamespace(RECORDS={"final": "a" * 64}, DOCUMENTS={"final": 2})
    identity = {
        "role": "candidate",
        "kind": "hybrid",
        "manifest_sha256": digest,
        "body_sha256": body,
        "artifact_bytes": top.stat().st_size,
        "tokenizer_sha256": replay.stock.TOKENIZER,
        "token_map_sha256": replay.stock.VOCAB_MAP,
    }
    lock = {
        "identity": identity,
        "records_sha256": data.RECORDS["final"],
        "documents": 2,
        "strict_limit_percent": 2.0,
        "limit_bytes": 12_000_000_000,
        "development_receipt": "b" * 64,
    }
    selection = tmp_path / "selected.json"
    pin = checksum(selection, lock)
    seen, results = [], {}

    def load(path, split):
        seen.append(split)
        return [{"ids": [i, i + 1]} for i in ([0] if split == "dev" else [1, 2])]

    def save(dest, split, ids, nll, details):
        assert dest.name == split and dest.is_dir()
        assert details["native_selection_sha256"] == pin
        assert details["native_development_receipt"] == "b" * 64
        results[split] = ids[:, 0].tolist(), nll[:, 0].tolist()
        return split

    data.load = load
    monkeypatch.setattr(replay, "_engine", lambda _: SimpleNamespace(data=data, save_scores=save))
    calls = []

    class Fake:
        layers = 1
        digest = "a" * 64
        mode = "confidence-v1"

        def __init__(self, cache, model, digest, ggml, rows):
            self.ids = replay._REF._inputs(rows)

        def inputs(self, split):
            return list(self.ids), self.ids

    def advance(source, index, docs, hidden):
        calls.append((index, len(docs)))
        return hidden

    monkeypatch.setattr(replay, "HybridSource", Fake)
    monkeypatch.setattr(replay._REF, "_advance", advance)
    monkeypatch.setattr(replay, "losses", lambda source, hidden, docs: hidden[:, 1:].float())
    for fn in ["get_device_name", "reset_peak_memory_stats", "max_memory_allocated"]:
        monkeypatch.setattr(torch.cuda, fn, lambda: 0)
    args = {
        "cache": tmp_path,
        "model": model,
        "digest": digest,
        "ggml": top,
        "records": tmp_path,
        "split": "both",
        "dataset": "blind",
        "output": tmp_path / "scores",
        "selection": selection,
    }
    with pytest.raises(ValueError, match="checksum"):
        replay.score(**args, selection_sha256="e" * 64)
    bad = tmp_path / "bad.json"
    with pytest.raises(ValueError, match="frozen"):
        replay.score(
            **{**args, "selection": bad}, selection_sha256=checksum(bad, {**lock, "documents": 3})
        )
    assert seen == [] and not args["output"].exists()
    assert replay.score(**args, selection_sha256=pin) == {"dev": "dev", "final": "final"}
    assert calls == [(0, 3)] and seen == ["dev", "final"]
    assert results == {"dev": ([0], [1]), "final": ([1, 2], [2, 3])}
