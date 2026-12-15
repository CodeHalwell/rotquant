"""Frozen token identities, split GGUF authentication and causal alignment."""

import hashlib
import io
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from scripts import qwen4_unsloth as gg


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def test_reference_requires_identical_rows_and_order(tmp_path, monkeypatch):
    ids = torch.arange(gg.DOCS * gg.WIDTH).view(gg.DOCS, gg.WIDTH)
    nll = torch.ones(gg.DOCS, gg.WIDTH - 1)
    path = tmp_path / "teacher.safetensors"
    save_file({"input_ids": ids, "nll": nll}, path)
    monkeypatch.setattr(gg, "TEACHER", gg.sha(path))
    records = [{"split": "calibration", "ids": [99], "row": 5}]
    records.extend({"split": "test", "ids": r.tolist(), "row": i} for i, r in enumerate(ids))
    lock = {
        "teacher": {"sha256": gg.TEACHER, "targets": nll.numel(), "ppl": math.e},
        "records": records,
    }
    lockfile = tmp_path / "lock.json"
    lockfile.write_text(json.dumps(lock))
    monkeypatch.setattr(gg, "LOCK", gg.sha(lockfile))
    inputs, teacher, rows = gg._reference(tmp_path)
    assert torch.equal(inputs, ids)
    assert torch.equal(teacher, nll)
    assert rows == list(range(8))
    records[1], records[2] = records[2], records[1]
    lockfile.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="pinned"):
        gg._reference(tmp_path)
    monkeypatch.setattr(gg, "LOCK", gg.sha(lockfile))
    with pytest.raises(ValueError, match="token IDs"):
        gg._reference(tmp_path)


def test_shared_shard_hardlink_and_digest_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(gg, "FIRST", {"a": (1, _digest(b"a")), "b": (1, _digest(b"b"))})
    monkeypatch.setattr(gg, "SECOND", (4, _digest(b"same")))
    for name in gg.FIRST:
        (tmp_path / name).mkdir()
        (tmp_path / gg._name(name, 1)).write_bytes(name.encode())
    common = tmp_path / gg._name("a", 2)
    common.write_bytes(b"same")
    receipt = gg._shards(tmp_path, "b")
    assert (tmp_path / gg._name("b", 2)).samefile(common)
    assert sum(s["bytes"] for s in receipt) == 5
    common.write_bytes(b"oops")
    with pytest.raises(ValueError, match="unauthenticated"):
        gg._shards(tmp_path, "b")


def test_map_matches_all_assigned_ids_plus_padding(tmp_path, monkeypatch):
    source = tmp_path / "tokenizer.json"
    obj = {"model": {"vocab": {"a": 0, "ü": 1}}, "added_tokens": [{"id": 2, "content": "x"}]}
    source.write_text(json.dumps(obj))
    target = tmp_path / "tokens.bin"
    expected = b"".join(
        len(t).to_bytes(8, "little") + t for t in (b"a", "ü".encode(), b"x", b"[PAD3]")
    )
    monkeypatch.setattr(gg, "TOKENIZER", gg.sha(source))
    monkeypatch.setattr(gg, "VOCAB", 4)
    monkeypatch.setattr(gg, "VOCAB_MAP", _digest(expected))
    assert gg._token_map(source, target) == 3
    assert target.read_bytes() == expected
    monkeypatch.setattr(gg, "VOCAB_MAP", _digest(expected[::-1]))
    with pytest.raises(ValueError, match="Token map"):
        gg._token_map(source, tmp_path / "mismatch")


def test_bytes_score_every_next_token_without_cross_document_target(monkeypatch):
    monkeypatch.setattr(gg, "WIDTH", 4)
    monkeypatch.setattr(gg, "VOCAB", 6)
    ids = torch.tensor([[1, 3, 2, 4], [0, 2, 4, 5]])
    logits = torch.arange(36, dtype=torch.float32).view(2, 3, 6) / 5
    wire = logits.numpy().tobytes()
    nll = gg._losses(io.BytesIO(wire), ids)
    expected = -logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(nll, expected)
    for bad in (wire[:-1], wire + b"0", torch.full_like(logits, torch.nan).numpy().tobytes()):
        with pytest.raises(RuntimeError):
            gg._losses(io.BytesIO(bad), ids)


def test_extra_set_is_frozen_and_disjoint_from_test_and_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(gg, "WIDTH", 3)
    frozen = [{"row": i, "split": "test", "ids": [i, 0, 1]} for i in range(16)]
    path = tmp_path / "extra.json"
    path.write_text(json.dumps(frozen))
    digest = _digest(json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode())
    monkeypatch.setattr(gg, "EXTRA", digest)
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"records": [{"row": 42, "ids": [4, 5, 6]}]}))
    ids, order = gg._extra(path, tmp_path)
    assert ids.shape == (16, 3) and ids.dtype == torch.long
    assert order == ids[:, 0].tolist() == list(range(16))
    for duplicate in ({"row": 0, "ids": [7, 7, 7]}, {"row": 42, "ids": [3, 0, 1]}):
        lock.write_text(json.dumps({"records": [duplicate]}))
        with pytest.raises(ValueError, match="disjoint"):
            gg._extra(path, tmp_path)
    path.write_text(json.dumps(frozen[::-1]))
    with pytest.raises(ValueError, match="Unexpected extra"):
        gg._extra(path, tmp_path)
