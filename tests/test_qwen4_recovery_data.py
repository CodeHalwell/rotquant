"""Reproducible Qwen4 recovery partitions with no cross-document leakage."""

import json
from types import SimpleNamespace

import pytest

from scripts import qwen4_recovery_data as data


def _line(text, url=None):
    return json.dumps({"text": text, "url": url or text}).encode()


def test_prescribed_roles_are_on_separate_new_shards():
    assert data.DOCUMENTS == {"train": 64, "dev": 32, "final": 256}
    assert data.LABELS == {"train": "calibration", "dev": "validation", "final": "test"}
    new = {data._shard(split) for split in data.DOCUMENTS}
    assert len(new) == 3
    assert new.isdisjoint({data.base.SHARD, data.second.SHARD, data._shard("archive")})
    assert len(set(data.RECORDS.values())) == 3


def test_selection_rejects_early_and_cross_split_matches_beyond_128(monkeypatch):
    monkeypatch.setattr(data, "FIRST", {"train": 1, "dev": 3, "final": 7})
    monkeypatch.setattr(data, "DOCUMENTS", dict.fromkeys(data.DOCUMENTS, 1))
    sources = {
        "short": list(range(511)),
        "prior": list(range(512)),
        "train": list(range(1000, 1512)),
        "dev": list(range(2000, 2512)),
        "final": list(range(3000, 3512)),
        "match-train": list(range(4000, 4499)) + list(range(1499, 1512)),
        "match-dev": list(range(5000, 5499)) + list(range(2499, 2512)),
    }

    def encode(value, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=sources[value] if isinstance(value, str) else value)

    def decode(ids, *, skip_special_tokens):
        assert skip_special_tokens and len(ids) == 512
        return ids

    codec = SimpleNamespace(encode=encode, decode=decode)
    history = {0: sources["prior"]}
    excluded, urls = {0, 1}, {"old-url"}

    def select(split, skip, *lines):
        raw = [b"ignored"] * skip + list(lines)
        rows, rejected = data._select(split, raw, codec, codec, history, excluded, urls)
        assert rows == [
            {"row": len(raw) - 1, "split": data.LABELS[split], "ids": sources[split][:128]}
        ]
        return rejected

    assert select("train", 1, b"excluded", _line("short"), _line("prior"), _line("train")) == {
        "previous_row_label": 1,
        "short": 1,
        "shared_span": 1,
    }
    assert select(
        "dev", 3, _line("dev", "old-url"), b"already selected", _line("match-train"), _line("dev")
    ) == {"duplicate_url": 1, "previous_row_label": 1, "shared_span": 1}
    assert select("final", 7, _line("final", "dev"), _line("match-dev"), _line("final")) == {
        "duplicate_url": 1,
        "shared_span": 1,
    }
    assert set(history) == {0, 4, 6, 9}
    assert all(len(ids) == 512 for ids in history.values())
    with pytest.raises(ValueError, match="Insufficient"):
        data._select("final", [b"ignored"] * 7, codec, codec, history, excluded, urls)


def test_load_verifies_only_requested_partition(tmp_path, monkeypatch):
    roles = ("train", "dev", "final")
    rows = [
        {"row": data.FIRST["train"] + i, "split": "calibration", "ids": list(range(i, i + 128))}
        for i in range(data.DOCUMENTS["train"])
    ]
    raw = data.base.confirm._canonical(rows)
    monkeypatch.setitem(data.RECORDS, "train", data.base.fresh._sha(raw))
    path = tmp_path / "records.json"
    path.write_bytes(raw)
    assert data.load(path, "train") == rows
    for split in roles[1:]:
        with pytest.raises(ValueError, match="digest"):
            data.load(path, split)
    with pytest.raises(ValueError, match="Expected"):
        data.load(path, "any")
    with pytest.raises(ValueError, match="unordered"):
        data._validate(rows[::-1], "train")
    rows[0]["ids"][0] = True
    with pytest.raises(ValueError, match="Invalid"):
        data._validate(rows, "train")
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="digest"):
        data.load(path, "train")


def test_cached_prefix_is_pinned_and_never_replaced(tmp_path, monkeypatch):
    folder = tmp_path / "dev"
    folder.mkdir()
    path = folder / "shard-prefix.bin"
    path.write_bytes(b"wrong shard")

    def forbidden(*args, **kwargs):
        pytest.fail("Did not expect a request for a cached prefix")

    monkeypatch.setattr(data, "urlopen", forbidden)
    with pytest.raises(ValueError, match="Wrong C4 prefix"):
        data._prefix(tmp_path, "dev")
    assert path.read_bytes() == b"wrong shard"
    seal = folder / "seal.json"
    digest = data._freeze(seal, {"value": 1})
    assert digest == data._freeze(seal, {"value": 1})
    with pytest.raises(FileExistsError):
        data._freeze(seal, {"value": 2})


def test_prior_holdout_requires_matching_raw_text(tmp_path, monkeypatch):
    (tmp_path / "shard-prefix.bin").touch()
    fixture = SimpleNamespace(
        SHARD="first",
        PREFIX_SHA="checksum",
        load=lambda path: [{"row": 0, "ids": list(range(128))}],
    )
    monkeypatch.setattr(data.base, "_prefix", lambda *a, **kw: [_line("changed")])
    monkeypatch.setattr(data.base, "_eligible", lambda *a: [2] * 512)
    with pytest.raises(ValueError, match="did not match"):
        list(data._holdout(tmp_path, fixture, None, None))
