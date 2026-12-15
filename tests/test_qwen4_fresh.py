"""Reproduce fresh Qwen4 split selection on a tiny offline C4-shaped archive."""

import json
import zipfile

import pytest

pytest.importorskip("safetensors")

from scripts import qwen4_fresh as fresh


def _records(rows, split):
    return [{"row": i, "split": split, "ids": [79 - i] * 128} for i in rows]


@pytest.fixture
def records(monkeypatch):
    old = _records(range(8), "calibration") + _records(range(24, 32), "test")
    extra = _records(range(32, 48), "test")
    train = _records(range(8, 24), "calibration")
    test = _records(range(48, 80), "test")
    digest = fresh.confirm._digest
    monkeypatch.setattr(fresh.confirm, "ORIGINAL", digest(old))
    monkeypatch.setattr(fresh.confirm, "EXTRA", digest(extra))
    monkeypatch.setattr(fresh, "CALIBRATION", digest(train))
    monkeypatch.setattr(fresh, "TEST", digest(test))
    monkeypatch.setattr(fresh, "FRESH", digest(train + test))
    return train + test


def test_rebuilds_original_receipts_and_retokenizes_fresh_rows(tmp_path, monkeypatch, records):
    tokenizers = pytest.importorskip("tokenizers")

    def codec(invert):
        vocab = {f"w{i}": 79 - i if invert else i for i in range(80)}
        tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab))
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
        return tokenizer.to_str().encode()

    docs = {}
    for key, start, end in [
        ("calibration", 0, 24),
        ("test", 24, 48),
        ("recovery_validation", 48, 56),
        ("recovery_selection", 56, 64),
        ("selection", 64, 80),
    ]:
        docs[key] = [
            {"domain": "c4", "source_row": i, "input_ids": [i] * 512} for i in range(start, end)
        ]
    raw = json.dumps({"documents": docs, "model_revision": "fixture"}).encode()
    source, target = codec(False), codec(True)
    for name, value in (("DATA", raw), ("SOURCE_TOKENIZER", source), ("TOKENIZER", target)):
        monkeypatch.setattr(fresh.prep, name, fresh._sha(value))
    archive, tokenizer, out = tmp_path / "inputs.zip", tmp_path / "tokenizer.json", tmp_path / "out"
    with zipfile.ZipFile(archive, "x") as z:
        z.writestr("data.json", raw)
        z.writestr("qwen/tokenizer.json", source)
    tokenizer.write_bytes(target)
    assert fresh.prepare(archive, tokenizer, out) == records
    path = out / "fresh.json"
    assert fresh.load(path) == records
    info = json.loads((out / "fresh.provenance.json").read_bytes())
    assert info["unique_rows_and_windows"] == 80
    assert info["longest_shared_span_tokens"] == 0
    assert info["test_targets"] == 4064
    assert info["fresh_sha256"] == fresh._sha(path.read_bytes())
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="file digest"):
        fresh.load(path)
    with pytest.raises(FileExistsError):
        fresh.prepare(archive, tokenizer, out)
    assert path.read_bytes() == b"[]"
    tokenizer.write_bytes(source)
    with pytest.raises(ValueError, match="tokenizer digest"):
        fresh.prepare(archive, tokenizer, out)


def test_overlap_and_wrong_partition_are_rejected(records):
    fresh.validate(records)
    with pytest.raises(ValueError, match="source rows"):
        fresh.validate(records, [records[0]])
    with pytest.raises(ValueError, match="token windows"):
        fresh.validate(records, [{**records[-1], "row": 999}])
    with pytest.raises(ValueError, match="calibration"):
        fresh.validate(records[::-1])
    records[0]["ids"][0] = False
    with pytest.raises(ValueError, match="128-token"):
        fresh.validate(records)
    records[0]["ids"][0] = 9
    with pytest.raises(ValueError, match="record digest"):
        fresh.validate(records)


def test_longest_phrase_ignores_repetition_inside_one_window():
    docs = [{"ids": [1, 2, 3, 1, 2, 3, 1]}, {"ids": [5, 1, 2, 3, 4]}]
    assert fresh._longest_shared(docs) == 3
