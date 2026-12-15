"""Checks for the blind Qwen4 split, independent of any checkpoint or GPU."""

import json
import sys

import numpy as np
import pytest

from scripts import qwen4_recovery_blind as blind


def test_training_spans_are_exact_and_cannot_join_adjacent_documents():
    ids = np.arange(26, dtype="<u4")
    docs = [ids[:13], ids[13:]]
    assert blind._longest(docs, [{"ids": ids[1:14]}]) == 12
    assert blind._longest(docs, [{"ids": ids[13:]}]) == 13
    assert not set(blind._spans(ids[:12]))
    assert list(blind._spans(ids[:13])) == [ids[:13].tobytes()]


def test_excludes_full_training_text_and_prior_split_before_truncation(monkeypatch):
    prior = list(range(512))
    train = list(range(1000, 2400))
    accepted = list(range(3000, 3512))
    candidate = list(range(4000, 4512))
    texts = {
        "training-span": candidate[:-13] + train[-13:],
        "prior-span": candidate[:-13] + prior[-13:],
        "accepted": accepted,
        "dev-span": candidate[:-13] + accepted[-13:],
        "final": candidate,
    }
    monkeypatch.setattr(blind, "FIRST", {"dev": 0, "final": 0})
    monkeypatch.setattr(blind, "DOCUMENTS", {"dev": 1, "final": 1})
    monkeypatch.setattr(
        blind.original.base, "_eligible", lambda item, before, after: texts[item["text"]]
    )
    state = None, None, {0: prior}, {0}, {"previous"}
    training = {"training-url"}, set(blind._spans(train))
    lines = [
        json.dumps({"text": key, "url": key})
        for key in ("zero", "previous", "training-url", "training-span", "prior-span", "accepted")
    ]
    rows, rejected = blind._select("dev", lines, state, *training)
    assert rejected == {
        "previous_row_label": 1,
        "duplicate_url": 1,
        "training_url": 1,
        "training_span": 1,
        "shared_span": 1,
    }
    assert rows == [{"row": 5, "split": "validation", "ids": accepted[:128]}]
    assert state[2][5] == accepted
    trial = [lines[0], json.dumps({"text": "dev-span", "url": "other"})]
    with pytest.raises(ValueError, match="Not enough"):
        blind._select("final", trial, state, *training)
    trial.append(json.dumps({"text": "final", "url": "new"}))
    rows, rejected = blind._select("final", trial, state, *training)
    assert rejected["shared_span"] == 1 and rows[0]["ids"] == candidate[:128]


def test_teacher_and_scorer_read_same_sized_windows_with_isolated_pins(monkeypatch, tmp_path):
    assert set(blind.RECORDS.values()).isdisjoint(blind.original.RECORDS.values())
    assert set(blind.RECORDS.values()).isdisjoint(blind.extra.RECORDS.values())
    assert blind.DOCUMENTS == {"dev": 64, "final": 512}
    for split, size in blind.DOCUMENTS.items():
        rows = [
            {
                "ids": list(range(i, i + 128)),
                "row": blind.FIRST[split] + i,
                "split": blind.original.LABELS[split],
            }
            for i in range(size)
        ]
        raw = blind.original.base.confirm._canonical(rows)
        monkeypatch.setitem(blind.RECORDS, split, blind.original.base.fresh._sha(raw))
        folder = tmp_path / split
        folder.mkdir()
        path = folder / "records.json"
        path.write_bytes(raw)
        teacher = blind._runtime("teacher")
        engine = blind._runtime("score")
        assert teacher.data.load(path, split) == rows
        assert engine._inputs(tmp_path, split).shape == (size, 128)
        assert engine.save_scores.__globals__["data"] is engine.data
        assert teacher.save_scores.__globals__["data"] is teacher.data
        with pytest.raises(ValueError, match="digest"):
            blind.extra._data().load(path, split)
        path.write_bytes(raw + b" ")
        with pytest.raises(ValueError, match="digest"):
            engine._inputs(tmp_path, split)
    assert blind.original.DOCUMENTS["final"] == 256
    assert blind.extra._data().DOCUMENTS["dev"] == 32
    with pytest.raises(FileExistsError):
        blind.prepare(None, None, None, None, tmp_path)


@pytest.mark.parametrize("action", ["prepare", "teacher", "score", "lock", "compare"])
def test_cli_recognises_every_stage(monkeypatch, action):
    monkeypatch.setattr(sys, "argv", ["qwen4_recovery_blind", action, "--help"])
    with pytest.raises(SystemExit) as code:
        blind.main()
    assert code.value.code == 0
