"""Prespecified C4 selection, immutable input pairing and document-level uncertainty."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from scripts import qwen4_unseen as holdout


def _line(text, url=None):
    return json.dumps({"text": text, "url": url or text}).encode()


def test_first_eligible_with_prior_and_within_holdout_exclusions(monkeypatch):
    monkeypatch.setattr(holdout, "FIRST", 1)
    monkeypatch.setattr(holdout, "DOCUMENTS", 2)
    source = {
        "short": list(range(511)),
        "prior": list(range(500, 1012)),
        "one": list(range(1100, 1612)),
        # The match is after the 128-token prefix. Still reject the row.
        "overlap": list(range(2000, 2499)) + list(range(1100, 1113)),
        "two": list(range(3000, 3512)),
    }

    def encode(text, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=source[text] if isinstance(text, str) else text)

    codec = SimpleNamespace(encode=encode, decode=lambda tokens, skip_special_tokens: tokens)
    lines = [
        b"skip",
        _line("short"),
        _line("prior"),
        _line("one"),
        _line("two", "one"),
        _line("overlap"),
        _line("two"),
        _line("two"),
        b"stop",
    ]
    rows, rejected = holdout._select(lines, codec, codec, {4: list(range(513))}, {6})
    assert [r["row"] for r in rows] == [3, 7]
    assert rows[1]["ids"] == source["two"][:128]
    assert rejected == {"short": 1, "shared_span": 2, "previous_row_label": 1, "duplicate_url": 1}
    with pytest.raises(ValueError, match="Insufficient"):
        holdout._select(lines[:7], codec, codec, {4: list(range(513))}, {6})


def test_shared_span_ignores_collisions_between_historical_rows():
    history = {0: list(range(500)), 1: list(range(500))}
    rows = [{"ids": list(range(492, 620))}, {"ids": list(range(615, 743))}]
    assert holdout._shared(history, rows) == 8
    assert holdout._shared({}, rows) == 5


def test_frozen_input_rejects_mutation_and_reordering(tmp_path, monkeypatch):
    rows = [
        {"row": holdout.FIRST + i, "split": "test", "ids": list(range(i, i + 128))}
        for i in range(holdout.DOCUMENTS)
    ]
    raw = holdout.confirm._canonical(rows)
    monkeypatch.setattr(holdout, "RECORDS", holdout.fresh._sha(raw))
    path = tmp_path / "records.json"
    path.write_bytes(raw)
    assert holdout.load(path) == rows
    with pytest.raises(ValueError, match="ordered"):
        holdout._validate(rows[::-1])
    rows[0]["ids"][0] += 10
    with pytest.raises(ValueError, match="digest"):
        holdout._validate(rows)
    path.write_bytes(holdout.confirm._canonical(rows))
    with pytest.raises(ValueError, match="digest"):
        holdout.load(path)


def test_percent_change_direction_and_paired_interval():
    original = torch.full((128, 127), 2.0)
    candidate = original.clone()
    candidate[:64] += 0.2
    candidate[64:] -= 0.18
    result = holdout.paired(original, candidate)
    assert result["targets"] == 16256
    assert result["documents"] == 128
    assert result["ppl_change_percent"] == pytest.approx(100 * math.expm1(0.01), abs=1e-5)
    assert result["point_below_2_percent"] and not result["upper_95_below_2_percent"]
    assert result["paired_bootstrap"]["unit"] == "document"
    assert result == holdout.paired(original, candidate)
    assert holdout.paired(original, original)["upper_95_below_2_percent"]
    assert not holdout.paired(original, original + 0.03)["point_below_2_percent"]
    json.dumps(result, allow_nan=False)


def test_invalid_or_incomplete_scores_fail():
    source = torch.ones(128, 127)
    for candidate in (
        source.to(torch.float16),
        source[1:],
        source[:, 1:],
        -source,
        source * math.nan,
    ):
        with pytest.raises(ValueError):
            holdout.paired(source, candidate)
