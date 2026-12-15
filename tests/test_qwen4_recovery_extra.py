"""Additional holdouts must never silently use the original recovery inputs."""

import json

import pytest
import torch

from scripts import qwen4_recovery_data as original
from scripts import qwen4_recovery_eval as original_eval
from scripts import qwen4_recovery_extra as extra
from scripts import qwen4_recovery_teacher as original_teacher


def test_replays_prior_partitions_before_new_selection(monkeypatch, tmp_path):
    seen = []
    state = (None, None, {}, set(), set())
    monkeypatch.setattr(original, "_history", lambda *args: state)
    monkeypatch.setattr(original, "_prefix", lambda root, split: split)

    def select(split, lines, *args):
        assert lines == split and args[2] is state[2] and args[4] is state[4]
        return [split], {}

    monkeypatch.setattr(original, "_select", select)
    monkeypatch.setattr(original, "_validate", lambda rows, split: seen.append((rows, split)))
    paths = (None, None, tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError, match="shard-prefix"):
        extra._history(*paths)
    for name in ("holdout", "holdout15", *original.SHARDS):
        (tmp_path / name).mkdir()
        (tmp_path / name / "shard-prefix.bin").touch()
    assert extra._history(*paths) is state
    assert seen == [([s], s) for s in ("train", "dev", "final")]
    with pytest.raises(FileExistsError):
        extra.prepare(*paths, tmp_path)


def test_isolated_teacher_and_candidate_share_the_new_pins(tmp_path):
    old = original.RECORDS.copy()
    teacher = extra._runtime("teacher")
    engine = extra._runtime("score")
    assert teacher.data.RECORDS == engine.data.RECORDS == extra.RECORDS
    assert set(old.values()).isdisjoint(teacher.data.RECORDS.values())
    assert original_teacher.data is original_eval.data is original
    assert original_eval.save_scores is original_teacher.save_scores
    assert engine.data.FIRST == {"dev": 4608, "final": 6144}
    assert engine.data.DOCUMENTS == {"dev": 32, "final": 256}
    for split, count in engine.data.DOCUMENTS.items():
        ids = torch.arange(count * 128).reshape(count, 128)
        losses = torch.ones(count, 127)
        folder = tmp_path / split
        folder.mkdir()
        pin = teacher.save_scores(
            folder,
            split,
            ids,
            losses,
            {"role": "original", "source_sha256": engine.ref.speed.SOURCE},
        )
        saved, _ = engine._read(folder, split, "original", ids, pin)
        assert torch.equal(saved, losses)
        with pytest.raises(ValueError, match="Wrong scores"):
            original_eval._read(folder, split, "original", ids, pin)
        trial = folder / "candidate"
        trial.mkdir()
        engine.save_scores(trial, split, ids, losses, {"role": "candidate"})
        receipt = json.loads((trial / "manifest.json").read_bytes())
        assert receipt["records_sha256"] == extra.RECORDS[split]
    assert original.RECORDS == old
