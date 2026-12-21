"""Causal Glimmer hidden drafting, training alignment and measurement integrity."""

import ctypes
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import glimmer_command as command
from scripts import glimmer_hidden as hidden
from scripts import glimmer_hidden_ceiling as ceiling
from scripts import glimmer_hidden_fit as fit
from scripts import glimmer_hidden_horizon as horizon
from scripts import glimmer_hidden_report as report
from scripts import glimmer_spec as spec

ROOT = Path("research/results/glimmer_hidden_2026_12_20")


def test_training_targets_are_shifted_one_past_the_committed_token():
    row = {"trace": [[x, [x], [0]] for x in (4, 5, 6, 5)]}
    classes, labels = fit.labels([row])
    assert classes.tolist() == [5, 6]
    assert classes[labels.argmax(1)].tolist() == [5, 6, 5]


def test_nearest_state_uses_already_committed_successors_only():
    keys = np.asarray([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
    assert hidden.neighbors(keys[:1], [99, 50], 1) == {}
    seen = hidden.neighbors(keys, [99, 50, 42, 50], 1)
    assert seen[42][:2] == [1, 1] and 99 not in seen
    with pytest.raises(ValueError, match="sync"):
        hidden.neighbors(keys, [99, 50, 42], 1)


def test_hidden_rows_are_copied_before_the_next_dispatch():
    v = torch.arange(4 * hidden.DIM, dtype=torch.float32).view(4, hidden.DIM)
    step = SimpleNamespace(batch=4, y=v, mid=v + 1)
    step.y[2:] = float("nan")
    out = hidden.vectors(step, 2, (36, 52))
    v.zero_()
    assert out.shape == (2, 2, hidden.DIM) and np.isfinite(out).all()
    assert out[1, :, 0].tolist() == [hidden.DIM + 1, hidden.DIM]
    with pytest.raises(ValueError, match="prefix"):
        hidden.vectors(step, 5, (52,))


def test_shared_read_requires_completion_and_checks_exact_bytes(monkeypatch):
    step = SimpleNamespace(
        program=1,
        completed=False,
        checked_hidden=False,
        batch=2,
        y=torch.ones((2, hidden.DIM), dtype=torch.float32),
        mid=None,
        bridge=SimpleNamespace(gc_read_hidden=lambda *_: -2),
    )
    monkeypatch.setattr(command, "pointer", lambda x: x.data_ptr())
    read = command.Native.read_hidden
    with pytest.raises(ValueError, match="Invalid hidden read"):
        read(step, 1, (52,))
    step.completed = True
    with pytest.raises(ValueError, match="Missing hidden buffer"):
        read(step, 1, (36,))
    fallback = read(step, 1, (52,))
    assert fallback.shape == (1, 1, hidden.DIM) and not step.checked_hidden

    def corrupt(program, mid, last, count, dst, size):
        ctypes.memset(dst, 0, size)
        return 0

    step.bridge.gc_read_hidden = corrupt
    with pytest.raises(RuntimeError, match="mismatch"):
        read(step, 1, (52,))
    assert not step.checked_hidden

    def copy(program, mid, last, count, dst, size):
        ctypes.memmove(dst, last, size)
        return 0

    step.bridge.gc_read_hidden = copy
    direct = read(step, 1, (52,))
    step.y.zero_()
    assert step.checked_hidden and np.array_equal(direct, fallback)


@pytest.mark.parametrize("limit", [1, 2, 3, 5, 8, 12])
def test_rollback_never_exposes_rejected_hidden_rows(limit):
    truth = [2, 3, 4, 7, 8, 9, 8, 1]
    history = []

    class Verifier:
        def __call__(self, token, pos):
            width = len(token) if isinstance(token, list) else 1
            self.rows = [truth[pos + i] if pos + i < len(truth) else 0 for i in range(width)]
            logits = torch.zeros(width, 10)
            for i, t in enumerate(self.rows):
                logits[i, t] = 1
            return logits

    step = Verifier()

    def observe(source, count):
        history.extend(source.rows[:count])

    def propose(ids, start, width, remaining):
        assert history == ids[start:]
        return [3, 6, 7] if remaining >= 4 else [6]

    result, rounds = spec.decode(
        dict.fromkeys([1, 2, 4], step),
        [0],
        limit,
        (1,),
        2,
        time.perf_counter(),
        lambda: None,
        proposer=propose,
        observe=observe,
    )
    assert result == truth[:limit]
    row = {"rounds": rounds, "hidden_layers": [52], "limit": limit}
    assert report.observation_times(row, [52]) >= 0
    if limit >= 8:
        assert rounds[1]["accepted"] == 1 and rounds[2]["hidden_rows"] == 2
        rounds[2]["hidden_rows"] = 4
        with pytest.raises(ValueError, match="unverified"):
            report.observation_times(row, [52])


def test_fresh_history_per_chat_and_corrupt_artifact(tmp_path):
    meta = json.loads((ROOT / "both.json").read_bytes())
    model = hidden.Hidden.load(ROOT / "both.json", meta["sha256"], None)
    a, b = model.session(), model.session()
    a.append(np.ones((2, 2, hidden.DIM), dtype=np.float32))
    assert a.used == 2 and b.used == 0 and b.state is None
    with pytest.raises(ValueError, match="Missing verified"):
        a.predict([2, 3, 4], 0)
    with pytest.raises(ValueError, match="Invalid hidden"):
        b.append(np.full((1, 2, hidden.DIM), np.inf))
    with pytest.raises(ValueError, match="Incompatible"):
        hidden.Hidden.load(ROOT / "both.json", "other", None)
    (tmp_path / "both.json").write_text(json.dumps(meta))
    (tmp_path / "fallback.json").write_bytes((ROOT / "fallback.json").read_bytes())
    (tmp_path / "both.npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        hidden.Hidden.load(tmp_path / "both.json", meta["sha256"], None)


def test_model_chosen_on_disjoint_development_chats():
    scores = report.training(ROOT)
    assert set(scores) == {"middle", "final", "both"}
    for value in scores.values():
        assert value["positions"] == 892
        assert value["policy"]["accepted"] > 0
    assert min(scores, key=lambda k: scores[k]["estimated_seconds"]) == "both"


def test_resume_requires_matching_contiguous_pairs(tmp_path):
    study = report.study
    refs = study.references()
    models = study.settings(ROOT, report.base.read(ROOT, "capture")["sha256"], None)
    out = tmp_path / "shared.json"
    args = (out, models, refs, False, True)
    code = tmp_path / "shared.code.json"
    code.write_bytes((ROOT / code.name).read_bytes())
    with pytest.raises(ValueError, match="unexpected saved"):
        study.completed(*args, resume=True)
    story = tmp_path / "shared.story.json"
    story.write_bytes((ROOT / story.name).read_bytes())
    saved = study.completed(*args, resume=True)
    assert [r["name"] for r in saved] == ["story", "code"]
    with pytest.raises(FileExistsError):
        study.completed(*args, resume=False)
    saved[1]["state"]["draft_sha256"] = "other"
    code.write_text(json.dumps(saved[1]))
    with pytest.raises(ValueError, match="drift"):
        study.completed(*args, resume=True)


def test_partial_report_does_not_claim_a_finished_dialogue(tmp_path):
    for path in ROOT.iterdir():
        if path.name in ("shared.json", "shared.turn2.json"):
            continue
        (tmp_path / path.name).symlink_to(path.resolve())
    proof = report.verify(tmp_path, partial=True)
    assert not proof["complete"] and proof["missing"] == ["turn2"]
    for arm in ("state", "token"):
        assert "dialogue" not in proof[arm] and "all" not in proof[arm]
        assert proof[arm]["completed"]["tokens"] == 2339
        assert proof[arm]["four"]["tokens"] == 1404
        assert all(row["matches_baseline"] for row in proof[arm]["chats"].values())
    assert 0 < proof["state"]["four"]["hidden_seconds"] < proof["state"]["four"]["draft_seconds"]
    assert proof["token"]["four"]["hidden_seconds"] == 0
    row = report.base.read(tmp_path, "shared.code")["state"]
    row["shared_hidden_widths"] = []
    with pytest.raises(ValueError, match="unverified"):
        report.check_shared(row)
    with pytest.raises(FileNotFoundError):
        report.verify(tmp_path)


def test_paired_chats_and_uninterrupted_replays_match_serial_kv8():
    proof = report.verify(ROOT, include_dialogue=True)
    assert proof == report.base.read(ROOT, "summary")
    assert proof["complete"] and not proof["missing"]
    assert proof["resumed"] == ["story", "code", "advice", "edit", "turn1"]
    assert proof["state"]["all"]["tokens"] == proof["token"]["all"]["tokens"] == 3199
    assert proof["state"]["dialogue"]["tokens"] == proof["final"]["dialogue"]["tokens"] == 1795
    repeat = report.verify(ROOT, "replay")
    assert repeat == report.base.read(ROOT, "replay-summary")
    assert repeat["complete"] and not repeat["resumed"]
    for arm in (proof["state"], proof["token"], proof["final"], repeat["state"]):
        assert all(c["matches_baseline"] for c in arm["chats"].values())
    for key in ("tokens", "accepted", "drafted", "passes"):
        assert repeat["state"]["all"][key] == proof["state"]["all"][key]
    single = report.verify(ROOT, "final-check")
    assert single == report.base.read(ROOT, "final-check-summary")
    assert single["tested_head"] == "final" and single["selected"] == "both"
    assert single["state"]["all"]["tokens"] == proof["state"]["all"]["tokens"]
    for name in ("turn1", "turn2"):
        for key in ("tokens", "accepted", "drafted", "passes"):
            assert single["state"]["chats"][name][key] == proof["final"]["chats"][name][key]


def test_hindsight_cost_obeys_rejections_and_remaining_room():
    costs = {1: 4, 2: 5, 4: 7}
    tokens = [1, 2, 3, 4]
    guesses = [[1, 2, 3], [0], [3], []]
    assert ceiling.optimal(tokens, guesses, costs) == {"tokens": 4, "batch4": 1}
    guesses[0] = [1, 0, 3]
    assert ceiling.optimal(tokens, guesses, costs) == {"tokens": 4, "batch2": 2}
    guesses[0] = [0, 2, 3]
    assert ceiling.optimal(tokens, guesses, costs) == {"tokens": 4, "batch2": 1, "batch1": 2}


@pytest.mark.parametrize("delay", [1, 2])
def test_later_heads_do_not_see_future_hidden_rows(delay):
    row = {"ids": [7], "states": [10, 20, 30, 40], "trace": [[t] for t in [1, 2, 3, 4, 5]]}
    shifted = horizon.shifted(row, delay)
    assert shifted["ids"] == [7, 1, 2][: delay + 1]
    assert len(shifted["states"]) == len(shifted["trace"]) - 1
    for i, state in enumerate(shifted["states"]):
        assert shifted["trace"][i + 1][0] == state // 10 + 1 + delay
