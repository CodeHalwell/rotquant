import json

import pytest

from scripts import qwen4_small_recover as recovery


def _trial(strength, losses):
    return {"strength": strength, "document_nll": losses}


def test_select_only_with_both_lower_loss_and_majority():
    trials = [
        _trial(0, [3.0] * 8),
        _trial(0.5, [2.9] * 5 + [3.1] * 3),
        _trial(1, [2.0] * 4 + [3.1] * 4),
    ]
    assert recovery.choose(trials) == 1
    trials[1]["document_nll"][-1] = 6
    assert recovery.choose(trials) == 0
    trials[2]["document_nll"][0] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        recovery.choose(trials)
    with pytest.raises(ValueError, match="Incomplete"):
        recovery.choose(trials[:-1])


def test_only_calibration_windows_reach_sweep(tmp_path, monkeypatch):
    records = [
        {"row": i, "ids": [i] * 128, "split": "calibration" if i % 2 else "test"} for i in range(16)
    ]
    path = tmp_path / "lock.json"
    path.write_text(json.dumps({"records": records}))
    monkeypatch.setattr(recovery, "LOCK", recovery.sha(path))
    assert recovery.calibration(tmp_path) == records[1::2]
    path.write_text("{}")
    with pytest.raises(ValueError, match="frozen"):
        recovery.calibration(tmp_path)
