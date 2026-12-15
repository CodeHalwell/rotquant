"""Offline precision regression against paired Qwen4 per-token receipts."""

import json
import math

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from scripts import qwen4_speed_quality as quality


@pytest.fixture
def data(tmp_path, monkeypatch):
    teacher = tmp_path / "reference"
    corrected = tmp_path / "measure-corrected"
    teacher.mkdir()
    corrected.mkdir()
    ids = (torch.arange(56)[:, None] + torch.arange(128)) % 64
    records = [{"row": i, "split": "test", "ids": row.tolist()} for i, row in enumerate(ids)]
    monkeypatch.setattr(quality, "records", lambda _: ([{"split": "calibration"}], records))
    monkeypatch.setattr(quality.metrics, "_VOCAB", 64)
    report = quality.report
    digest = report.confirm._digest
    monkeypatch.setattr(report.previous, "TEST", digest(records[:8]))
    monkeypatch.setattr(report.confirm, "EXTRA", digest(records[8:24]))
    monkeypatch.setattr(report.fresh, "TEST", digest(records[24:]))
    pin = quality.write(teacher / "records.json", records)
    monkeypatch.setattr(quality, "_RECORDS", pin)
    initial = torch.full((56, 127), 3.0)
    recovered = initial.clone()
    recovered[:24] += 0.5
    recovered[24:] -= 0.5
    original_file, fixed_file = teacher / "reference.safetensors", corrected / "scores.safetensors"
    save_file({"input_ids": ids, "nll": initial}, original_file)
    save_file({"input_ids": ids, "nll": recovered}, fixed_file)
    common = {"records_sha256": pin, "source_sha256": report.previous.SOURCE}
    source_hash = report.sha(original_file)
    ref = quality.write(teacher / "reference.json", {**common, "scores_sha256": source_hash})
    check = quality.write(
        corrected / "report.json",
        {
            **common,
            "teacher_sha256": source_hash,
            "manifest_sha256": "a" * 64,
            "scores_sha256": report.sha(fixed_file),
        },
    )
    monkeypatch.setattr(quality, "_REFERENCE", ref)
    monkeypatch.setattr(quality, "_CORRECTED", check)
    return tmp_path, ids, recovered


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(4, 64, dtype=torch.float16)
        self.calls = 0

    def forward(self, ids, *, cache, use_cache):
        assert not torch.is_grad_enabled() and cache is None and not use_cache
        self.calls += 1
        return F.one_hot((ids + 1) % 64, 64).float(), None


def test_next_token_loss_and_input_order(data, monkeypatch):
    root, ids, _ = data
    model = Tiny().eval()
    result = quality.score(model, root)
    assert result["dtype"] == "torch.float16" and model.calls == 56
    assert result["input_ids"] == ids.tolist() and result["rows"] == list(range(56))
    assert "routes" not in result and "scores" not in result
    losses = torch.tensor(result["nll"])
    assert losses.shape == (56, 127)
    expected = math.log(63 + math.e) - 1
    torch.testing.assert_close(losses, torch.full_like(losses, expected))
    assert result["splits"]["pooled56"]["ppl"] == pytest.approx(math.exp(expected))
    json.dumps(result, allow_nan=False)
    records = quality.records(root)[1]
    monkeypatch.setattr(quality, "records", lambda root: ([], records[::-1]))
    with pytest.raises(ValueError, match="order"):
        quality.score(model, root)
    assert model.calls == 56


def test_paired_deltas_and_pooled_weights(data):
    root, ids, recovered = data
    result = quality._receipt(list(range(56)), ids, recovered, torch.float16, ids.device)
    path = root / "candidate.json"
    quality.write(path, {"quality": result, "manifest_sha256": "a" * 64})
    report = quality.compare(root, path)
    assert "previously evaluated" in report["scope"]
    for split, docs, expected in (
        ("old24", 24, 0.5),
        ("fresh32", 32, -0.5),
        ("pooled56", 56, -4 / 56),
    ):
        pair = report["splits"][split]
        assert pair["vs_original"]["ppl_change_percent"] == pytest.approx(
            100 * math.expm1(expected)
        )
        assert pair["vs_corrected"]["targets"] == docs * 127
        assert pair["vs_corrected"]["paired_bootstrap"]["delta_nll_ci95"] == [0.0, 0.0]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field", ["rows", "ids", "losses", "summary", "receipt", "not_finite"])
def test_reject_stale_or_misaligned_receipt(data, field):
    root, ids, recovered = data
    result = quality._receipt(list(range(56)), ids, recovered, torch.float16, ids.device)
    if field == "rows":
        result["rows"].reverse()
    elif field == "ids":
        result["input_ids"][1][0] += 1
    elif field == "losses":
        result["nll"][1][0] += 1
    elif field == "summary":
        result["splits"]["fresh32"]["ppl"] += 1
    elif field == "receipt":
        (root / "measure-corrected/scores.safetensors").write_bytes(b"changed")
    else:
        result["nll"][1][0] = math.inf
    path = root / "candidate.json"
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        quality.compare(root, path)
