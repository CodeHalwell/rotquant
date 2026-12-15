"""Synthetic receipts exercise split isolation, routing alignment and score integrity."""

import json
import math
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts import qwen4_route_report as report


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(report.metrics, "_LAYERS", 1)
    ids = torch.arange(56 * 128).view(56, 128)
    rows = [*range(800, 822), 869, 883, *range(901, 933)]
    records = [
        {"row": row, "split": "test", "ids": data.tolist()}
        for row, data in zip(rows, ids, strict=True)
    ]
    digest = report.confirm._digest
    monkeypatch.setattr(report.previous, "TEST", digest(records[:8]))
    monkeypatch.setattr(report.confirm, "EXTRA", digest(records[8:24]))
    monkeypatch.setattr(report.fresh, "TEST", digest(records[24:]))
    records_hash = report.write(tmp_path / "records.json", records)
    teacher = {
        "input_ids": ids,
        "nll": torch.full((56, 127), 2.0),
        "ids": torch.arange(8).expand(1, ids.numel(), 8).contiguous(),
        "scores": torch.full((1, ids.numel(), 8), 0.125),
    }
    ref = tmp_path / "reference.safetensors"
    save_file(teacher, ref)
    report.write(
        tmp_path / "reference.json",
        {
            "records_sha256": records_hash,
            "scores_sha256": report.sha(ref),
            "old_ppl": math.exp(2.0),
            "fresh_ppl": math.exp(2.0),
            "source_sha256": report.previous.SOURCE,
        },
    )
    for name, old, fresh, size in (
        ("baseline", 0.4, 0.01, 18_000_000_000),
        ("routed", -0.2, 0.03, 17_000_000_000),
        ("distilled", 0, 0, 18_000_000_001),
    ):
        folder = tmp_path / name
        folder.mkdir()
        data = {k: t.clone() for k, t in teacher.items()}
        data["nll"][:24] += old
        data["nll"][24:] += fresh
        if name == "routed":
            data["ids"][:, 24 * 128 :, 0] = 9
        path = folder / "scores.safetensors"
        save_file(data, path)
        report.write(
            folder / "report.json",
            {
                "scores_sha256": report.sha(path),
                "manifest_sha256": "a" * 64,
                "artifact_bytes": size,
                "resident_bytes": 17_000_000_000,
                "timing": {
                    "median_prefill_tokens_per_second": 9.1,
                    "median_decode_tokens_per_second": 3.5,
                },
            },
        )
    return tmp_path


def test_independent_gate_and_paired_direction(run):
    result = report.compare(run)
    old, fresh, pool = (result[k] for k in ("old24", "fresh32", "pooled56"))
    assert old["rows"] + fresh["rows"] == pool["rows"]
    assert fresh["targets"] == 32 * 127
    assert fresh["teacher_ppl"] == pytest.approx(math.exp(2.0))
    assert pool["vs_teacher"]["baseline"]["ppl_change_percent"] > 2
    assert pool["vs_teacher"]["routed"]["ppl_change_percent"] < 0
    trials = result["trials"]
    assert trials["baseline"]["passed"]
    assert not trials["routed"]["passed"] and not trials["routed"]["quality_passed"]
    assert not trials["distilled"]["passed"] and not trials["distilled"]["size_passed"]
    assert trials["distilled"]["quality_passed"]
    assert trials["distilled"]["timing"]["median_decode_tokens_per_second"] == 3.5
    pair = fresh["pairwise"]["routed"]["baseline"]
    assert pair["ppl_change_percent"] == pytest.approx(100 * math.expm1(0.02))
    assert pair["paired_bootstrap"]["delta_nll_ci95"] == pytest.approx([0.02, 0.02])
    assert pair["routing"]["top8_overlap"] == 7 / 8
    assert len(fresh["routing"]["routed"]["layers"]) == 1
    assert old["routing"]["routed"]["top1_agreement"] == 1
    assert fresh["routing"]["routed"]["top1_agreement"] == 0
    assert pool["routing"]["routed"]["top1_agreement"] == pytest.approx(24 / 56)
    for row in ("869", "883"):
        assert result["focus"][row]["routed"]["net_nats"] == pytest.approx(-0.2 * 127)


def test_boundaries():
    assert not report._gate(18_000_000_000, 2.0)["passed"]
    assert report._gate(18_000_000_000, math.nextafter(2, 0))["passed"]


def test_followup_cli_and_no_overwrite(run, monkeypatch):
    (run / "distilled").rename(run / "shrink")
    dest = run / "analysis" / "report.json"
    args = ["report", "--root", str(run), "--output", str(dest), "--trials", "baseline", "shrink"]
    monkeypatch.setattr(sys, "argv", args)
    report.main()
    assert set(json.loads(dest.read_bytes())["trials"]) == {"baseline", "shrink"}
    with pytest.raises(FileExistsError):
        report.main()
    with pytest.raises(ValueError, match="unique trial"):
        report.compare(run, ("../trial",))


@pytest.mark.parametrize(
    "file", ["reference.safetensors", "records.json", "routed/scores.safetensors"]
)
def test_checksums(run, file):
    with (run / file).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="Checksum"):
        report.compare(run, ("routed",))


def test_reordered_data_rejected_even_if_rehashed(run):
    path = run / "records.json"
    records = json.loads(path.read_bytes())
    records[23], records[24] = records[24], records[23]
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="order"):
        report._windows(path, report.sha(path))


@pytest.mark.parametrize("field,value", [("fresh_ppl", 1.0), ("source_sha256", "b" * 64)])
def test_teacher_receipt_consistency(run, field, value):
    path = run / "reference.json"
    ref = json.loads(path.read_bytes())
    ref[field] = value
    path.write_text(json.dumps(ref))
    with pytest.raises(ValueError, match=r"[Tt]eacher"):
        report.compare(run)


@pytest.mark.parametrize(
    "tensor, value, error",
    [
        ("input_ids", 12, "token IDs"),
        ("nll", float("nan"), "NLL"),
        ("nll", -0.2, "NLL"),
        ("ids", 1, "routing"),
        ("ids", 256, "routing"),
        ("scores", 0.0, "routing"),
    ],
)
def test_invalid_scores_rejected_even_if_rehashed(run, tensor, value, error):
    data = load_file(run / "reference.safetensors")
    tokens = data["input_ids"].clone()
    data[tensor].view(-1)[0] = value
    path = run / "modified.safetensors"
    save_file(data, path)
    with pytest.raises(ValueError, match=error):
        report._scores(path, report.sha(path), tokens)
