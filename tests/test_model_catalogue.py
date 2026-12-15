import hashlib
import json
from xml.etree import ElementTree

import pytest

from scripts import model_catalogue as cat


def _write(path, data):
    path.write_text(json.dumps(data))
    return path


def _claim(documents=32):
    return {
        "fresh": True,
        "status": "fresh",
        "documents": documents,
        "digest": "2" * 64,
        "overlap_count": 0,
        "run_id": "1" * 64,
    }


def _generic():
    return {
        "protocol": "rotquant-compress-v1",
        "evaluation_protocol": "rotquant-confirmation-v1",
        "model": "example/base",
        "parameters": 2000,
        "qualified": True,
        "smoke": False,
        "status": "passed",
        "rejected": [],
        "source_hash": "a" * 64,
        "holdout": _claim(),
        "settings": {"max_ppl_increase": 0.02, "max_bytes": 5000},
        "export": {"artifact_bytes": 3500, "manifest_sha256": "c" * 64},
        "fidelity": {"top1_agreement": 0.94, "mean_teacher_kl": 0.1, "tokens": 320},
        "held_out": {
            k: {"passed": True, "increase": 0.01, "tokens": 160} for k in ("test", "long_test")
        },
        "cache_fidelity": {"passed": True},
        "paired_quality": {
            "increase": 0.01,
            "upper_95": 0.018,
            "passed": True,
            "documents": 32,
            "tokens": 320,
            "method": "paired_document_bootstrap_2000_seed17",
        },
    }


def _fidelity():
    return {
        "reservation": _claim(512),
        "holdout": _claim(512),
        "records_sha256": "4" * 64,
        "lock_sha256": "1" * 64,
        "original": {
            "device": "T4",
            "targets": 65024,
            "lock_sha256": "1" * 64,
            "scores_sha256": "b" * 64,
            "manifest_sha256": "7" * 64,
            "source_sha256": cat.QWEN_SOURCE,
        },
        "candidate": {
            "artifact_bytes": 14_998_010_288,
            "kind": "hybrid-teacher",
            "manifest_sha256": cat.RELEASES["15gb"].manifest,
        },
        "quality": {
            "teacher_topk_tail_kl": 0.1,
            "top1_agreement": 0.89,
            "teacher_top_k": 64,
            "teacher_ppl": 10.0,
            "ppl": 10.15,
            "ppl_change_percent": 1.5,
            "one_sided_upper_95_percent": 1.999,
            "targets": 65024,
            "documents": 512,
            "confirmed_below_2_percent": True,
            "paired_bootstrap": {"unit": "document", "draws": 2000},
        },
        "controls": {
            "stock": {"status": "absent"},
            "uncalibrated": {
                "status": "scored",
                "quality": {"ppl_change_percent": 2.5},
                "candidate_vs_control": {"ppl_change_percent": -0.9756},
            },
        },
    }


def test_historical_catalogue_is_pinned_and_non_destructive(tmp_path, monkeypatch):
    directory = tmp_path / "history"
    cat.main(["--output", str(directory)])
    manifest = json.loads((directory / "manifest.json").read_text())
    a, b = manifest["rows"]
    assert [a["artifact_bytes"], b["artifact_bytes"]] == [11_994_454_509, 14_998_010_288]
    assert a["effective_bpw"] == pytest.approx(1.72836778)
    assert b["compression_ratio"] == pytest.approx(7.40339)
    assert a["interval_95"][1] > 0.02 > a["increase"] > 0 > b["increase"]
    assert b["interval_95"][0] < 0 < b["interval_95"][1]
    assert a["eval_peak_bytes"] == 9_064_185_856
    assert all(
        r["status"] == "historical" and r["tier"] is None and r["frontier"] is None for r in (a, b)
    )
    assert len(ElementTree.parse(directory / "frontier.svg").findall(".//{*}circle")) == 2
    for r in (a, b):
        assert r["manifest_sha256"] in (directory / r["card"]).read_text()
        assert r["download"] in (directory / r["card"]).read_text()
    with pytest.raises(FileExistsError):
        cat.generate(directory)
    assert json.loads((directory / "manifest.json").read_text()) == manifest
    monkeypatch.setattr(cat, "RESULTS", tmp_path)
    _write(tmp_path / cat.HISTORY["12gb"][0], {})
    with pytest.raises(ValueError, match="Changed receipt"):
        cat.generate(tmp_path / "bad")


def test_measured_study_frontier_and_independent_confirmation(tmp_path):
    data = {
        "format": "rotquant-study-v1",
        "model": "example/base",
        "source_hash": "a" * 64,
        "selection_digest": "b" * 64,
        "trials": [],
        "confirmations": [{"tier": "RQ4", "report": "score.json"}],
    }
    _write(tmp_path / "score.json", _generic())
    for tier, size, delta in zip(
        cat.TIERS, [10, 12, 20, 20, None, 9, 11], [0.09, 0.09, 0.02, 0.02, 0.01, 0, 0], strict=True
    ):
        data["trials"].append(
            {
                "tier": tier,
                "bytes": size,
                "estimated_bytes": 9,
                "increase": delta,
                "tokens": 127 if tier != "RQ6" else 99,
                "status": "development_only" if tier != "RQ8" else "failed",
            }
        )
    path = _write(tmp_path / "study.json", data)
    rows = cat.generate(tmp_path / "out", studies=[path], history=False)["rows"]
    assert [r["frontier"] for r in rows] == [True, False, True, None, None, None, None, None]
    assert rows[0]["tier"] == "RQ1" and rows[0]["status"] == "development"
    assert rows[4]["artifact_bytes"] is None and rows[6]["status"] == "excluded"
    assert rows[-1]["status"] == "verified"
    assert len(ElementTree.parse(tmp_path / "out/frontier.svg").findall(".//{*}circle")) == 6
    data.pop("selection_digest")
    rows = cat.generate(tmp_path / "other", studies=[_write(path, data)], history=False)["rows"]
    assert all(r["frontier"] is None for r in rows)
    data["source_hash"] = "c" * 64
    with pytest.raises(ValueError, match="differs from study"):
        cat.generate(tmp_path / "changed", studies=[_write(path, data)], history=False)


@pytest.mark.parametrize(
    ("field", "key", "value"),
    [
        ("holdout", "status", "reused"),
        ("holdout", "fresh", False),
        ("paired_quality", "upper_95", None),
        ("paired_quality", "upper_95", 0.02),
        ("fidelity", "tokens", 12),
        ("settings", "max_bytes", 300),
        ("cache_fidelity", "passed", False),
        ("export", "manifest_sha256", None),
    ],
)
def test_sdk_summary_fails_closed(tmp_path, field, key, value):
    report = _generic()
    report[field][key] = value
    _write(tmp_path / "run.json", report)
    spec = _write(
        tmp_path / "summary.json",
        {"report": "run.json", "plan_report": "plan.json", "qualified": True},
    )
    row = cat.generate(tmp_path / "run", history=False, reports=[f"RQ6={spec}"])["rows"][0]
    assert row["status"] == "unconfirmed"


def test_qwen_controls_and_digest(tmp_path):
    path = _write(tmp_path / "score.json", _fidelity())
    wrapper = _write(
        tmp_path / "wrapper.json",
        {"report": "score.json", "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
    )
    row = cat.generate(tmp_path / "run", history=False, reports=[wrapper])["rows"][0]
    assert row["status"] == "verified"
    assert row["increase"] == 0.015 and row["upper_95"] == pytest.approx(0.01999)
    assert row["controls"]["stock"]["increase"] is None
    assert row["controls"]["uncalibrated"]["candidate_vs_control"] == pytest.approx(-0.009756)
    assert (
        "uncalibrated | scored | +2.500% | -0.976%" in (tmp_path / "run" / row["card"]).read_text()
    )
    path.write_text("{}")
    with pytest.raises(ValueError, match="Changed receipt"):
        cat.generate(tmp_path / "bad", history=False, reports=[wrapper])


@pytest.mark.parametrize(
    ("field", "key", "value"),
    [
        ("quality", "one_sided_upper_95_percent", 2),
        ("quality", "teacher_topk_tail_kl", None),
        ("quality", "confirmed_below_2_percent", False),
        ("quality", "targets", 127),
        ("quality", "ppl", 30),
        ("original", "lock_sha256", "3" * 64),
        ("holdout", "overlap_count", 2),
        ("reservation", "fresh", False),
    ],
)
def test_qwen_missing_or_contradictory_evidence(field, key, value):
    report = _fidelity()
    report[field][key] = value
    assert cat._fidelity(report, None)["status"] == "unconfirmed"


@pytest.mark.parametrize("metric", ["decision_kl", "teacher_top64_tail_kl"])
def test_overlay_is_never_counted_as_complete(tmp_path, metric):
    report = {
        "format": "rotquant-special-result-v1",
        "status": "development_only",
        "qualified": True,
        "model": "a|b<script>",
        "recipe": {"bits": 3},
        "overlay": {"bytes": 7, "estimated_payload_bytes": 200},
        "quality": {metric: 0.015, "top1_agreement": 0.99},
    }
    if metric != "decision_kl":
        report["quality"]["ppl_increase"] = 0.01
    path = _write(tmp_path / "overlay.json", report)
    row = cat.generate(tmp_path / "out", history=False, reports=[f"RQ3={path}"])["rows"][0]
    assert row["requires_source"] and row["artifact_bytes"] is None and row["estimate_bytes"] == 200
    assert row["status"] == "development" and row["kl"] == 0.015
    assert "<script>" not in (tmp_path / "out/README.md").read_text()
    assert not ElementTree.parse(tmp_path / "out/frontier.svg").findall(".//{*}circle")
    with pytest.raises(ValueError, match="tier"):
        cat.generate(tmp_path / "wrong", history=False, reports=[f"RQ7={path}"])


def test_selection_and_confirmation_provenance(tmp_path):
    trial = {
        "tier": "RQ3",
        "bytes": 3500,
        "number": 0,
        "selection_id": "c" * 64,
        "tokens": 200,
        "increase": 0.009,
        "status": "development_only",
        "report": "trial.json",
    }
    study = {
        "format": "rotquant-study-v1",
        "model": "example/base",
        "trials": [trial],
        "source_hash": "a" * 64,
        "calibration_digest": "b" * 64,
        "selection_digest": "d" * 64,
        "confirmations": [{"report": "verify.json", "tier": "RQ3", "number": 0, "qualified": True}],
    }
    development = {
        "model": study["model"],
        "source_hash": study["source_hash"],
        "parameters": 2000,
        "dataset": {
            "splits": {"calibration": {"digest": "b" * 64}, "selection": {"digest": "d" * 64}}
        },
        "status": "development_only",
        "selection_id": "c" * 64,
        "export": {"artifact_bytes": 3500},
        "selection": {"increase": 0.009, "selection": {"tokens": 200, "ppl": 2.5}},
    }
    path = _write(tmp_path / "study.json", study)
    _write(tmp_path / "trial.json", development)
    _write(tmp_path / "verify.json", {**_generic(), "selection_id": "c" * 64})
    result = cat.generate(tmp_path / "out", studies=[path], history=False)
    assert result["rows"][0]["effective_bpw"] == 14
    assert result["rows"][1]["status"] == "verified"
    _write(tmp_path / "verify.json", {**_generic(), "selection_id": "7" * 64})
    with pytest.raises(ValueError, match="Changed selection"):
        cat.generate(tmp_path / "mismatch", studies=[path], history=False)
    development["dataset"]["splits"]["selection"]["digest"] = "1" * 64
    _write(tmp_path / "trial.json", development)
    with pytest.raises(ValueError, match="Development report"):
        cat.generate(tmp_path / "mismatch", studies=[path], history=False)
