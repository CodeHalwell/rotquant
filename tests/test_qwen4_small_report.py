"""Synthetic measurements only. No model or browser is needed for these checks."""

import hashlib
import json
import re
import sys

import pytest

from scripts import qwen4_small_report as report


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def data(tmp_path):
    evidence = {
        key: {"artifact_bytes": (12 + 3 * i) * 10**9} for i, key in enumerate(report.LABELS)
    }
    for key in report.ROT:
        original = {
            "device": "GPU <test>",
            "timing": {
                "prompt_tokens": 128,
                "updates": 32,
                "rounds": [{}, {}, {}],
                "median_prefill_tokens_per_second": 91.23,
                "median_decode_tokens_per_second": 4.56,
            },
            "routing": {"decisions": 8, "retained": 6, "top1_agreement": 0.9},
        }
        extra = {"routing": {"decisions": 16, "retained": 4, "top1_agreement": 0.3}}
        evidence[key]["report_sha256"] = _save(tmp_path / key / "report.json", original)
        evidence[key]["confirm_sha256"] = _save(tmp_path / key / "confirm/quality.json", extra)
    comp = {"protocol": "qwen4-paired-c4-v1", "evidence": evidence}
    for split, _, count in report.SPLITS:
        quality = {}
        for i, key in enumerate(evidence):
            delta = i - 1.3
            quality[key] = {
                "documents": count,
                "targets": count * 127,
                "teacher_ppl": 10,
                "ppl": 10 + delta / 10,
                "ppl_change_percent": delta,
                "paired_bootstrap": {
                    "unit": "document",
                    "draws": 2000,
                    report.CI: [delta - 3, delta + count / 2],
                },
            }
        comp[split] = {"vs_teacher": quality, "targets": count * 127}
    return comp


def test_offline_panels_scales_and_weighted_routing(data, tmp_path, monkeypatch):
    src, out = tmp_path / "comparison.json", tmp_path / "demo.html"
    _save(src, data)
    monkeypatch.setattr(
        sys,
        "argv",
        ["report", "--comparison", str(src), "--root", str(tmp_path), "--output", str(out)],
    )
    report.main()
    page = out.read_text()
    assert "<script" not in page and "http" not in page
    assert "GPU &lt;test&gt;" in page and "GPU <test>" not in page
    assert 'id="extra16" checked' in page and page.count('type="radio"') == 3
    assert page.count('<svg class="wide"') == page.count('<svg class="compact"') == 3
    assert page.count('class="ci"') == 30
    assert len(set(re.findall(r'class="threshold" d="([^"]+)"', page))) == 2
    panels = [s.split("</section>")[0] for s in page.split("<section ")[1:]]
    assert all("UD-IQ1_S" in p and "91.23" in p and "4.56" in p for p in panels)
    assert "25.0%" in panels[0] and "75.0%" in panels[1]
    assert "41.7%" in panels[2] and "50.0%" in panels[2]
    assert "3,048 targets" in panels[2] and "-4.30% to +10.70%" in panels[2]
    assert "0.487 GB" in page and "Metal" in page
    with pytest.raises(FileExistsError):
        report.main()
    assert out.read_text() == page


def test_reject_changed_receipt_and_invalid_interval(data, tmp_path):
    q = data["extra16"]["vs_teacher"]["e18"]
    q["paired_bootstrap"][report.CI].reverse()
    with pytest.raises(ValueError, match="extra16"):
        report.render(data, tmp_path)
    (tmp_path / "e18/confirm/quality.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        report.render(data, tmp_path)


def _add_followup(data, root, key):
    trial = root / "e18"
    original = json.loads((trial / "report.json").read_text())
    original["timing"]["median_decode_tokens_per_second"] = 5.43
    extra = json.loads((trial / "confirm/quality.json").read_text())
    data["evidence"][key] = {
        "artifact_bytes": 17_999_000_000,
        "report_sha256": _save(root / key / "report.json", original),
        "confirm_sha256": _save(root / key / "confirm/quality.json", extra),
    }
    for split, _, _ in report.SPLITS:
        quality = data[split]["vs_teacher"]
        quality[key] = {
            **quality["e18"],
            "ppl": 9.5 if key == "b18" else 9.6,
            "ppl_change_percent": -5 if key == "b18" else -4,
            "paired_bootstrap": {"unit": "document", "draws": 2000, report.CI: [-60, 3]},
        }


@pytest.mark.parametrize("keys", [("r20",), ("b18",), ("r18", "b18"), report.FOLLOWUPS])
def test_followups_in_both_tables_leave_plots_unchanged(data, tmp_path, keys):
    baseline = report.render(data, tmp_path)
    for key in keys:
        _add_followup(data, tmp_path, key)
    page = report.render(data, tmp_path)
    charts = re.compile(r"<svg.*?</svg>", re.DOTALL)
    assert charts.findall(page) == charts.findall(baseline)
    for key in report.FOLLOWUPS:
        assert page.count(f'<tr class="{key.upper()}">') == (6 if key in keys else 0)
    assert page.count("5.43") == 3 * len(keys)
    assert "20.75 GB trial" in page and "warm n-gram cache" in page
    assert ("eight calibration windows" in page) == any(k.startswith("r") for k in keys)
    assert ("6-bit body" in page) == ("b18" in keys)
    expected = "9.500" if "b18" in keys else "9.600"
    assert f'<strong class="lowest rot">{expected}</strong>' in page
    assert 'class="lowest gg"' in page


def test_reject_missing_followup_and_changed_scores(data, tmp_path):
    _add_followup(data, tmp_path, "r15")
    del data["pooled24"]["vs_teacher"]["r15"]
    with pytest.raises(ValueError, match="pooled24"):
        report.render(data, tmp_path)
    (tmp_path / "r15/report.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        report.render(data, tmp_path)
