"""Exact gain folding and package integrity on tiny 40-layer CPU checkpoints."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts import qwen4_gain_export as ge

tr = ge.tr


def _info(path):
    return {"bytes": path.stat().st_size, "sha256": tr.sha(path)}


def _replace(path, value):
    path.write_text(json.dumps(value))
    return tr.sha(path)


@pytest.fixture
def source(tmp_path, monkeypatch):
    base, rec = tmp_path / "direct", tmp_path / "gains"
    recovered = rec / "model"
    monkeypatch.setattr(tr, "EXPERTS", 2)
    monkeypatch.setattr(tr.ple, "PARTS", 1)
    monkeypatch.setattr(tr.budgeter, "CONFIG", tr.budgeter._digest({}))
    gen = torch.Generator().manual_seed(135)
    gate, down, _ = tr.qat.fit_pair(
        torch.randn(2, 16, 16, generator=gen),
        torch.randn(2, 16, 8, generator=gen),
        torch.randn(2, 8, 16, generator=gen),
        group_size=8,
        steps=0,
    )
    raw = {k: torch.ones(8, 8, dtype=torch.bfloat16) for k in tr.PROTECTED}
    raw["gate_up"] = tr._stack(gate, len(gate[0]))
    raw["down"] = tr._stack(down, len(down[0]))
    expected = torch.tensor([1.234567, 0.92345])
    corrected = {**raw, "down": ge._fold(raw["down"], expected)}
    for root, frames in ((base, raw), (recovered, corrected)):
        body, ple = root / "body", root / "ple"
        body.mkdir(parents=True)
        ple.mkdir()
        tokenizer = root / "tokenizer.json"
        tokenizer.write_text("{}")
        monkeypatch.setattr(tr.prep, "TOKENIZER", tr.sha(tokenizer))
        save_file({"codes": torch.ones(64, dtype=torch.uint8)}, body / tr.PAYLOAD)
        bpin = tr.write(body / "manifest.json", {"payload_sha256": tr.sha(body / tr.PAYLOAD)})
        shard = ple / "000.safetensors"
        save_file({"rows": torch.zeros(512, 17, dtype=torch.uint8)}, shard)
        ppin = tr.write(ple / "manifest.json", {"parts": [_info(shard)]})
        manifest = {
            "format": tr.FORMAT,
            "revision": tr.prep.REVISION,
            "source_sha256": tr.SOURCE,
            "tokenizer_sha256": tr.prep.TOKENIZER,
            "config": {},
            "budget": 1_000_000,
            "plan": {"budget_bytes": 1_000_000, "experts": 40 * tr.EXPERTS},
            "body": {"manifest_sha256": bpin, "artifact_bytes": tr._bytes(body)},
            "ple": {"manifest_sha256": ppin, "artifact_bytes": tr._bytes(ple)},
            "layers": [],
        }
        if root == recovered:
            manifest["recovery"] = {
                "format": "qwen4-source-recovery-v1",
                "manifest_sha256": tr.sha(base / "manifest.json"),
                "source_sha256": tr.SOURCE,
                "records_sha256": ge.stream.RECORDS,
                "refit": False,
                "steps": None,
            }
        for i in range(40):
            path = root / f"layer{i:02}.safetensors"
            save_file(frames, path)
            row = {
                "index": i,
                "experts": 2,
                "nonzero_rotations": 0,
                "selected_nmse": 0.4,
                **_info(path),
            }
            if root == recovered:
                row["gain_calibration"] = {"accepted": True}
                tr.write(
                    rec / f"layer{i:02}.json",
                    {
                        **row,
                        "config": manifest["recovery"],
                        "proposed_gains": expected.tolist(),
                    },
                )
            manifest["layers"].append(row)
        tr.write(root / "manifest.json", manifest)
    return SimpleNamespace(
        args=(base, tr.sha(base / "manifest.json"), rec, tr.sha(recovered / "manifest.json")),
        raw=raw,
        corrected=corrected,
        expected=expected.expand(40, 2),
        out=tmp_path / "export",
    )


def test_route_coverage_only_counts_real_fit_rows_and_is_pinned():
    counts = [0, 48] + [24] * 254
    info = {"gain_route_counts": counts}
    calibration = {"unseen_experts": 1, "fit_routes_sha256": tr.budgeter._digest(counts)}
    ge._check_coverage(info, calibration, 6)
    ge._check_coverage({}, {}, 6)
    for data, stats, windows in [
        ({}, calibration, 6),
        (info, {}, 6),
        (info, calibration, 22),
        (info, {**calibration, "unseen_experts": 0}, 6),
        ({"gain_route_counts": counts[::-1]}, calibration, 6),
        ({"gain_route_counts": [False, *counts[1:]]}, calibration, 6),
    ]:
        with pytest.raises(ValueError, match="route counts"):
            ge._check_coverage(data, stats, windows)


def test_clipped_float32_profile_has_exact_boundaries():
    gains = torch.full((40, 256), 1.125, dtype=torch.float64)
    y = ge.coefficients(gains, [2, 0.125, 1.25, 2])
    assert y.dtype == torch.float32 and y.shape == gains.shape
    assert (y[:10] == 0.5).all() and (y[10:30] == 1.5625).all() and (y[30:] == 2).all()
    assert torch.equal(ge.coefficients(gains, [1, 1, 1, 1]), gains.float())
    assert (ge.coefficients(gains, [0, 1, 1, 1]) == 1).all()
    for bad in [[1, 2], [1, float("inf"), 1, 1], [1, 1, False, 1], [-1, 1, 1, 1]]:
        with pytest.raises(ValueError):
            ge.coefficients(gains, bad)
    for bad in [gains[:, :100], gains.long(), gains * float("nan"), gains * 2]:
        with pytest.raises(ValueError):
            ge.coefficients(bad, [1, 1, 1, 1])


def test_export_uses_original_frame_once_and_restores_via_rans(source):
    f = source
    actual = ge.validated_gains(*f.args)
    assert torch.equal(actual, f.expected)
    profile = [1.37, 1.1, 1.2, 0.97]
    factors = ge.coefficients(actual, profile)
    result = ge.export(*f.args, profile, f.out)
    assert result == tr._read(f.out / "export.json")
    assert result["promoted"] is False and result["quality_passed"] is None
    root = f.out / "model"
    pin = result["manifest_sha256"]
    manifest = tr.verify(root, pin)
    assert result["artifact_bytes"] == tr._bytes(root)
    assert manifest["gain_profile"]["profile"] == profile
    assert manifest["gain_profile"]["applied"]
    assert manifest["gain_profile"]["coefficients_sha256"] == tr.budgeter._digest(factors.tolist())
    assert "recovery" not in manifest
    assert not any("gain_calibration" in x or "selected_nmse" in x for x in manifest["layers"])
    for i in (0, 9, 10, 29, 30, 39):
        frames = load_file(root / f"layer{i:02}.safetensors")
        for k in (*tr.PROTECTED, "gate_up"):
            assert torch.equal(frames[k], f.raw[k])
        assert torch.equal(frames["down"], ge._fold(f.raw["down"], factors[i]))
    rounded_twice = ge._fold(f.corrected["down"], factors[0] / actual[0])
    assert not torch.equal(rounded_twice, ge._fold(f.raw["down"], factors[0]))
    archive = f.out.parent / "archive"
    ge.transport.pack(root, pin, archive, rans=True)
    path = archive / "model.rqdf"
    assert ge.transport.unpack(path, tr.sha(path), pin, f.out.parent / "restored") == pin
    with pytest.raises(FileExistsError):
        ge.export(*f.args, profile, f.out)
    with pytest.raises(ValueError):
        ge.export(*f.args, profile, f.args[2] / "unsafe")
    tr.verify(f.args[0], f.args[1])
    tr.verify(f.args[2] / "model", f.args[3])


def test_late_bad_proposal_never_publishes(source):
    path = source.args[2] / "layer39.json"
    data = tr._read(path)
    data["proposed_gains"][0] = 1.0
    _replace(path, data)
    with pytest.raises(ValueError, match="reproduce"):
        ge.export(*source.args, [1, 1, 1, 1], source.out)
    assert not source.out.exists()


@pytest.mark.parametrize("change", ["gate_up", tr.PROTECTED[0], "refit", "parent"])
def test_mismatch_even_with_pinned_modified_recovery(source, change):
    base, pin, rec, _ = source.args
    path = rec / "model/manifest.json"
    data = tr._read(path)
    if change in ("parent", "refit"):
        key = "manifest_sha256" if change == "parent" else change
        data["recovery"][key] = "0" * 64 if change == "parent" else True
    else:
        layer = rec / "model/layer00.safetensors"
        frames = {**source.corrected, change: torch.zeros_like(source.corrected[change])}
        save_file(frames, layer)
        data["layers"][0].update(_info(layer))
        sidecar = rec / "layer00.json"
        _replace(sidecar, {**tr._read(sidecar), **_info(layer)})
    bad_pin = _replace(path, data)
    with pytest.raises(ValueError, match="matching|Changed"):
        ge.validated_gains(base, pin, rec, bad_pin)
