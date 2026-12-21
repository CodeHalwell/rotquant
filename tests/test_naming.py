"""Artifact names use measured payloads and pinned evidence."""

import json

import pytest

from rotquant.naming import QuantisationName, qwen4_name
from scripts import qwen4_source_train as tr


def test_source_lossless_and_routed_names_have_distinct_scope():
    name = QuantisationName("Another-7B", "W4", 3_680_000_000, 7_000_000_000)
    assert name.short_name == "Another-7B-RQ-W4-4.21bpw"
    assert name.filename(".gguf") == name.detailed_name + ".gguf"
    assert json.loads(json.dumps(name.to_dict()))["lossless_scope"] is None
    source = QuantisationName("Example", "BF16-DF11", 135, 100)
    assert source.short_name == "Example-BF16-DF11-10.80bpw"
    assert source.to_dict()["lossless_scope"] == "source_bf16"
    with pytest.raises(ValueError):
        QuantisationName("Example", "BF16-DF11", 135, 100, qat_steps=4)
    with pytest.raises(ValueError):
        QuantisationName("Example", "BT", 135, 100, df11_aux=True)
    with pytest.raises(ValueError):
        name.filename("../gguf")


@pytest.mark.parametrize(
    ("model", "scheme", "size", "parameters"),
    [("../x", "T", 2, 1), ("x", "RQ4", 1, 1), ("x", "B", 0, 1), ("x", "B", 1, True)],
)
def test_invalid_labels_or_counts(model, scheme, size, parameters):
    with pytest.raises(ValueError):
        QuantisationName(model, scheme, size, parameters)


PIN = "a" * 64
SIZE = 10_987_783_355


@pytest.fixture
def package(monkeypatch, tmp_path):
    manifest = {
        "plan": {
            "model": "Qwen/Qwen4-35B-A3B",
            "scope": "text",
            "source": {
                "parameters": 55_518_065_792,
                "i64_elements": 35,
                "source_bytes": 111_036_131_864,
            },
            "group_size": 128,
            "projected_bytes": 10_999_471_186,
            "roles": {"gate_up": {"ternary_rows": 624, "shape": [1024, 2048]}},
        },
        "budget": 11_000_000_000,
        "layers": [
            {"index": 0, "nonzero_rotations": 1, "bytes": 100, "sha256": "b" * 64},
            {"index": 1, "nonzero_rotations": 0, "bytes": 101, "sha256": "c" * 64},
        ],
        "ple": {"mode": "sign"},
        "body": {"bits": 5},
    }

    def verify(model, digest):
        assert model == tmp_path
        if digest != PIN:
            raise ValueError("Unexpected source model digest")
        return manifest

    monkeypatch.setattr(tr, "verify", verify)
    monkeypatch.setattr(tr, "_bytes", lambda _: SIZE)
    return manifest


def test_gain_profile_label_means_stored_weights_actually_changed(package, tmp_path):
    package["gain_profile"] = {"applied": False}
    assert not qwen4_name(tmp_path, PIN).gains
    package["gain_profile"]["applied"] = True
    assert "-Gains-" in qwen4_name(tmp_path, PIN).detailed_name


def test_qwen4_inventory_omits_integer_elements_and_unproven_steps(package, tmp_path):
    name = qwen4_name(tmp_path, PIN)
    assert name.short_name == "Qwen4-35B-A3B-RQ-BT-1.58bpw"
    assert name.detailed_name == "Qwen4-35B-A3B-RQ-BT-H128-Givens-W5-PLEsign-1.58bpw"
    assert name.bpw == SIZE * 8 / 55_518_065_792
    assert name.artifact_bytes == SIZE
    assert name.qat_steps is None
    with pytest.raises(ValueError, match="digest"):
        qwen4_name(tmp_path, "0" * 64)
    package["plan"]["source"]["parameters"] += 35
    with pytest.raises(ValueError, match="inventory"):
        qwen4_name(tmp_path, PIN)


def test_config_needs_a_pin_and_receipts_bound_to_all_actual_layers(package, tmp_path):
    cfg = {
        "format": tr.FORMAT,
        "source_sha256": tr.SOURCE,
        "plan": package["plan"],
        "budget": package["budget"],
        "mode": "sign",
        "steps": 4,
    }
    path = tmp_path / "config.json"
    pin = tr.write(path, cfg)
    with pytest.raises(ValueError, match="SHA-256"):
        qwen4_name(tmp_path, PIN, recipe=path)
    options = {"recipe": path, "recipe_sha256": pin}
    with pytest.raises(ValueError, match="receipt"):
        qwen4_name(tmp_path, PIN, **options)
    for row in package["layers"]:
        tr.write(tmp_path / f"layer{row['index']:02}.json", {**row, "config": cfg})
    name = qwen4_name(tmp_path, PIN, **options)
    assert name.detailed_name == "Qwen4-35B-A3B-RQ-BT-H128-Givens-QAT4-W5-PLEsign-1.58bpw"
    package["layers"][1]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="receipt"):
        qwen4_name(tmp_path, PIN, **options)
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        qwen4_name(tmp_path, PIN, **options)


def test_recovery_reports_only_applied_corrections(package, tmp_path):
    package["recovery"] = {
        "format": "qwen4-source-recovery-v1",
        "source_sha256": tr.SOURCE,
        "steps": 16,
        "refit": True,
    }
    package["ple"]["mode"] = "trellis10"
    package["layers"][0].update(nonzero_rotations=0, gain_calibration={"accepted": False})
    assert qwen4_name(tmp_path, PIN).detailed_name.endswith("H128-QAT16-W5-PLEtrellis10-1.58bpw")
    package["layers"][1]["gain_calibration"] = {"accepted": True}
    assert qwen4_name(tmp_path, PIN).detailed_name.endswith("PLEtrellis10-Gains-1.58bpw")
    package["recovery"].update(steps=None, refit=False)
    assert qwen4_name(tmp_path, PIN).qat_steps is None
    package["recovery"].update(steps=0, refit=True)
    assert "-PTQ-" in qwen4_name(tmp_path, PIN).detailed_name


def test_archive_requires_measured_bytes_roundtrip_and_verified_payload(package, tmp_path):
    payload = tmp_path / "model.rqdf"
    payload.write_bytes(b"packed-test-payload")
    receipt = tmp_path / "receipt.json"
    data = {
        "format": "qwen4-source-df11-v1",
        "manifest_sha256": PIN,
        "source_bytes": SIZE,
        "artifact_bytes": payload.stat().st_size,
        "archive_sha256": tr.sha(payload),
        "bf16_bytes": 32,
        "bf16_encoded_bytes": 14,
        "bit_exact": True,
    }
    for change in (
        {"manifest_sha256": "b" * 64},
        {"source_bytes": 1},
        {"artifact_bytes": 1},
        {"bit_exact": False},
        {"bf16_bytes": 14},
        {"bf16_encoded_bytes": 0},
    ):
        receipt.write_text(json.dumps({**data, **change}))
        with pytest.raises(ValueError, match="archive"):
            qwen4_name(tmp_path, PIN, auxiliary=receipt, auxiliary_sha256=tr.sha(receipt))
    receipt.write_text(json.dumps(data))
    opts = {"auxiliary": receipt, "auxiliary_sha256": tr.sha(receipt)}
    name = qwen4_name(tmp_path, PIN, **opts)
    assert name.bpw == payload.stat().st_size * 8 / 55_518_065_792
    assert name.to_dict()["lossless_scope"] == "residual_bf16"
    assert "-DF11aux-" in name.filename() and name.filename().endswith(".rqdf")
    payload.write_bytes(b"x" * payload.stat().st_size)
    with pytest.raises(ValueError, match="archive"):
        qwen4_name(tmp_path, PIN, **opts)


def test_refinement_and_entropy_require_complete_evidence(package, tmp_path):
    from scripts import qwen4_source_df11 as archive

    package["refinement"] = {"rounds": 2, "moves": 8}
    payload = tmp_path / "model.rqdf"
    payload.write_bytes(archive.ANS_MAGIC + b"test")
    savings = dict.fromkeys(archive.ANS_KINDS.values(), 0)
    savings["half_high"] = SIZE - 32 + 14 + 10 - payload.stat().st_size
    receipt = tmp_path / "receipt.json"
    data = {
        "format": archive.ANS_FORMAT,
        "manifest_sha256": PIN,
        "source_bytes": SIZE,
        "artifact_bytes": payload.stat().st_size,
        "archive_sha256": tr.sha(payload),
        "bf16_bytes": 32,
        "bf16_encoded_bytes": 14,
        "bit_exact": True,
        "framing_bytes": 10,
        "rans_saved_bytes": savings,
    }
    receipt.write_text(json.dumps(data))
    name = qwen4_name(tmp_path, PIN, auxiliary=receipt, auxiliary_sha256=tr.sha(receipt))
    assert "-Refine2x8-" in name.detailed_name
    assert "-DF11aux-rANS-" in name.detailed_name
    data["framing_bytes"] += 1
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="savings"):
        qwen4_name(tmp_path, PIN, auxiliary=receipt, auxiliary_sha256=tr.sha(receipt))
