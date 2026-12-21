"""Direct-model BF16 transport with real tiny files and the real package verifier."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from scripts import qwen4_source_df11 as archive

tr = archive.tr


def _receipt(path):
    return {"bytes": path.stat().st_size, "sha256": tr.sha(path)}


@pytest.fixture
def source(tmp_path, monkeypatch):
    model = tmp_path / "model"
    body, table = model / "body", model / "ple"
    body.mkdir(parents=True)
    table.mkdir()
    token = model / "tokenizer.json"
    token.write_text('{"token": "BF16"}')
    monkeypatch.setattr(tr.prep, "TOKENIZER", tr.sha(token))
    monkeypatch.setattr(tr.budgeter, "CONFIG", tr.budgeter._digest({}))
    monkeypatch.setattr(tr.ple, "PARTS", 1)
    # Exercise more than one frame with small payloads. The special words
    # include signed zero, an infinity and a noncanonical NaN payload.
    monkeypatch.setattr(archive.df, "MAX_BYTES", 8192)
    bf16 = torch.ones(12_000, dtype=torch.bfloat16)
    special = torch.tensor([-32768, 32640, 32706], dtype=torch.int16).view(torch.bfloat16)
    save_file(
        {"router": bf16, "fp16": bf16.half(), "bf16_in_name": torch.arange(16)},
        body / tr.PAYLOAD,
        metadata={"kind": "BF16"},
    )
    body_pin = tr.write(body / "manifest.json", {"payload_sha256": tr.sha(body / tr.PAYLOAD)})
    part = table / "000.safetensors"
    save_file({"codes": torch.ones(10_000, dtype=torch.uint8)}, part)
    table_pin = tr.write(table / "manifest.json", {"parts": [_receipt(part)]})
    layers = []
    for i in range(40):
        path = model / f"layer{i:02}.safetensors"
        save_file({"raw": special, "codes": torch.tensor([i], dtype=torch.uint8)}, path)
        layers.append({"index": i, "experts": 256, **_receipt(path)})
    manifest = {
        "format": tr.FORMAT,
        "revision": tr.prep.REVISION,
        "source_sha256": tr.SOURCE,
        "tokenizer_sha256": tr.prep.TOKENIZER,
        "budget": 1_000_000,
        "plan": {"budget_bytes": 1_000_000, "experts": 40 * 256},
        "config": {},
        "body": {"manifest_sha256": body_pin, "artifact_bytes": tr._bytes(body)},
        "ple": {"manifest_sha256": table_pin, "artifact_bytes": tr._bytes(table)},
        "layers": layers,
    }
    pin = tr.write(model / "manifest.json", manifest)
    return (
        model,
        pin,
        bf16.view(torch.uint8).numpy().tobytes(),
        special.view(torch.uint8).numpy().tobytes(),
    )


def test_bit_exact_archive_and_verified_fresh_restore(source, tmp_path, monkeypatch):
    model, pin, raw, special = source
    dest = tmp_path / "archive"
    codec = archive.df.pack
    packed = []

    def observe(data):
        assert 0 < len(data) <= archive.df.MAX_BYTES
        packed.append(data)
        return codec(data)

    monkeypatch.setattr(archive.df, "pack", observe)
    result = archive.pack(model, pin, dest)
    assert b"".join(packed) == raw + 40 * special
    assert tr.sha(dest / "receipt.json") == result
    assert {p.name for p in dest.iterdir()} == {"model.rqdf", "receipt.json"}
    data = dest / "model.rqdf"
    receipt = json.loads((dest / "receipt.json").read_bytes())
    assert receipt["format"] == "qwen4-source-df11-v1"
    assert receipt["manifest_sha256"] == pin and receipt["bit_exact"] is True
    assert receipt["source_bytes"] == tr._bytes(model)
    assert receipt["artifact_bytes"] == data.stat().st_size
    assert receipt["archive_sha256"] == tr.sha(data)
    assert receipt["bf16_bytes"] == len(raw) + 40 * len(special)
    assert 0 < receipt["bf16_encoded_bytes"] < receipt["bf16_bytes"]
    stored = receipt["source_bytes"] - receipt["bf16_bytes"] + receipt["bf16_encoded_bytes"]
    assert receipt["artifact_bytes"] == stored + receipt["framing_bytes"]
    restored = tmp_path / "restored"
    assert archive.unpack(data, tr.sha(data), pin, restored) == pin
    for name in archive._paths():
        assert (model / name).read_bytes() == (restored / name).read_bytes()
    with pytest.raises(FileExistsError):
        archive.pack(model, pin, dest)
    with pytest.raises(FileExistsError):
        archive.unpack(data, tr.sha(data), pin, restored)
    with pytest.raises(ValueError):
        archive.pack(model, pin, model / "new")


def test_replay_during_pack_catches_corruption_without_writing_restored_files(
    source, tmp_path, monkeypatch
):
    model, pin, *_ = source
    dest = tmp_path / "archive"
    decode = archive.df.unpack
    opening = Path.open

    def bad_decode(frame):
        data = decode(frame)
        return bytes([data[0] ^ 1]) + data[1:]

    def observed(path, mode="r", *args, **kwargs):
        if any(ch in mode for ch in ("x", "w", "a", "+")):
            assert path.name == "model.rqdf"
        return opening(path, mode, *args, **kwargs)

    monkeypatch.setattr(archive.df, "unpack", bad_decode)
    monkeypatch.setattr(Path, "open", observed)
    with pytest.raises(ValueError, match="Restored file digest"):
        archive.pack(model, pin, dest)
    assert not dest.exists()


def test_wrong_digest_and_malformed_inputs_cannot_publish(source, tmp_path):
    model, pin, *_ = source
    dest = tmp_path / "archive"
    restored = tmp_path / "restored"
    with pytest.raises(ValueError, match="model digest"):
        archive.pack(model, "0" * 64, dest)
    archive.pack(model, pin, dest)
    path = dest / "model.rqdf"
    raw = path.read_bytes()
    valid = tr.sha(path)
    for archive_pin, model_pin in [(valid, "0" * 64), ("0" * 64, pin)]:
        with pytest.raises(ValueError):
            archive.unpack(path, archive_pin, model_pin, restored)
        assert not restored.exists()
    offset = len(archive.MAGIC) + archive.FILE.size
    corrupt = bytearray(raw)
    corrupt[offset + archive.BLOCK.size] ^= 1
    for invalid in (corrupt, raw + b"!", raw[:-1], raw[:offset] + archive.BLOCK.pack(1, 2**32 - 1)):
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            archive.unpack(path, tr.sha(path), pin, restored)
        assert not restored.exists()


def test_combined_archive_saves_additional_bytes_and_unpacks_via_same_api(source, tmp_path):
    model, pin, *_ = source
    for name, rans in (("original", False), ("combined", True)):
        archive.pack(model, pin, tmp_path / name, rans=rans)
    combined = tmp_path / "combined"
    data = combined / "model.rqdf"
    receipt = tr._read(combined / "receipt.json")
    assert receipt["format"] == archive.ANS_FORMAT
    assert receipt["artifact_bytes"] < (tmp_path / "original/model.rqdf").stat().st_size
    assert sum(receipt["rans_saved_bytes"].values()) > 0
    total = receipt["source_bytes"] - receipt["bf16_bytes"] + receipt["bf16_encoded_bytes"]
    total -= sum(receipt["rans_saved_bytes"].values())
    assert total + receipt["framing_bytes"] == data.stat().st_size
    restored = tmp_path / "restore"
    assert archive.unpack(data, receipt["archive_sha256"], pin, restored) == pin
    for name in archive._paths():
        assert (restored / name).read_bytes() == (model / name).read_bytes()
    raw = data.read_bytes()
    for corrupt in (archive.MAGIC + raw[len(archive.MAGIC) :], raw[:-4]):
        data.write_bytes(corrupt)
        with pytest.raises(ValueError):
            archive.unpack(data, tr.sha(data), pin, tmp_path / "bad")
        assert not (tmp_path / "bad").exists()
