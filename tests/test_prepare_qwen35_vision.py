"""Offline checks for byte-bound hybrid vision donors and receipts."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from rotquant.vision_packing import unpack_vision
from scripts import prepare_qwen35_vision as prepare

KEY = "model.visual.blocks.0.attn.qkv.weight"
BIAS = "model.visual.blocks.0.attn.qkv.bias"


@pytest.fixture
def case(tmp_path, monkeypatch):
    source = tmp_path / "original.safetensors"
    save_file(
        {
            KEY: torch.randn(8, 128, generator=torch.Generator().manual_seed(54)).half(),
            BIAS: torch.full((8,), 100).half(),
        },
        source,
    )
    monkeypatch.setattr(prepare, "AUX_HASH", prepare.digest(source))
    return source, tmp_path / "cache"


def test_cli_matches_hybrid_consumer_and_rebuilds_byte_identically(case, tmp_path, capsys):
    source, cache = case
    prepare.main(["--source", str(source), "--cache", str(cache)])
    reports = json.loads(capsys.readouterr().out)
    repeat = prepare.prepare(source, tmp_path / "fresh")
    original = load_file(source)
    assert len(list(cache.iterdir())) == 6
    for bits in (4, 5, 6):
        packed = cache / f"vision-{bits}.safetensors"
        receipt = json.loads((cache / f"vision-{bits}.json").read_text())
        assert receipt == repeat[bits] == reports[str(bits)]
        assert receipt["sha256"] == prepare.digest(packed)
        assert receipt["packed_bytes"] == packed.stat().st_size
        assert receipt["format"] == f"rotquant-vision-w{bits}-v1"
        assert receipt["matrices"] == receipt["retained_tensors"] == 1
        restored = tmp_path / f"decoded-{bits}.safetensors"
        unpack_vision(packed, restored, expected_bits=bits)
        decoded = load_file(restored)
        error = (decoded[KEY].float() - original[KEY].float()).square().sum().item()
        norm = sum(x.float().square().sum().item() for x in original.values())
        assert receipt["relative_l2"] == pytest.approx((error / norm) ** 0.5)


@pytest.mark.parametrize("name", ["vision-4.safetensors", "vision-6.json"])
def test_existing_files_block_entire_run(case, name):
    source, cache = case
    cache.mkdir()
    (cache / name).write_bytes(b"prior")
    with pytest.raises(FileExistsError):
        prepare.prepare(source, cache)
    assert list(cache.iterdir()) == [cache / name]
    assert (cache / name).read_bytes() == b"prior"


def test_wrong_source_and_bad_roundtrip_do_not_publish(case, monkeypatch):
    source, cache = case
    monkeypatch.setattr(prepare, "AUX_HASH", "bad")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.prepare(source, cache)
    assert not cache.exists()
    monkeypatch.setattr(prepare, "AUX_HASH", prepare.digest(source))

    def wrong(packed, restored, *, expected_bits):
        save_file({KEY: torch.ones(8, 128).half()}, restored)

    monkeypatch.setattr(prepare, "unpack_vision", wrong)
    with pytest.raises(ValueError, match="keys"):
        prepare.prepare(source, cache)
    assert not list(cache.iterdir())


def test_nonfinite_and_changed_retained_tensors_fail(case, tmp_path):
    source, _ = case
    raw = load_file(source)
    broken = tmp_path / "bad"
    raw[KEY][0, 0] = float("nan")
    save_file(raw, broken)
    with pytest.raises(ValueError, match="relative L2"):
        prepare._relative_l2(source, broken)
    raw[BIAS][0] = 0
    save_file(raw, broken)
    with pytest.raises(ValueError, match="retained"):
        prepare._relative_l2(source, broken)
