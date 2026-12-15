"""Round-trip Qwen4 mixed expert bytes without deserialising or rewriting headers."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from scripts import qwen4_routed_delta as delta
from scripts.qwen4_small_fit import COST, GROUPS

_LAYER = "layer00.safetensors"


def _write_layer(root, trial):
    bits = [1, 2, 3, 4] * 6
    if trial:
        bits[0] = 4
    blocks = [torch.full((COST[b],), i, dtype=torch.uint8) for i, b in enumerate(bits)]
    if trial:
        blocks[1][-1] += 1  # One new code requires its entire projection.
        blocks[2][2:4] += 1  # Sparse FP16 word.
        blocks[3][: 2 * 999] += 1  # Dense mask.
        blocks[4][: 2 * GROUPS] += 1  # All scales.
    data = {
        "bits": torch.tensor(bits).reshape(-1, 3),
        "codes": torch.cat(blocks),
        "signs": torch.ones((8, 2048), dtype=torch.int8),
        "down_signs": torch.ones((8, 512), dtype=torch.int8),
        "router": torch.ones((8, 2048), dtype=torch.bfloat16),
        "shared": torch.full((50,), 2 if trial else 3, dtype=torch.bfloat16),
        **{f"book{b}": torch.arange(max(3, 2**b), dtype=torch.float32) for b in COST},
    }
    root.mkdir()
    save_file(data, root / _LAYER, metadata={"trial": str(trial), "source": "Qwen4"})


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setattr(delta, "_SHARD", 300_000)
    monkeypatch.setattr(delta, "_LAYERS", 1)
    base, trial = tmp_path / "original", tmp_path / "new"
    _write_layer(base, False)
    _write_layer(trial, True)
    return base, trial, tmp_path / "delta", tmp_path / "restored"


def test_header_precision_and_fp16_scale_changes_round_trip(roots):
    base, trial, transfer, restored = roots
    entries = delta.pack(base, trial, transfer)
    assert json.loads((transfer / "index.json").read_bytes()) == entries
    assert len(entries) > 3
    for item in entries:
        data = (transfer / item["path"]).read_bytes()
        assert item["bytes"] == len(data) <= delta._SHARD
        assert item["sha256"] == hashlib.sha256(data).hexdigest()
    # Two complete projections plus the changed tensor bytes, original header
    # and only the indicated FP16 words, including sparse indices or a bitmask.
    target = (trial / _LAYER).read_bytes()
    overhead = 8 + int.from_bytes(target[:8], "little") + 24 * 8 + 50 * 2
    scales = 4 + GROUPS // 8 + 999 * 2 + GROUPS * 2
    binaries = sum(r["bytes"] for r in entries if r["path"].endswith(".bin"))
    assert binaries == COST[4] + COST[2] + scales + overhead
    delta.restore(base, transfer, restored)
    assert (restored / _LAYER).read_bytes() == target
    with pytest.raises(FileExistsError):
        delta.pack(base, trial, transfer)
    with pytest.raises(FileExistsError):
        delta.restore(base, transfer, restored)


def test_identical_experts_transfer_only_header(roots):
    base, _, transfer, restored = roots
    entries = delta.pack(base, base, transfer)
    raw = (base / _LAYER).read_bytes()
    assert entries[0]["bytes"] == 8 + int.from_bytes(raw[:8], "little")
    delta.restore(base, transfer, restored)
    assert (restored / _LAYER).read_bytes() == raw


def test_wrong_source_and_damaged_shard_never_publish(roots):
    base, trial, transfer, restored = roots
    entries = delta.pack(base, trial, transfer)
    with pytest.raises(ValueError, match="Base mismatch"):
        delta.restore(trial, transfer, restored)
    assert not restored.exists()
    path = transfer / entries[0]["path"]
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        delta.restore(base, transfer, restored)
    assert not restored.exists()
    entries[0]["sha256"] = hashlib.sha256(data).hexdigest()
    (transfer / "index.json").write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Reconstruction mismatch"):
        delta.restore(base, transfer, restored)
    assert not restored.exists()


def test_manifest_and_precision_mismatch_rejected_before_export(roots):
    base, trial, transfer, _ = roots
    (trial / "manifest.json").write_text('{"layers":[]}')
    with pytest.raises(ValueError, match="Manifest mismatch"):
        delta.pack(base, trial, transfer)
    assert not transfer.exists()
    (trial / "manifest.json").unlink()
    path = trial / _LAYER
    data = bytearray(path.read_bytes())
    data[delta._layout(data)["bits"][0]] = 0
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Invalid precision"):
        delta.pack(base, trial, transfer)
    assert not transfer.exists()
