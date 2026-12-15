"""Offline Qwen4 body packing, protected tensor and integrity checks."""

import json

import pytest
import torch

from rotquant.pack import pack_indices
from scripts import qwen4_small_body as body

QKV = "layers.0.linear_attn.in_proj_qkv.weight"
OUT = "layers.1.linear_attn.out_proj.weight"
GATE = "layers.0.linear_attn.in_proj_a.weight"
HASH = "layers.1.ple.ple_embedding.layer_multipliers"


def _source(root, index, tensor):
    spec = {
        "shard": f"part{index}.safetensors",
        "shape": list(tensor.shape),
        "start": 8,
        "stop": 8 + tensor.nbytes,
        "dtype": "BF16" if tensor.dtype == torch.bfloat16 else "I64",
    }
    file = body.prep._file(root, spec)
    file.write_bytes(tensor.view(torch.uint8).numpy().tobytes())
    spec["sha256"] = body._sha256(file)
    return spec


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    rng = torch.Generator().manual_seed(175)
    state = {
        k: (torch.randn(n, 256, generator=rng) * 0.021).bfloat16()
        for k, n in zip((*body.VOCAB, QKV, OUT, GATE), (131, 131, 128, 128, 32), strict=True)
    }
    state[QKV][0].zero_()
    state[HASH] = torch.tensor([1, 1236547890123, 8589934599])
    inventory = {
        k if k == body.HEAD else body.TEXT + k: _source(root, i, v)
        for i, (k, v) in enumerate(state.items())
    }
    for key in ("layers.2.mlp.gate.weight", "layers.1." + body.prep.TABLE + "0.weight"):
        inventory[body.TEXT + key] = {"shard": "must_not_load"}
    data = {
        "revision": body.prep.REVISION,
        "audit_sha256": body.prep.DIGEST,
        "inventory": inventory,
    }
    (root / "sources.json").write_text(json.dumps(data))
    monkeypatch.setattr(body, "COUNT", len(state))
    monkeypatch.setattr(body, "SOURCE_BYTES", sum(v.nbytes for v in state.values()))
    monkeypatch.setattr(body, "CHUNK", 16384)
    return root, tmp_path / "packed", state


@pytest.mark.parametrize("bits", [4, 5, 6])
def test_packing_matches_standard_words(bits):
    codes = torch.arange(128 * 7).reshape(-1, 128) % (1 << bits)
    assert torch.equal(body._words(codes, bits), pack_indices(codes, bits).data)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_mixed_body_exact_protection_and_quality(synthetic, device):
    root, output, state = synthetic
    receipt = body.compress(
        root, output, device=device, bits=4, vocab_bits=5, overrides={QKV: 6, OUT: 16}
    )
    assert receipt["source_sha256"] == body._sha256(root / "sources.json")
    assert receipt["source_bytes"] == sum(v.nbytes for v in state.values())
    assert receipt["quantized"] == 3
    size = sum(f.stat().st_size for f in output.iterdir())
    assert receipt["artifact_bytes"] == size < receipt["source_bytes"]
    assert receipt["tensor_bytes"] < size
    result = body.load_body(output, receipt["manifest_sha256"], device=device)
    assert set(result) == set(state)
    for name in (GATE, OUT, HASH):
        assert torch.equal(result[name], state[name])
    for name in (*body.VOCAB, QKV):
        assert result[name].device.type == "cpu" and result[name].dtype == torch.bfloat16
        error = (result[name].float() - state[name].float()).square().sum()
        bound = 0.0007 if name == QKV else 0.0025
        assert 0 < error < bound * state[name].float().square().sum()
    assert not result[QKV][0].count_nonzero()
    assert not torch.equal(result[body.VOCAB[0]], result[body.HEAD])


def test_reject_overwrite_and_changed_digests(synthetic):
    root, output, _ = synthetic
    info = body.compress(root, output, bits=4, vocab_bits=4, device="cpu")
    digest = info["manifest_sha256"]
    with pytest.raises(FileExistsError):
        body.compress(root, output, device="cpu")
    with pytest.raises(ValueError, match="manifest digest"):
        body.load_body(output, "0" * 64, device="cpu")
    payload = output / body.PAYLOAD
    with payload.open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="payload digest"):
        body.load_body(output, digest, device="cpu")
    with next(root.glob("*.bin")).open("r+b") as f:
        old = f.read(1)
        f.seek(0)
        f.write(bytes([old[0] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        body.compress(root, root / "changed", bits=4, vocab_bits=4, device="cpu")
    assert not (root / "changed").exists()


def test_invalid_plans_and_suffix_overrides(synthetic):
    root, output, _ = synthetic
    inventory, _ = body._inventory(root)
    entries = body._plan(inventory, 4, 6, {"linear_attn.in_proj_qkv.weight": 5})
    assert [entries[k]["bits"] for k in (*body.VOCAB, QKV, OUT, GATE)] == [6, 6, 5, 4, 16]
    with pytest.raises(ValueError, match="Unknown"):
        body.compress(root, output, overrides={"unknown": 5})
    with pytest.raises(ValueError, match="Ambiguous"):
        body.compress(root, output, overrides={QKV: 6, "in_proj_qkv.weight": 5})
    with pytest.raises(ValueError, match="group-aligned"):
        body.compress(root, output, overrides={HASH: 5})
    with pytest.raises(ValueError, match="W4"):
        body.compress(root, output, bits=3)
    assert not output.exists()
