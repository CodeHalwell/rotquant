"""Offline tests for full-table compression and selective Qwen4 PLE lookups."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("safetensors")

from rotquant.quantize import QuantConfig, Quantizer
from rotquant.rotate import RandomizedHadamard
from scripts import probe_qwen4_ngram as probe
from scripts import qwen4_ngram_table as table


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(table, "PARTS", 3)
    monkeypatch.setattr(table, "ROWS", 11)
    monkeypatch.setattr(table, "BATCH", 5)
    path = tmp_path / "cache"
    path.mkdir()
    rng = torch.Generator().manual_seed(17)
    x = (torch.randn(table.PARTS, table.ROWS, table.WIDTH, generator=rng) * 0.07).bfloat16()
    x[0, 1].zero_()
    x[1, 0] *= 1e-5
    inventory = {}
    for i in reversed(range(table.PARTS)):
        raw = x[i].view(torch.uint8).numpy().tobytes()
        spec = {
            "shard": "model.safetensors",
            "shape": list(x[i].shape),
            "dtype": "BF16",
            "start": 8 + len(raw) * i,
            "stop": 8 + len(raw) * (i + 1),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        table.prep._file(path, spec).write_bytes(raw)
        inventory[f"{table.PREFIX}{i}.weight"] = spec
    data = {
        "revision": table.prep.REVISION,
        "audit_sha256": table.prep.DIGEST,
        "inventory": inventory,
    }
    (path / "sources.json").write_text(json.dumps(data))
    return path, x, tmp_path / "packed"


def test_table_is_bound_to_exact_teacher_shards(cache):
    path, _, out = cache
    digest = table.compress(path, out, 3, "cpu")["manifest_sha256"]
    table.verify_sources(path, out, digest)
    metadata = path / "sources.json"
    source = json.loads(metadata.read_bytes())
    source["inventory"][table.PREFIX + "0.weight"]["sha256"] = "0" * 64
    metadata.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="teacher source"):
        table.verify_sources(path, out, digest)


@pytest.mark.parametrize("bits", (3, 4))
@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@torch.inference_mode()
def test_packed_rows_and_metrics_match_original_probe(bits, device, cache):
    path, x, out = cache
    report = table.compress(path / "sources.json", out, bits, device)
    assert report["artifact_bytes"] == sum(p.stat().st_size for p in out.iterdir())
    assert report["source_bytes"] == x.nbytes
    json.dumps(report, allow_nan=False)
    path.rename(path.with_name("unavailable"))
    lookup = table.load_table(out, report["manifest_sha256"], device)
    assert lookup.weight.device.type == device
    assert lookup.weight.numel() == 0
    assert lookup.nbytes == report["tensor_bytes"]
    assert lookup.scales.dtype == torch.float16
    assert lookup.words.dtype == torch.int32
    q = Quantizer(
        QuantConfig(
            bits=bits, group_size=128, codebook="gaussian", scale="mse_search", scale_bits=16
        )
    )
    reference = []
    for i, rows in enumerate(x.to(device)):
        rotation = RandomizedHadamard(128, block=128, seed=i)
        fit = q.quantize_weight(rotation.rotate_weight(rows.float()))
        start = i * table.ROWS
        assert torch.equal(lookup.words[start : start + len(rows)].flatten(), fit.packed.data)
        assert torch.equal(lookup.scales[start : start + len(rows)], fit.scales)
        reference.append(rotation.inverse_activation(fit.dequantize()).bfloat16().float())
    expected = torch.cat(reference)
    ids = torch.tensor([[[32, 0, 11], [10, 22, 32], [21, 1, 2]]], device=device).transpose(1, 2)
    assert torch.equal(lookup.lookup(ids), expected[ids])
    assert torch.equal(lookup(ids.int()), expected[ids])
    assert torch.equal(lookup(ids[0, 1, 0]), expected[0])
    assert lookup(ids[:, :0]).shape == (1, 0, 3, 128)
    invalid = torch.tensor([-(2**63), -1, len(expected), 2**63 - 1], device=device)
    assert torch.count_nonzero(lookup(invalid)) == 0
    with pytest.raises(ValueError, match="integer"):
        lookup(ids.float())
    actual = lookup(torch.arange(len(expected), device=device))
    assert actual.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    metrics = probe._metrics(x.flatten(0, 1), actual.cpu())
    for key in ("mse", "relative_squared_error", "mean_row_cosine", "zero_source_rows"):
        assert report[key] == pytest.approx(metrics[key], rel=1e-6)


def test_resumes_only_committed_matching_parts(cache, monkeypatch):
    path, _, out = cache
    pack = table._pack
    calls = []

    def fail_second(source, i, q, device):
        calls.append(i)
        if len(calls) == 2:
            raise InterruptedError
        return pack(source, i, q, device)

    monkeypatch.setattr(table, "_pack", fail_second)
    with pytest.raises(InterruptedError):
        table.compress(path, out, device="cpu")
    assert len(list(out.iterdir())) == 1
    with pytest.raises(ValueError, match="Incompatible"):
        table.compress(path, out, 4, "cpu")
    report = table.compress(path, out, device="cpu")
    assert report == table.compress(path, out, device="cpu")
    assert calls == [0, 1, 1, 2]
    with pytest.raises(ValueError, match="manifest checksum"):
        table.load_table(out, "0" * 64, "cpu")
    bad = next(out.glob("001-*.safetensors"))
    bad.write_bytes(bad.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        table.load_table(out, report["manifest_sha256"], "cpu")
    with pytest.raises(ValueError, match="checksum"):
        table.compress(path, out, device="cpu")


def test_rejects_wrong_source_or_unrelated_destination(cache):
    path, _, out = cache
    with pytest.raises(ValueError, match="W3 or W4"):
        table.compress(path, out, 2, "cpu")
    out.mkdir()
    extra = out / "unrelated"
    extra.write_text("protected")
    with pytest.raises(FileExistsError):
        table.compress(path, out, device="cpu")
    assert extra.read_text() == "protected"
    extra.unlink()
    src = next(path.glob("*.bin"))
    src.write_bytes(bytes(src.stat().st_size))
    with pytest.raises(ValueError, match="checksum"):
        table.compress(path, out, device="cpu")
    data = json.loads((path / "sources.json").read_bytes())
    data["inventory"].popitem()
    (path / "sources.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Incomplete"):
        table.compress(path, out, device="cpu")


@torch.inference_mode()
def test_official_ngram_hash_with_reloaded_table(cache):
    qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    path, _, out = cache
    report = table.compress(path, out, device="cpu")
    lookup = table.load_table(out, report["manifest_sha256"], device="cpu")
    cfg = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=1,
        vocab_size=47,
        ngram_vocab_size_base=11,
        seed=7,
        eos_token_id=1,
        make_ngram_vocab_size_divisible_by=1,
    )
    embedding = qwen.Qwen4MoeTextNGramEmbedding(cfg, 256, layer_idx=1)
    ids = torch.tensor([[8, 2, 3, 1, 4, 1, 8]])
    embedding.ngram_embedding.weight.copy_(lookup(torch.arange(embedding.total_vocab_size)))
    expected = embedding(ids, cache=None)
    embedding.ngram_embedding = lookup
    assert torch.equal(embedding(ids, cache=None), expected)
