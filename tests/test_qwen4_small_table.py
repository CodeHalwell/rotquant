"""Check mixed n-gram precision, verified reuse, and bounded selective lookup."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("safetensors")

from rotquant.pack import pack_indices
from rotquant.rotate import RandomizedHadamard
from rotquant.trits import unpack_trits
from scripts import probe_qwen4_ngram as original
from scripts import qwen4_small_table as small

BITS = [1, 2, 3, 1]


@pytest.fixture
def sample(monkeypatch, tmp_path):
    monkeypatch.setattr(small.base, "PARTS", len(BITS))
    monkeypatch.setattr(small.base, "ROWS", 11)
    monkeypatch.setattr(small, "BATCH", 8)
    source = tmp_path / "source"
    source.mkdir()
    gen = torch.Generator().manual_seed(445)
    x = (torch.randn(len(BITS), 11, 128, generator=gen) * 0.04).bfloat16()
    x[:, 0].zero_()
    inventory = {}
    for i in reversed(range(len(BITS))):
        raw = x[i].view(torch.uint8).numpy().tobytes()
        spec = {
            "shard": "model.safetensors",
            "start": 8 + i * len(raw),
            "stop": 8 + (i + 1) * len(raw),
            "dtype": "BF16",
            "shape": [11, 128],
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        inventory[f"{small.base.PREFIX}{i}.weight"] = spec
        small.base.prep._file(source, spec).write_bytes(raw)
    meta = {
        "revision": small.base.prep.REVISION,
        "audit_sha256": small.base.prep.DIGEST,
        "inventory": inventory,
    }
    for name in ("sources.json", "table.json"):
        (source / name).write_text(json.dumps(meta))
    return source, x, tmp_path / "output"


def _reference(x, part, b, raw):
    r = RandomizedHadamard(128, seed=part)
    z = r.rotate_weight(x.float())
    rms = z.square().mean(1, keepdim=True).sqrt()
    if b == 1:
        scale = rms * 1.224
        for _ in range(2):
            keep = z.abs() > scale / 2
            scale = (z.abs() * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1)
        scale = scale.clamp(2**-24, 65504).half()
        codes = torch.where(z.abs() > scale.float() / 2, z.sign(), 0)
        packed_codes, packed_scales = unpack_trits(raw[:, None], 128)
        assert torch.equal(packed_codes, codes) and torch.equal(packed_scales, scale)
        rotated = scale.float() * codes
    else:
        book = small._book(b).to(z.device)
        bounds = (book[1:] + book[:-1]) / 2
        scale = rms
        for _ in range(2):
            values = book[torch.bucketize(z / scale.clamp_min(2**-24), bounds)]
            scale = (z * values).sum(1, keepdim=True) / values.square().sum(1, keepdim=True)
        scale = scale.clamp(2**-24, 65504).half()
        codes = torch.bucketize(z / scale.float(), bounds)
        words = pack_indices(codes, b).data
        assert torch.equal(raw[:, :-2].flatten().view(torch.int32), words)
        assert torch.equal(raw[:, -2:].view(torch.float16), scale)
        rotated = scale.float() * book[codes]
    return r.inverse_activation(rotated).bfloat16().float()


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@torch.inference_mode()
def test_offline_mixed_rows_match_independent_quantization_and_bytes(sample, device):
    source, x, out = sample
    report = small.compress(source / "table.json", out, bits=BITS, device=device)
    assert report["artifact_bytes"] == sum(p.stat().st_size for p in out.iterdir())
    assert report["source_bytes"] == x.nbytes
    assert report["tensor_bytes"] == 11 * (28 + 34 + 50 + 28) + 4 * 128 + (4 + 8) * 4
    digest = report["manifest_sha256"]
    small.verify_sources(source, out, digest)
    source.rename(source.with_name("hidden"))
    table = small.load_table(out, digest, device, cache_rows=2)
    assert table.weight.device.type == device
    assert table.nbytes == 2 * 128 * 2 + 4 * 128 + 48
    assert table.host_nbytes == 11 * (28 + 34 + 50 + 28)
    reference = torch.cat(
        [_reference(x[i].to(device), i, b, table._mapped[i].to(device)) for i, b in enumerate(BITS)]
    )
    ids = torch.arange(len(reference), device=device)
    actual = table(ids)
    assert actual.dtype == torch.float32
    assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
    assert table.counters["packed_bytes_read"] == table.host_nbytes
    assert table.counters["cached_rows"] == 2
    reordered = torch.tensor([[2, 12, 25], [35, 25, 12]], device=device).T
    assert torch.equal(table.lookup(reordered.int()), reference[reordered])
    metrics = original._metrics(x.flatten(0, 1), actual.cpu())
    for key in ("relative_squared_error", "mse", "mean_row_cosine", "zero_source_rows"):
        assert report[key] == pytest.approx(metrics[key], rel=1e-6)


def test_row_cache_deduplication_lru_disable_and_invalid_ids(sample):
    source, _, out = sample
    digest = small.compress(source, out, bits=BITS, device="cpu")["manifest_sha256"]
    table = small.load_table(out, digest, device="cpu", cache_rows=2)
    ids = torch.tensor([1, 12, 1, 12])
    a = table(ids)
    assert table.counters["decoded_rows"] == 2
    assert table.counters["packed_bytes_read"] == 28 + 34
    assert torch.equal(a, table(ids))
    assert table.counters["hits"] == 4
    assert table.counters["misses"] == 4
    assert table.counters["decoded_rows"] == 2
    table(torch.tensor([23, 1]))
    table(torch.tensor(24))
    assert table.counters["evictions"] == 2
    assert torch.equal(table(torch.tensor(1)), a[0])
    assert table.counters["decoded_rows"] == 4
    assert table(torch.tensor([-1, 44, 2**63 - 1])).count_nonzero() == 0
    assert table.counters["invalid_rows"] == 3
    assert table(ids[:0]).shape == (0, 128)
    with pytest.raises(ValueError, match="integer"):
        table(ids.float())
    uncached = small.load_table(out, digest, device="cpu", cache_rows=0)
    assert torch.equal(uncached(ids), uncached(ids))
    assert uncached.counters["decoded_rows"] == 4 and uncached.counters["cached_rows"] == 0
    with pytest.raises(ValueError, match="cache_rows"):
        small.load_table(out, digest, device="cpu", cache_rows=-1)


def test_probe_reuse_and_resume_do_not_refit_or_overwrite(sample, monkeypatch):
    source, _, out = sample
    summary = small.probe(source, device="cpu", rows=11)
    json.dumps(summary, allow_nan=False)
    first = small.compress(source, out, bits=[1] * 4, device="cpu")
    assert first["relative_squared_error"] == summary["metrics"]["1"]["relative_squared_error"]
    reuse = [(out, first["manifest_sha256"])]
    fit = small._pack
    calls = []

    def interrupt(*args):
        calls.append(args[1])
        if len(calls) == 2:
            raise InterruptedError
        return fit(*args)

    monkeypatch.setattr(small, "_pack", interrupt)
    other = out.with_name("mixed")
    with pytest.raises(InterruptedError):
        small.compress(source, other, bits=BITS, device="cpu", reuse=reuse)
    assert len(list(other.iterdir())) == 3
    for i in (0, 3):
        path = next(out.glob(f"{i:03d}-*.safetensors"))
        assert path.samefile(other / path.name)
    report = small.compress(source, other, bits=BITS, device="cpu")
    assert report == small.compress(source, other, bits=BITS, device="cpu")
    assert calls == [1, 2, 2]
    with pytest.raises(ValueError, match="Incompatible"):
        small.compress(source, other, bits=[3] * 4, device="cpu")
    assert small.load_table(other, report["manifest_sha256"], "cpu").bits == tuple(BITS)


def test_rejects_broken_shards_and_wrong_manifest_before_use(sample):
    source, _, out = sample
    for bits in ([2, 2], [1, 2, 3, 4], [True] * 4):
        with pytest.raises(ValueError, match="precision"):
            small.compress(source, out, bits=bits, device="cpu")
    digest = small.compress(source, out, bits=BITS, device="cpu")["manifest_sha256"]
    with pytest.raises(ValueError, match="manifest checksum"):
        small.load_table(out, "0" * 64, "cpu")
    bad = next(out.glob("000-*.safetensors"))
    bad.write_bytes(bad.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        small.load_table(out, digest, "cpu")
    with pytest.raises(ValueError, match="checksum"):
        small.compress(source, out.with_name("new"), bits=BITS, device="cpu", reuse=[(out, digest)])


@torch.inference_mode()
def test_official_hash_with_selective_rows(sample):
    qwen = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    source, _, out = sample
    digest = small.compress(source, out, bits=BITS, device="cpu")["manifest_sha256"]
    table = small.load_table(out, digest, device="cpu", cache_rows=3)
    cfg = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=1,
        vocab_size=47,
        ngram_vocab_size_base=17,
        seed=7,
        eos_token_id=1,
        make_ngram_vocab_size_divisible_by=1,
    )
    embedding = qwen.Qwen4MoeTextNGramEmbedding(cfg, 256, layer_idx=1)
    ids = torch.tensor([[8, 2, 3, 1, 4, 1, 8]])
    embedding.ngram_embedding.weight.copy_(table(torch.arange(embedding.total_vocab_size)))
    expected = embedding(ids, cache=None)
    embedding.ngram_embedding = table
    assert torch.equal(embedding(ids, cache=None), expected)
