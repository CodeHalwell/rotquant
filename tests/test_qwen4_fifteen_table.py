"""Check the fixed E15 precision policy and verified incremental table build."""

import hashlib
import json

import pytest
import torch

from scripts import qwen4_fifteen_table as fifteen
from scripts import qwen4_small_table as table


def test_e15_policy_and_exact_tensor_budget():
    bits = fifteen.plan()
    assert [i for i, b in enumerate(bits) if b == 2] == [15, 21, 32, 38, 65, 88]
    assert bits.count(1) == 122
    total = sum(table.base.ROWS * table.ROW_BYTES[b] + table.WIDTH for b in bits) + 4 * 4
    assert total == 4_525_117_760


def _source(cache):
    cache.mkdir()
    inventory = {}
    generator = torch.Generator().manual_seed(317)
    for i in range(table.base.PARTS):
        x = torch.randn(table.base.ROWS, table.WIDTH, generator=generator).bfloat16()
        raw = x.view(torch.uint8).numpy().tobytes()
        spec = {
            "shard": "original.safetensors",
            "start": 8 + i * len(raw),
            "stop": 8 + (i + 1) * len(raw),
            "dtype": "BF16",
            "shape": list(x.shape),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        inventory[f"{table.base.PREFIX}{i}.weight"] = spec
        table.base.prep._file(cache, spec).write_bytes(raw)
    data = {
        "revision": table.base.prep.REVISION,
        "audit_sha256": table.base.prep.DIGEST,
        "inventory": inventory,
    }
    path = cache / "sources.json"
    path.write_text(json.dumps(data))
    return fifteen._sha256(path)


@pytest.fixture
def sample(monkeypatch, tmp_path):
    monkeypatch.setattr(table.base, "PARTS", 4)
    monkeypatch.setattr(table.base, "ROWS", 7)
    monkeypatch.setattr(fifteen, "W2", (2,))
    cache, model = tmp_path / "cache", tmp_path / "corrected"
    source = _source(cache)
    prior = table.compress(cache, model / "ngram", bits=[1, 2, 2, 2], device="cpu")
    manifest = model / "manifest.json"
    manifest.write_text(json.dumps({"source_sha256": source, "table": prior}))
    config, _ = table._manifest(model / "ngram", prior["manifest_sha256"])
    config["layout"]["bits"] = [1, 1, 2, 1]
    monkeypatch.setattr(fifteen, "_CONFIG", table.base._digest(config))
    monkeypatch.setattr(fifteen, "CHECKPOINT", fifteen._sha256(manifest))
    monkeypatch.setattr(fifteen, "SOURCE", source)
    return cache, model, tmp_path / "trial" / "ngram"


def test_resume_refits_only_missing_ternary_and_links_remaining_shards(sample, monkeypatch):
    cache, model, output = sample
    _, specs = table.base._sources(cache)
    for i in (0, 2):
        # The original rows are never read for a reusable ternary or W2 shard.
        table.base.prep._file(cache, specs[i]).unlink()
    calls = []
    pack = table._pack

    def interrupted(source, i, bits, book, device):
        calls.append((i, bits))
        if i == 3 and len(calls) == 2:
            raise InterruptedError
        return pack(source, i, bits, book, device)

    monkeypatch.setattr(table, "_pack", interrupted)
    with pytest.raises(InterruptedError):
        fifteen.build(*sample, device="cpu")
    with pytest.raises(ValueError, match="completed"):
        fifteen.metadata(output)
    report = fifteen.build(*sample, device="cpu")
    assert report["bits"] == [1, 1, 2, 1]
    assert report["artifact_bytes"] == sum(p.stat().st_size for p in output.iterdir())
    assert report == fifteen.metadata(output) == fifteen.build(*sample, device="cpu")
    assert calls == [(1, 1), (3, 1), (3, 1)]
    for i in (0, 2):
        reused = next(output.glob(f"{i:03d}-*.safetensors"))
        assert reused.samefile(model / "ngram" / reused.name)
    assert fifteen._sha256(model / "manifest.json") == fifteen.CHECKPOINT


def test_pin_checks_and_separate_destination(sample):
    cache, model, output = sample
    with pytest.raises(ValueError, match="separate"):
        fifteen.build(cache, model, model / "ngram", device="cpu")
    (cache / "sources.json").write_text("{}")
    with pytest.raises(ValueError, match="source cache"):
        fifteen.build(*sample, device="cpu")
    (model / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="corrected model"):
        fifteen.build(*sample, device="cpu")
    assert not output.exists()


def test_modified_refit_and_extra_output_rejected(sample):
    _, _, output = sample
    fifteen.build(*sample, device="cpu")
    extra = output / "extra"
    extra.touch()
    with pytest.raises(FileExistsError, match="Unexpected"):
        fifteen.metadata(output)
    extra.unlink()
    next(output.glob("001-*.safetensors")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        fifteen.metadata(output)
    with pytest.raises(ValueError, match="checksum"):
        fifteen.build(*sample, device="cpu")
