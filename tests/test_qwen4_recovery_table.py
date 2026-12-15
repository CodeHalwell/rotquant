"""Check the hybrid's sampled budget allocation and split-host PLE rebuild."""

import itertools
import json

import pytest
import torch

pytest.importorskip("safetensors")
from test_qwen4_small_table import sample as sample  # noqa: PLC0414 - export the pytest fixture

from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_recovery_table as recovery
from scripts import qwen4_small_table as table


@pytest.fixture
def upgrade(sample, monkeypatch):
    cache, _, prior = sample
    receipt = table.compress(cache, prior, bits=[1, 2, 3, 1], device="cpu")
    config, _ = table._manifest(prior, receipt["manifest_sha256"])
    monkeypatch.setattr(hybrid, "BASE_TABLE", receipt["manifest_sha256"])
    config["layout"]["bits"] = [2, 3, 3, 3]
    monkeypatch.setattr(recovery, "W3", (1, 2, 3))
    monkeypatch.setattr(recovery, "CHANGED", (0, 1, 3))
    monkeypatch.setattr(recovery, "CONFIG", table.base._digest(config))
    delta = prior.parent / "delta"
    return cache, prior, delta, prior.parent / "merged"


def test_allocation_matches_exhaustive_search(sample):
    cache, _, _ = sample
    sample_rows = table.probe(cache, device="cpu", rows=11)
    old = [1, 2, 3, 1]
    costs = table.ROW_BYTES
    choices = list(itertools.product(*(range(b, 4) for b in old)))

    def cost(bits):
        return sum(costs[b] - costs[a] for a, b in zip(old, bits, strict=True)) * table.base.ROWS

    def loss(bits):
        return sum(r[str(b)]["mse"] for r, b in zip(sample_rows["by_part"], bits, strict=True))

    for budget in {cost(bits) for bits in choices}:
        expected = min(loss(bits) for bits in choices if cost(bits) <= budget)
        chosen = recovery.allocation(sample_rows, old, budget)
        assert loss(chosen) == pytest.approx(expected)
        assert cost(chosen) <= budget


def test_delta_matches_full_refit_and_reuses_unchanged_shard(upgrade):
    cache, prior, delta, out = upgrade
    full = prior.parent / "full"
    ref = table.compress(cache, full, bits=[2, 3, 3, 3], device="cpu")
    # An unchanged source part is not read during the delta build.
    root, specs = table.base._sources(cache)
    table.base.prep._file(root, specs[2]).unlink()
    receipt = recovery.pack(cache, delta, "cpu")
    assert receipt["bytes"] == sum(p.stat().st_size for p in delta.iterdir())
    assert len(list(delta.glob("*.safetensors"))) == 3
    digest = receipt["delta_sha256"]
    report = recovery.apply(prior, delta, digest, out)
    assert next(prior.glob("002-*")).samefile(next(out.glob("002-*")))
    assert report["relative_squared_error"] == ref["relative_squared_error"]
    assert hybrid._table(out, report["manifest_sha256"]) == report["artifact_bytes"]
    ids = torch.arange(table.base.ROWS * table.base.PARTS)
    got = table.load_table(out, report["manifest_sha256"], device="cpu")
    want = table.load_table(full, ref["manifest_sha256"], device="cpu")
    assert torch.equal(got(ids), want(ids))
    with pytest.raises(FileExistsError):
        recovery.apply(prior, delta, digest, out)


def test_reject_corrupt_or_incomplete_delta_before_publish(upgrade):
    cache, prior, delta, out = upgrade
    digest = recovery.pack(cache, delta, "cpu")["delta_sha256"]
    with pytest.raises(ValueError, match="checksum"):
        recovery.apply(prior, delta, "0" * 64, out)
    payload = next(delta.glob("*.safetensors"))
    payload.write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        recovery.apply(prior, delta, digest, out)
    marker = delta / "delta.json"
    receipt = json.loads(marker.read_bytes())
    receipt["parts"].pop()
    marker.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="coverage"):
        recovery.apply(prior, delta, recovery._sha256(marker), out)
    assert not out.exists()
    hybrid._table(prior, hybrid.BASE_TABLE)


def test_wrong_source_digest_stops_packing(upgrade):
    cache, _, delta, _ = upgrade
    path = cache / "table.json"
    index = json.loads(path.read_bytes())
    next(iter(index["inventory"].values()))["sha256"] = "a" * 64
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="sources"):
        recovery.pack(cache, delta, "cpu")
    assert not delta.exists()
