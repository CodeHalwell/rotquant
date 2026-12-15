"""Offline exact-row checks with tiny CPU mmap shards."""

import hashlib
import json

import pytest
import torch

from scripts import qwen4_half_table as half


@pytest.fixture
def sample(tmp_path, monkeypatch):
    n, rows, width = 3, 7, 128
    monkeypatch.setattr(half.base, "PARTS", n)
    monkeypatch.setattr(half.base, "ROWS", rows)
    monkeypatch.setattr(half.small, "BATCH", 8)
    source = torch.randn(n, rows, width, generator=torch.Generator().manual_seed(831)).bfloat16()
    source[0, 0, 0] = -0.0
    inventory = {}
    for i in reversed(range(n)):
        data = source[i].view(torch.uint8).numpy().tobytes()
        spec = {
            "dtype": "BF16",
            "shape": [rows, width],
            "shard": "model.safetensors",
            "start": 8 + i * len(data),
            "stop": 8 + (i + 1) * len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        inventory[f"{half.base.PREFIX}{i}.weight"] = spec
        half.base.prep._file(tmp_path, spec).write_bytes(data)
    meta = {
        "revision": half.base.prep.REVISION,
        "audit_sha256": half.base.prep.DIGEST,
        "inventory": inventory,
    }
    raw = json.dumps(meta).encode()
    (tmp_path / "sources.json").write_bytes(raw)
    monkeypatch.setattr(half, "SOURCE", hashlib.sha256(raw).hexdigest())
    return tmp_path, inventory, source.flatten(0, 1)


def test_exact_bits_shapes_and_memory(sample):
    cache, inventory, ref = sample
    table = half.load_table(cache, inventory, "cpu")
    assert table.weight.device.type == "cpu" and table.weight.numel() == 0
    assert table.host_nbytes == ref.nbytes == table.nbytes
    assert not table.state_dict()
    ids = torch.arange(len(ref)).view(3, 7).T.int()
    rows = table(ids)
    assert rows.dtype == torch.bfloat16
    assert rows.shape == (7, 3, 128)
    assert torch.equal(rows.view(torch.int16), ref[ids].view(torch.int16))
    assert torch.equal(table.lookup(torch.tensor(14)), ref[14])
    assert table(ids[:0]).shape == (0, 3, 128)
    assert table.counters["hits"] == 1
    assert table.counters["source_bytes_read"] == ref.nbytes
    assert table.counters["packed_bytes_read"] == 0
    with pytest.raises(ValueError, match="integer"):
        table(ids.float())


def test_deduplicated_cold_reads_and_warm_lru(sample, monkeypatch):
    cache, inventory, ref = sample
    table = half.load_table(cache, inventory, "cpu", cache_rows=2)
    assert table.nbytes == 2 * 128 * 2
    ids = torch.tensor([1, 15, 1, 15])
    assert torch.equal(table(ids), ref[ids])
    assert table.counters["misses"] == 4
    assert table.counters["gathered_rows"] == 2
    with monkeypatch.context() as context:
        # Warm calls must not access any mapped source.
        context.setattr(table, "_mapped", None)
        assert torch.equal(table(ids), ref[ids])
    assert table.counters["hits"] == 4 and table.counters["source_bytes_read"] == 512
    table(torch.tensor([7, 1]))
    table(torch.tensor(11))
    assert torch.equal(table(torch.tensor(1)), ref[1])
    assert table.counters["evictions"] == 2 and table.counters["gathered_rows"] == 4
    assert table(torch.tensor([-1, len(ref), 2**63 - 1])).count_nonzero() == 0
    assert table.counters["invalid_rows"] == 3
    uncached = half.load_table(cache, inventory, "cpu", cache_rows=0)
    assert torch.equal(uncached(ids), uncached(ids))
    assert uncached.counters["gathered_rows"] == 4 and uncached.nbytes == 0
    for bad in (-1, True):
        with pytest.raises(ValueError, match="cache_rows"):
            half.load_table(cache, inventory, "cpu", cache_rows=bad)


@pytest.mark.parametrize("delta", [-1, 1])
def test_even_trusted_cache_requires_exact_lengths(sample, delta):
    cache, inventory, _ = sample
    path = half.base.prep._file(cache, next(iter(inventory.values())))
    data = path.read_bytes()
    path.write_bytes(data[:-1] if delta < 0 else data + b"X")
    with pytest.raises(ValueError, match="sized"):
        half.load_table(cache, inventory, "cpu", verify=False)


def test_digest_inventory_and_optional_rehash(sample):
    cache, inventory, _ = sample
    with pytest.raises(ValueError, match="inventory"):
        half.load_table(cache, {}, "cpu", verify=False)
    path = half.base.prep._file(cache, next(iter(inventory.values())))
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="checksum"):
        half.load_table(cache, inventory, "cpu")
    half.load_table(cache, inventory, "cpu", verify=False)
    meta = cache / "sources.json"
    meta.write_bytes(meta.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        half.load_table(cache, inventory, "cpu", verify=False)
