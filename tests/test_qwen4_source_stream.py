"""Exercise the diagnostic streamer with a tiny in-memory range source."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from scripts import qwen4_source_stream as s


@pytest.fixture
def source(tmp_path, monkeypatch):
    q = s.q
    monkeypatch.setattr(s.ple, "PARTS", 3)
    monkeypatch.setattr(s.ple, "ROWS", 214)
    monkeypatch.setattr(s.ple, "WIDTH", 8)
    monkeypatch.setattr(s, "RESERVE", 0)
    monkeypatch.setattr(q, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    names = [
        q.EMBED,
        q.PREFIX + "0.w",
        q.PREFIX + "1.ple.buffer",
        q.PREFIX + "2.w",
        "lm_head.weight",
    ]
    tables = [s.ple.PREFIX + str(i) + ".weight" for i in range(3)]
    raw, inventory, calls = {}, {}, []
    for i, k in enumerate(names + tables):
        values = (
            torch.arange(3)
            if k == names[2]
            else (torch.arange(214 * 8).view(214, 8) + i * 10).bfloat16()
        )
        raw[k] = values
        inventory[k] = {
            "shape": list(values.shape),
            "dtype": "I64" if values.dtype == torch.long else "BF16",
            "start": 8,
            "stop": 8 + values.nbytes,
            "shard": f"part{i}.safetensors",
            "sha256": q._sha(values.view(torch.uint8).numpy().tobytes()),
        }

    def download(path, spec):
        name = (names + tables)[int(spec["shard"].split(".")[0][4:])]
        calls.append(name)
        data = raw[name].view(torch.uint8).numpy().tobytes()
        path.write_bytes(data)
        return q._sha(data)

    def records(split, count, offset):
        return [{"split": split, "row": i, "ids": [i] * 128} for i in range(offset, offset + count)]

    meta = tmp_path / "sources.json"
    dev = tmp_path / "rotation-dev.json"
    model = {
        "config": {},
        "layers": 3,
        "revision": "pinned",
        "inventory": inventory,
        "records": records("calibration", 8, 0) + records("test", 8, 100),
    }
    dev_rows = records("validation", 64, 8)
    meta.write_text(json.dumps(model))
    dev.write_text(json.dumps(dev_rows))
    monkeypatch.setattr(s.tr, "SOURCE", s.tr.sha(meta))
    monkeypatch.setattr(s, "RECORDS", s.tr.sha(dev))
    monkeypatch.setattr(q, "_download", download)

    def validate(rows, split):
        assert split == "dev" and rows == dev_rows

    monkeypatch.setattr(s.blind, "_data", lambda: SimpleNamespace(_validate=validate))

    def address(config, index, state, docs):
        assert index == 1 and torch.equal(state["ple.buffer"], raw[names[2]])
        assert docs == [[i] * 128 for i in range(72)]
        # No requested rows on shard 1. It must still contribute a bias.
        return torch.tensor([0, 213, 428, 641])

    monkeypatch.setattr(q, "ple_rows", address)
    return SimpleNamespace(
        meta=meta,
        records=dev,
        cache=tmp_path / "out",
        calls=calls,
        names=names,
        tables=tables,
        inventory=inventory,
        raw=raw,
        download=download,
    )


def test_stream_preserves_only_required_rows_and_verified_non_table_ranges(source):
    f = source
    pin = s.prepare(f.meta, f.records, f.cache, workers=2)
    assert pin == s.tr.sha(f.cache / "stream.json")
    report = json.loads((f.cache / "stream.json").read_bytes())
    assert report["windows"] == {"calibration": 8, "development": 64}
    assert report["ple_sha256"] == s.tr.sha(f.cache / "ple72.safetensors")
    output = load_file(f.cache / "ple72.safetensors")
    tables = torch.stack([f.raw[k] for k in f.tables])
    assert set(output) == {"ids", "rows", "bias"}
    assert torch.equal(output["rows"], tables.flatten(0, 1)[output["ids"]])
    assert torch.equal(output["bias"], tables[:, ::153].double().mean(1).float())
    assert not list((f.cache / "parts").iterdir())
    stored = f.cache / "source"
    assert len(list(stored.iterdir())) == len(f.names) * 2
    for k in f.names:
        assert torch.equal(s.q.tensor(stored, f.inventory[k]), f.raw[k])
        assert (
            s.q._file(stored, f.inventory[k]).with_suffix(".sha256").read_text()
            == f.inventory[k]["sha256"]
        )
    f.calls.clear()
    assert s.prepare(f.meta, f.records, f.cache, resume=True) == pin
    assert not f.calls
    with pytest.raises(FileExistsError):
        s.prepare(f.meta, f.records, f.cache)
    (f.cache / "ple72.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Conflicting"):
        s.prepare(f.meta, f.records, f.cache, resume=True)
    assert not f.calls


def test_resume_reuses_verified_ranges_and_compact_parts(source, monkeypatch):
    f = source

    def interrupt(path, spec):
        if spec["shard"] == f.inventory[f.tables[1]]["shard"]:
            raise InterruptedError("test interrupted")
        return f.download(path, spec)

    with monkeypatch.context() as m:
        m.setattr(s.q, "_download", interrupt)
        with pytest.raises(InterruptedError):
            s.prepare(f.meta, f.records, f.cache, workers=1)
    assert not (f.cache / "stream.json").exists()
    assert not (f.cache / "ple72.safetensors").exists()
    assert list((f.cache / "parts").glob("000-*.safetensors"))
    f.calls.clear()
    s.prepare(f.meta, f.records, f.cache, workers=1, resume=True)
    assert f.tables[1] in f.calls and f.tables[0] not in f.calls
    assert not set(f.names[:3]).intersection(f.calls)


def test_inputs_and_source_digest_checked_before_publication(source, monkeypatch):
    f = source
    for path in (f.meta, f.records):
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="digest"):
            s.prepare(f.meta, f.records, f.cache)
        path.write_bytes(original)
    assert not f.calls and not f.cache.exists()
    monkeypatch.setattr(s.q, "_download", lambda path, spec: "0" * 64)
    with pytest.raises(ValueError, match="source digest"):
        s.prepare(f.meta, f.records, f.cache)
    assert not list((f.cache / "source").iterdir())
    (f.cache / "inputs.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="inputs"):
        s.prepare(f.meta, f.records, f.cache, resume=True)


def test_offline_stream_reuses_full_df11_without_network(source, monkeypatch):
    from scripts import qwen4_df11_cache as df

    f = source
    full = f.cache.parent / "full"
    full.mkdir()
    (full / "sources.json").write_bytes(f.meta.read_bytes())
    (full / "format.json").write_bytes(
        s._json({"format": df.FORMAT, "source_sha256": s.tr.SOURCE, "full": True})
    )
    for key, spec in f.inventory.items():
        raw = s.q._file(full, spec)
        raw.write_bytes(f.raw[key].view(torch.uint8).numpy().tobytes())
        raw.with_suffix(".sha256").write_text(spec["sha256"])
        if spec["dtype"] == "BF16":
            df.convert(raw, raw.with_suffix(".rqdf"), spec)
            raw.unlink()
    monkeypatch.setattr(s, "_fetch", lambda *args: pytest.fail("unexpected network"))
    pin = s.prepare(f.meta, f.records, f.cache, workers=2, df11=full)
    assert s.prepare(f.meta, f.records, f.cache, resume=True, df11=full) == pin
    assert not f.calls
    data = load_file(f.cache / "ple72.safetensors")
    tables = torch.stack([f.raw[k] for k in f.tables])
    assert torch.equal(data["rows"], tables.flatten(0, 1)[data["ids"]])
    assert torch.equal(data["bias"], tables[:, ::153].double().mean(1).float())
    stored = f.cache / "source"
    for key in f.names:
        spec = f.inventory[key]
        payload = s.q._file(stored, spec)
        if spec["dtype"] == "BF16":
            assert not payload.exists()
            payload = payload.with_suffix(".rqdf")
        assert payload.samefile(full / payload.name)
        assert torch.equal(s._tensor(stored, key, spec, download=False), f.raw[key])
    with pytest.raises(ValueError, match="inputs"):
        s.prepare(f.meta, f.records, f.cache, resume=True)
    s.q._file(full, f.inventory[f.tables[0]]).with_suffix(".rqdf").unlink()
    with pytest.raises(ValueError, match="Missing tensor"):
        s.prepare(f.meta, f.records, f.cache.parent / "incomplete", df11=full)
