"""End-to-end capture from tiny synthetic source ranges, with no network."""

import json
import struct
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from scripts import qwen4_df11_direct as direct

q = direct.prep


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    output = tmp_path / "result"
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}")
    monkeypatch.setattr(q, "TOKENIZER", direct.tr.sha(tokenizer))
    monkeypatch.setattr(direct.stream, "RESERVE", 0)
    monkeypatch.setattr(q, "urlopen", lambda *a, **kw: pytest.fail("No network"))
    prefix = q.PREFIX + "1."
    table = prefix + q.TABLE + "0.weight"
    buffer = prefix + "ple.index"
    tensors = {
        q.EMBED: torch.arange(16 * 4).reshape(16, 4).bfloat16(),
        buffer: torch.tensor([0, 2]),
        table: torch.arange(32).reshape(4, 8).bfloat16(),
        "lm_head.weight": torch.arange(20).bfloat16(),
    }
    rows = [
        {"row": i, "ids": [i] * 128, "split": "test" if i >= 8 else "calibration"}
        for i in range(16)
    ]
    inventory = {}
    for i, (name, t) in enumerate(tensors.items()):
        raw = t.view(torch.uint8).numpy().tobytes()
        spec = {
            "shard": f"shard{i}",
            "start": 5,
            "stop": 5 + len(raw),
            "dtype": "I64" if t.dtype == torch.long else "BF16",
            "shape": list(t.shape),
            "sha256": q._sha(raw),
        }
        q._file(original, spec).write_bytes(raw)
        inventory[name] = spec
    monkeypatch.setattr(q, "ple_rows", lambda config, index, state, docs: state["ple.index"])
    monkeypatch.setattr(q, "_rows", lambda folder, inv, ids: q.tensor(folder, inv[table])[ids])
    compact = q._compact(original, {}, inventory, rows)
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "inventory": inventory,
                "records": rows,
                "tokenizer": q.TOKENIZER,
                "layers": 2,
                "config": {},
                "rows": compact,
            }
        )
    )
    monkeypatch.setattr(direct.tr, "SOURCE", direct.tr.sha(meta))
    calls = []

    def fetch(path, spec):
        assert path.parent != output and path.parent.parent == output.parent
        source = q._file(original, spec)
        calls.append(source.name)
        path.write_bytes(source.read_bytes())
        return direct.tr.sha(source)

    monkeypatch.setattr(q, "_download", fetch)
    return SimpleNamespace(
        args=(meta, tokenizer, output),
        out=output,
        meta=meta,
        tok=tokenizer,
        table=table,
        buffer=buffer,
        original=original,
        inv=inventory,
        tensors=tensors,
        calls=calls,
    )


def test_capture_exact_rows_and_all_range_types(inputs):
    c = inputs
    report = direct.build(*c.args, workers=2)
    assert report["bit_exact"] and report["full"] and report["tensors"] == len(c.inv)
    assert report["cache_bytes"] == direct.tr._bytes(c.out)
    assert report["source_bytes"] == sum(t.nbytes for t in c.tensors.values())
    assert report["encoded_bytes"] == sum(
        direct._payload(c.out, s).stat().st_size for s in c.inv.values()
    )
    assert json.loads((c.out / "df11.json").read_bytes()) == report
    assert (c.out / "sources.json").read_bytes() == c.meta.read_bytes()
    assert (c.out / "tokenizer.json").read_bytes() == c.tok.read_bytes()
    assert (c.out / "rows.safetensors").read_bytes() == (
        c.original / "rows.safetensors"
    ).read_bytes()
    assert len(c.calls) == len(c.inv)
    for name, s in c.inv.items():
        raw = q._file(c.out, s)
        assert raw.exists() == (s["dtype"] == "I64")
        assert raw.with_suffix(".rqdf").exists() == (s["dtype"] == "BF16")
        assert raw.with_suffix(".sha256").read_text() == s["sha256"]
        assert torch.equal(q.tensor(c.out, s), c.tensors[name])
    with pytest.raises(FileExistsError):
        direct.build(*c.args)
    assert direct.build(*c.args, resume=True) == report
    assert len(c.calls) == len(c.inv)


def test_resume_after_publication_before_pin(inputs, monkeypatch):
    c = inputs
    publish = direct.stream._publish

    def stop(path, data, *, staging):
        assert staging == c.out.parent
        if path.suffix == ".sha256":
            raise InterruptedError("interrupted")
        publish(path, data, staging=staging)

    monkeypatch.setattr(direct.stream, "_publish", stop)
    with pytest.raises(InterruptedError):
        direct.build(*c.args, workers=1)
    assert len(c.calls) == 1 and not (c.out / "sources.json").exists()
    assert not list(c.out.glob("*.bin")) and len(list(c.out.glob("*.rqdf"))) == 1
    monkeypatch.setattr(direct.stream, "_publish", publish)
    direct.build(*c.args, resume=True, workers=1)
    assert len(c.calls) == len(set(c.calls)) == len(c.inv)


def _reuse(c):
    folder = c.original.parent / "diagnostic" / "source"
    folder.mkdir(parents=True)
    for name, s in c.inv.items():
        if name == c.table:
            continue
        raw = q._file(c.original, s)
        dst = direct._payload(folder, s)
        if s["dtype"] == "I64":
            dst.write_bytes(raw.read_bytes())
        else:
            direct.df.convert(raw, dst, s)
        dst.with_suffix(".sha256").write_text(s["sha256"])
    return folder


@pytest.mark.parametrize("as_root", [False, True])
def test_streamed_reuse_packs_table_first_and_hardlinks_verified_ranges(
    inputs, monkeypatch, as_root
):
    c = inputs
    folder = _reuse(c)
    pending = q._file(folder, c.inv[q.EMBED]).with_suffix(".sha256")
    pending.unlink()
    called = []

    def arrive(_, path):
        assert path == pending and direct._payload(c.out, c.inv[c.table]).is_file()
        called.append(path)
        path.write_text(c.inv[q.EMBED]["sha256"])

    monkeypatch.setattr(direct.tr.StagingSource, "wait_for", arrive)
    direct.build(*c.args, reuse=folder.parent if as_root else folder, wait=True)
    assert called == [pending]
    assert c.calls == [q._file(c.original, c.inv[c.table]).name]
    for name, s in c.inv.items():
        if name != c.table:
            assert direct._payload(c.out, s).samefile(direct._payload(folder, s))


@pytest.mark.parametrize("bad_pin", [False, True])
def test_reject_bad_reuse_without_publishing_metadata(inputs, bad_pin):
    c = inputs
    folder = _reuse(c)
    path = direct._payload(folder, c.inv[q.EMBED])
    if bad_pin:
        path.with_suffix(".sha256").write_text("0" * 64)
    else:
        # A structurally valid archive for different source bytes still fails.
        spec = dict(c.inv[q.EMBED])
        source = q._file(c.original, spec)
        source.write_bytes(bytes(source.stat().st_size))
        spec["sha256"] = direct.tr.sha(source)
        path.unlink()
        direct.df.convert(source, path, spec)
    with pytest.raises(ValueError):
        direct.build(*c.args, reuse=folder, workers=1)
    assert not (c.out / "sources.json").exists()
    assert not direct._payload(c.out, c.inv[q.EMBED]).exists()
    assert not (c.out / "df11.json").exists()


def test_corrupt_rows_never_published(inputs, monkeypatch):
    c = inputs
    meta = json.loads(c.meta.read_bytes())
    meta["rows"]["sha256"] = "0" * 64
    c.meta.write_text(json.dumps(meta))
    monkeypatch.setattr(direct.tr, "SOURCE", direct.tr.sha(c.meta))
    with pytest.raises(ValueError, match="compact rows"):
        direct.build(*c.args)
    assert not any(
        (c.out / name).exists() for name in ("rows.safetensors", "sources.json", "df11.json")
    )


def test_reproduces_alternate_valid_safetensors_header(inputs):
    path = inputs.original / "rows.safetensors"
    data = path.read_bytes()
    size = struct.unpack_from("<Q", data)[0]
    header = json.loads(data[8 : 8 + size])
    reorder = json.dumps(dict(reversed(header.items())), separators=(",", ":")).encode()
    expected = data[:8] + reorder.ljust(size, b" ") + data[8 + size :]
    assert data != expected
    assert direct._row_bytes(path, q._sha(expected)) == expected
    path.write_bytes(expected)
    assert torch.equal(load_file(path)["ple_row_ids"], torch.tensor([0, 2]))


@pytest.mark.parametrize("bad", ["metadata", "tokenizer", "wait", 0, 7, True])
def test_reject_invalid_inputs_before_fetch(inputs, bad):
    c = inputs
    options = {}
    if bad == "metadata":
        c.meta.write_text("{}")
    elif bad == "tokenizer":
        c.tok.write_text("[]")
    elif bad == "wait":
        options["wait"] = True
    else:
        options["workers"] = bad
    with pytest.raises(ValueError):
        direct.build(*c.args, **options)
    assert not c.calls and not c.out.exists()


def test_resume_rejects_shadowing_original_weights(inputs):
    c = inputs
    direct.build(*c.args)
    q._file(c.out, c.inv[q.EMBED]).write_bytes(b"stale")
    with pytest.raises(ValueError, match="Unexpected file"):
        direct.build(*c.args, resume=True)
