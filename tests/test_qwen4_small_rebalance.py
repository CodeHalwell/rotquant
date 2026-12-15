"""Offline coverage for exchanging table bytes for an immutable W6 body."""

import json

import pytest

pytest.importorskip("safetensors")

from scripts import qwen4_small_rebalance as rb


def _table(folder, compact):
    folder.mkdir()
    bits = [1] * 128 if compact else [3, 2, 2] + [1] * 125
    config = {
        "layout": rb.table._layout(bits),
        "sources": [f"{i:064x}" for i in range(128)],
        "centroids": {str(b): rb.table._book(b).tolist() for b in set(bits) - {1}},
    }
    records = []
    for i, b in enumerate(bits):
        digest = f"{i + b * 256:064x}"
        size = rb.table.ROW_BYTES[b] * rb.table.base.ROWS
        with (folder / f"{i:03d}-{digest}.safetensors").open("xb") as f:
            f.truncate(size)
        penalty = {0: 22, 1: 12, 2: 3}.get(i, 0) if compact else 0
        records.append(
            {"part": i, "sha256": digest, "bytes": size, "stats": [10 + penalty, 100, 1, 0]}
        )
    return rb.table._finish(folder, config, records)


def _trial(root, name, monkeypatch):
    trial = root / name
    model = trial / "model"
    body = model / "body"
    body.mkdir(parents=True)
    (model / "tokenizer.json").write_text("x")
    monkeypatch.setattr(rb.small.prep, "TOKENIZER", rb.small.sha(model / "tokenizer.json"))
    rich = name == "under2075"
    bits = 6 if rich else 5
    with (body / rb.small.body.PAYLOAD).open("xb") as f:
        f.truncate(450001 if rich else 1)
    body_hash = rb.small.write(body / "manifest.json", {"source_sha256": "teacher"})
    layers = []
    for i in range(40):
        path = model / f"layer{i:02}.safetensors"
        path.write_bytes(bytes([i]))
        layers.append({"name": path.name, "bytes": 1, "sha256": rb.small.sha(path)})
    recipe = {
        "format": rb.small.FORMAT,
        "spec": {"name": name, "prior": 0.36, "target": 18_000_000_000},
        "counts": {"gate": [3, 1, 5, 0]},
        "source_sha256": "teacher",
        "body": {
            "manifest_sha256": body_hash,
            "artifact_bytes": rb._bytes(body),
            "bits": bits,
            "vocab_bits": bits,
            "source_sha256": "teacher",
        },
        "table": _table(model / "ngram", name == "under15"),
        "layers": layers,
    }
    meta = {
        **recipe,
        "model": rb.small.MODEL,
        "revision": rb.small.REVISION,
        "tokenizer_sha256": rb.small.prep.TOKENIZER,
    }
    if name == "under18":
        size = rb._bytes(model) + len(json.dumps(meta, indent=2)) + 1
        target = size + 450000 + rb.HEADROOM - 20000
        monkeypatch.setattr(rb, "BUDGET", target)
        recipe["spec"]["target"] = target
    lock = {
        "manifest_sha256": rb.small.write(model / "manifest.json", meta),
        "recipe_sha256": rb.small.write(trial / "recipe.json", recipe),
        "artifact_bytes": rb._bytes(model),
        "teacher_lock": rb.small.LOCK,
    }
    return rb.small.write(trial / "lock.json", lock)


@pytest.fixture
def locks(tmp_path, monkeypatch):
    monkeypatch.setattr(rb.table.base, "ROWS", 1000)
    return [_trial(tmp_path, name, monkeypatch) for name in rb.PARENTS]


def test_first_sufficient_prefix_is_hardlinked_and_sealed(locks, tmp_path):
    out = tmp_path / "balanced"
    pin = rb.rebalance(tmp_path, out, locks)
    recipe, meta, _ = rb.sealed._source(out, pin)
    assert recipe["rebalance"]["small_parts"] == [2, 0]
    assert meta["table"]["bits"] == [1, 2] + [1] * 126
    assert meta["spec"] == {
        "name": "balanced",
        "table": "balanced",
        "body": "body66",
        "prior": 0.36,
        "target": rb.BUDGET,
    }
    model = out / "model"
    cfg, _ = rb.table._manifest(model / "ngram", meta["table"]["manifest_sha256"])
    assert set(cfg["centroids"]) == {"2"}
    assert rb._bytes(model) <= rb.BUDGET - rb.HEADROOM
    assert (model / "layer39.safetensors").samefile(tmp_path / "under18/model/layer39.safetensors")
    assert (model / "body/body.safetensors").samefile(
        tmp_path / "under2075/model/body/body.safetensors"
    )
    for i, name in enumerate(("under15", "under18", "under15")):
        part = next((model / "ngram").glob(f"{i:03d}-*"))
        assert part.samefile(tmp_path / name / "model/ngram" / part.name)
    with pytest.raises(FileExistsError):
        rb.rebalance(tmp_path, out, locks)
    assert pin == rb.rebalance(tmp_path, tmp_path / "duplicate" / "balanced", locks)


def test_pins_and_insufficient_savings_fail_before_publication(locks, tmp_path, monkeypatch):
    out = tmp_path / "candidate"
    with pytest.raises(ValueError, match="digest"):
        rb.rebalance(tmp_path, out, [*locks[:2], "0" * 64])
    monkeypatch.setattr(rb, "HEADROOM", rb.HEADROOM + 30000)
    with pytest.raises(ValueError, match="Insufficient"):
        rb.rebalance(tmp_path, out, locks)
    assert not out.exists()


def test_error_per_saved_byte_ties_break_by_part():
    before = [{"bytes": 10, "stats": [5]}] * 4
    after = [{"bytes": n, "stats": [e]} for n, e in [(8, 9), (6, 13), (5, 6), (10, 1)]]
    assert rb._rank(before, after) == [2, 0, 1]
