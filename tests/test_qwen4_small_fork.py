"""Check reproducible hard-linked Qwen4 gain trials without GPU or model downloads."""

import json

import pytest

pytest.importorskip("safetensors")

from scripts.qwen4_small_fork import fork, small

GAINS = [1.2, 1.05, 1.01, 1.0]


@pytest.fixture
def source(tmp_path, monkeypatch):
    trial = tmp_path / "base"
    root = trial / "model"
    body, ngram = root / "body", root / "ngram"
    body.mkdir(parents=True)
    ngram.mkdir()
    tokenizer = root / "tokenizer.json"
    tokenizer.write_bytes(b"tokenizer")
    monkeypatch.setattr(small.prep, "TOKENIZER", small.sha(tokenizer))
    (body / small.body.PAYLOAD).write_bytes(b"body")
    body_sha = small.write(body / "manifest.json", {"source_sha256": "x"})
    parts = []
    for i in range(128):
        digest = f"{i:064x}"
        (ngram / f"{i:03d}-{digest}.safetensors").write_bytes(b"x")
        parts.append({"part": i, "sha256": digest, "bytes": 1})
    table_sha = small.write(ngram / "manifest.json", {"parts": parts})
    layers = []
    for i in range(40):
        path = root / f"layer{i:02}.safetensors"
        path.write_bytes(bytes([i]))
        layers.append({"name": path.name, "bytes": 1, "sha256": small.sha(path)})
    shared = {
        "format": small.FORMAT,
        "spec": {"name": "base", "target": 500000},
        "counts": {},
        "source_sha256": "x",
        "layers": layers,
        "body": {
            "source_sha256": "x",
            "manifest_sha256": body_sha,
            "artifact_bytes": sum(p.stat().st_size for p in body.iterdir()),
        },
        "table": {
            "manifest_sha256": table_sha,
            "artifact_bytes": sum(p.stat().st_size for p in ngram.iterdir()),
        },
    }
    meta = {
        **shared,
        "model": small.MODEL,
        "revision": small.REVISION,
        "tokenizer_sha256": small.prep.TOKENIZER,
    }
    lock = {
        "manifest_sha256": small.write(root / "manifest.json", meta),
        "artifact_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        "recipe_sha256": small.write(trial / "recipe.json", shared),
        "teacher_lock": small.LOCK,
    }
    return trial, small.write(trial / "lock.json", lock)


def test_deterministic_sibling_has_independent_lock_and_shared_weights(source, tmp_path):
    trial, digest = source
    dest = tmp_path / "first" / "gained"
    new = fork(trial, digest, dest, GAINS)
    assert new == fork(trial, digest, tmp_path / "other" / "gained", GAINS)
    assert small.sha(trial / "lock.json") == digest != new
    lock = json.loads((dest / "lock.json").read_bytes())
    assert small.sha(dest / "recipe.json") == lock["recipe_sha256"]
    meta = small._check_model(dest / "model", lock["manifest_sha256"])
    assert meta["expert_gains"] == GAINS and meta["spec"]["name"] == "gained"
    assert json.loads((dest / "recipe.json").read_bytes())["expert_gains"] == GAINS
    for name in ("layer39.safetensors", "body/body.safetensors", "ngram/manifest.json"):
        assert (dest / "model" / name).samefile(trial / "model" / name)
    assert not (dest / "model/manifest.json").samefile(trial / "model/manifest.json")
    assert lock["artifact_bytes"] == sum(
        p.stat().st_size for p in (dest / "model").rglob("*") if p.is_file()
    )
    with pytest.raises(FileExistsError):
        fork(trial, digest, dest, GAINS)


def test_rejects_bad_gains_metadata_links_and_inventory(source, tmp_path):
    trial, digest = source
    dest = tmp_path / "child"
    for bad in ([1], [True] * 4, [0.9] * 4, [1.26] * 4, [float("nan")] * 4):
        with pytest.raises(ValueError, match="gains"):
            fork(trial, digest, dest, bad)
    with pytest.raises(ValueError, match="digest"):
        fork(trial, "0" * 64, dest, GAINS)
    layer = trial / "model/layer01.safetensors"
    layer.write_bytes(b"wrong size")
    with pytest.raises(ValueError, match="size"):
        fork(trial, digest, dest, GAINS)
    layer.unlink()
    with pytest.raises(ValueError, match="count"):
        fork(trial, digest, dest, GAINS)
    layer.symlink_to("layer00.safetensors")
    with pytest.raises(ValueError, match="symlink"):
        fork(trial, digest, dest, GAINS)
    assert not dest.exists()


def test_budget_includes_new_manifest_and_broken_recipe_is_rejected(source, tmp_path):
    trial, _ = source
    dest = tmp_path / "more"
    lock = json.loads((trial / "lock.json").read_bytes())
    # Freeze a tight source budget with no headroom for gains.
    for filename, key in (
        ("model/manifest.json", "manifest_sha256"),
        ("recipe.json", "recipe_sha256"),
    ):
        path = trial / filename
        value = json.loads(path.read_bytes())
        value["spec"]["target"] = lock["artifact_bytes"]
        path.unlink()
        lock[key] = small.write(path, value)
    root = trial / "model"
    lock["artifact_bytes"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    (trial / "lock.json").unlink()
    digest = small.write(trial / "lock.json", lock)
    with pytest.raises(ValueError, match="exceeds budget"):
        fork(trial, digest, dest, GAINS)
    assert not dest.exists()
    (trial / "recipe.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        fork(trial, digest, dest, GAINS)
    assert not dest.exists()
