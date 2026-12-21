"""CPU-only checks for the direct BF16 trainer, without checkpoint downloads."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from scripts import qwen4_source_train as run


def test_router_preserves_real_routes_before_stable_cold_fill(monkeypatch):
    from scripts.qwen4_source_ablation import examples

    monkeypatch.setattr(run, "EXPERTS", 11)
    x = torch.arange(24).reshape(6, 4).float()
    # Expert 0 sees tokens 1, 3 and 5, in descending priority 3 then 5 then 1.
    # Expert 10 never receives a token.
    ids = torch.tensor([[8], [0], [9], [0], [8], [0]])
    ids = torch.cat([ids, torch.arange(1, 8).repeat(6, 1)], 1)
    scores = torch.empty_like(ids, dtype=torch.float32)
    scores[:, 0] = torch.tensor([0.2, 0.1, 0.1, 0.5, 0.2, 0.5])
    scores[:, 1:] = (1 - scores[:, :1]) / 7
    selected, counts = run.routed_examples(x, ids, scores, 4)
    assert selected.shape == (11, 4, 4)
    assert counts.tolist() == [3, *([6] * 7), 2, 1, 0]
    assert torch.equal(selected[0], x[[3, 5, 1, 0]])
    assert torch.equal(selected[8], x[[0, 4, 1, 2]])
    assert torch.equal(selected[10], x[:4])
    repeated, distinct, cold = examples(x, ids, scores, 4, cycle=True)
    assert (distinct, cold) == (34, 1)
    assert torch.equal(repeated[0], x[[3, 5, 1, 3]])
    assert torch.equal(repeated[8], x[[0, 4, 0, 4]])
    assert torch.equal(repeated[10], x[:4])
    assert torch.equal(examples(x, ids, scores, 4, cycle=False)[0], selected)
    for bad in (scores[:, :-1], -scores, scores * float("nan")):
        with pytest.raises(ValueError):
            run.routed_examples(x, ids, bad, 4)
    with pytest.raises(ValueError):
        run.routed_examples(x, ids, scores, len(x) + 1)
    for invalid in (-1, 1, 11):
        bad = ids.clone()
        bad[0, 0] = invalid
        with pytest.raises(ValueError):
            run.routed_examples(x, bad, scores, 4)


def _role(rows, width, fraction):
    return {
        "shape": [rows, width],
        "ternary_fraction": fraction,
        "ternary_rows": round(rows * fraction),
        "frame_bytes": run.qat.packed_nbytes(rows, width, ternary_fraction=fraction, group_size=8),
    }


@pytest.mark.parametrize("learn,compare", [(True, False), (False, False), (True, True)])
def test_pair_training_partition_and_verified_cpu_reload(tmp_path, monkeypatch, learn, compare):
    # A partial last mini-batch for both fitting and the 16-frame decoder.
    n = 17
    monkeypatch.setattr(run, "EXPERTS", n)
    generator = torch.Generator().manual_seed(18)

    def matrix(*shape):
        return (torch.randn(*shape, generator=generator) * 0.1).bfloat16()

    mlp = {
        "experts.gate_up_proj": matrix(n, 16, 16),
        "experts.down_proj": matrix(n, 16, 8),
        "gate.weight": matrix(n, 16),
        "shared_expert.down_proj.weight": matrix(16, 8),
        "shared_expert.gate_proj.weight": matrix(8, 16),
        "shared_expert.up_proj.weight": matrix(8, 16),
        "shared_expert_gate.weight": matrix(1, 16),
    }
    x = torch.randn(1024, 16, generator=generator)
    x[:768, 0] = -1
    x[768:, 0] = 1
    ids = (torch.arange(1024)[:, None] + torch.arange(8)) % 16
    scores = torch.full((1024, 8), 1 / 8)
    roles = {"gate_up": _role(16, 16, 0.25), "down": _role(16, 8, 0.75)}
    cfg = {
        "steps": 2,
        "batch_size": 8,
        "seed": 19,
        "learn_rotation": learn,
        "compare_rotations": compare,
    }
    path = tmp_path / "layer03.safetensors"
    real_fit = run.qat.fit_pair
    calls = []

    def observing_fit(gate, down, train, *, dev_x, **kwargs):
        assert kwargs["learn_rotation"] is (learn and (not compare or len(calls) % 2 == 0))
        assert train.shape[1:] == (32, 16) and dev_x.shape[1:] == (16, 16)
        assert train[:, :, 0].eq(-1).all() and dev_x[:, :, 0].eq(1).all()
        calls.append((len(train), kwargs["seed"]))
        return real_fit(gate, down, train, dev_x=dev_x, **kwargs)

    monkeypatch.setattr(run.qat, "fit_pair", observing_fit)
    result = run._save_layer(path, mlp, x, ids, scores, {"roles": roles, "group_size": 8}, cfg, 3)
    assert calls == [pair for pair in [(8, 70), (8, 78), (1, 86)] for _ in range(1 + compare)]
    if compare:
        for row in result["measurements"]:
            assert row["best_nmse"] == min(row["fixed_qat_nmse"], row["learned_qat_nmse"])
            for key in ("gate", "down"):
                assert row[key]["learn_rotation"] is (row["selected_arm"] == "learned")
    assert result["no_train_routes"] == result["no_dev_routes"] == 1
    assert result["selected_nmse"] <= result["fixed_nmse"]
    if not learn:
        assert result["nonzero_rotations"] == 0 and result["trained_projections"] > 0
    frames = load_file(path)
    for k in run.PROTECTED:
        assert torch.equal(frames[k], mlp[k])
    for role in run.ROLES:
        spec = roles[role]
        packed = frames[role]
        assert packed.shape == (n, spec["frame_bytes"])
        restored = run._restore(packed, spec, 8, device="cpu")
        assert restored.shape == (n, *spec["shape"])
        for tensor, row, measurement in zip(restored, packed, result["measurements"], strict=True):
            data = row.numpy().tobytes()
            key = "gate" if role == "gate_up" else role
            assert measurement[key]["sha256"] == hashlib.sha256(data).hexdigest()
            torch.testing.assert_close(tensor, run.qat.decode(data), rtol=0, atol=0)
        with pytest.raises(ValueError):
            run._restore(packed[:-1], spec, 8, device="cpu")
        with pytest.raises(ValueError):
            run._restore(packed, {**spec, "ternary_rows": 1}, 8, device="cpu")
        packed[-1, -1] ^= 1
        with pytest.raises(ValueError, match="hash|digest"):
            run._restore(packed, spec, 8, device="cpu")


def test_block_resume_replays_teacher_and_checks_frame_digest(tmp_path, monkeypatch):
    (tmp_path / "model").mkdir()
    source = SimpleNamespace(load=lambda index: (index, {}))
    monkeypatch.setattr(run, "protected", lambda state: (None, None))
    monkeypatch.setattr(run, "Original", lambda state: None)
    monkeypatch.setattr(run, "advance", lambda idx, docs, h, *args: (h + idx, (None,) * 4))
    saves = []

    def encode(path, *args):
        saves.append(path)
        path.write_bytes(b"packed")
        return {"measurements": []}

    monkeypatch.setattr(run, "_save_layer", encode)

    def block(start, seed=41):
        return run._block(source, [], start, tmp_path, 2, {}, {"seed": seed})

    hidden, receipt = block(9)
    assert hidden == 11
    assert block(50) == (52, receipt)
    with pytest.raises(ValueError):
        block(9, seed=42)
    (tmp_path / "model/layer02.safetensors").write_bytes(b"edited")
    with pytest.raises(ValueError, match="mismatch"):
        block(9)
    assert len(saves) == 1


def test_resume_only_unfinished_same_config(tmp_path, monkeypatch):
    cache, output = tmp_path / "source", tmp_path / "run"
    cache.mkdir()
    for name in ("sources.json", "tokenizer.json"):
        (cache / name).write_text("{}")
    monkeypatch.setattr(run, "SOURCE", run.sha(cache / "sources.json"))
    monkeypatch.setattr(run.prep, "TOKENIZER", run.sha(cache / "tokenizer.json"))
    monkeypatch.setattr(run.budgeter, "inventory", lambda **kwargs: {})
    monkeypatch.setattr(run.budgeter, "plan", lambda specs, **kwargs: kwargs)
    visited = []

    def interrupt(split):
        visited.append(split)
        raise InterruptedError("before teacher")

    def source(path):
        return SimpleNamespace(digest=run.sha(path / "sources.json"), inputs=interrupt)

    monkeypatch.setattr(run, "Source", source)
    with pytest.raises(InterruptedError):
        run.train(cache, output)
    config = (output / "config.json").read_bytes()
    with pytest.raises(FileExistsError):
        run.train(cache, output)
    for key, val in (
        ("budget", 10_000_000_000),
        ("steps", 9),
        ("batch_size", 7),
        ("seed", 12),
        ("mode", "trellis6"),
        ("learn_rotation", False),
        ("compare_rotations", True),
    ):
        with pytest.raises(ValueError):
            run.train(cache, output, resume=True, **{key: val})
    with pytest.raises(InterruptedError):
        run.train(cache, output, resume=True)
    assert visited == ["calibration", "calibration"]
    (output / "model/manifest.json").write_text(json.dumps({}))
    with pytest.raises(ValueError):
        run.train(cache, output, resume=True)
    assert len(visited) == 2 and config == (output / "config.json").read_bytes()


@pytest.mark.parametrize("name", ["body", "ple"])
def test_same_size_payload_damage_stops_resume(tmp_path, monkeypatch, name):
    monkeypatch.setattr(run.ple, "PARTS", 1)
    root = tmp_path / "model"
    sub = root / name
    sub.mkdir(parents=True)
    payload = sub / (run.PAYLOAD if name == "body" else "000.safetensors")
    payload.write_bytes(b"good")
    content = (
        {"payload_sha256": run.sha(payload)}
        if name == "body"
        else {"parts": [{"sha256": run.sha(payload), "bytes": 4}]}
    )
    pin = run.write(sub / "manifest.json", content)
    receipt = {"manifest_sha256": pin, "artifact_bytes": run._bytes(sub)}
    run.write(tmp_path / (name + ".json"), receipt)
    assert run._component(tmp_path, name, None, root) == receipt
    payload.write_bytes(b"evil")
    with pytest.raises(ValueError, match="Changed|mismatch"):
        run._component(tmp_path, name, None, root)


def test_staging_requires_the_original_hash_even_after_sidecar(tmp_path, monkeypatch):
    cache = tmp_path / "capture"
    cache.mkdir()
    expected = tmp_path / "receipt.json"
    spec = {
        "shard": "model.safetensors",
        "start": 8,
        "stop": 136,
        "dtype": "BF16",
        "shape": [16, 4],
    }
    blob = run.prep._file(cache, spec)
    blob.write_bytes(torch.arange(64).bfloat16().view(torch.uint8).numpy().tobytes())
    spec["sha256"] = run.sha(blob)
    blob.with_suffix(".sha256").write_text(spec["sha256"])
    records = [
        {"split": "calibration" if i < 8 else "test", "row": i, "ids": [i] * 128} for i in range(16)
    ]
    pin = run.write(
        expected,
        {"inventory": {run.prep.EMBED: spec}, "config": {}, "layers": 40, "records": records},
    )
    monkeypatch.setattr(run, "SOURCE", pin)
    source = run.StagingSource(cache, expected)
    assert torch.equal(source.rows["embeddings"], torch.arange(64).bfloat16().reshape(16, 4))
    blob.write_bytes(bytes(128))
    blob.with_suffix(".sha256").write_text(run.sha(blob))
    with pytest.raises(ValueError, match="checksum"):
        run.StagingSource(cache, expected)
    expected.write_bytes(b"{}")
    with pytest.raises(ValueError, match="pin"):
        run.StagingSource(cache, expected)
