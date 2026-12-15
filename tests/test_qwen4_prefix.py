import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from scripts import evaluate_qwen4_prefix as ev
from scripts import optimise_qwen4_prefix as opt
from scripts import prepare_qwen4_prefix as prep


def _records():
    return [
        {"row": i, "ids": [i] * 128, "split": "calibration" if i < 8 else "test"} for i in range(16)
    ]


def test_prefix_excludes_unneeded_weights_and_keeps_observation_router():
    keys = [
        "layers.0.mlp.experts.down_proj",
        "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "layers.2.linear_attn.norm.weight",
        "layers.2.mlp.gate.weight",
        "layers.2.mlp.experts.down_proj",
        "layers.3.linear_attn.norm.weight",
        "norm.weight",
    ]
    inv = {"model.language_model." + k: {} for k in keys}
    chosen = dict(prep.selected(inv, 2))
    assert list(chosen) == list(inv)[:4]
    with pytest.raises(ValueError, match="router"):
        dict(prep.selected(inv, 40))


def test_document_leakage_fails():
    data = _records()
    prep.validate(data)
    data[-1]["ids"] = data[0]["ids"]
    with pytest.raises(ValueError, match="Duplicate"):
        prep.validate(data)
    data = _records()
    data[8]["row"] = data[0]["row"]
    with pytest.raises(ValueError, match="disjoint"):
        prep.validate(data)


def test_digest_and_generation_guard(tmp_path):
    spec = {"shard": "test", "start": 4, "stop": 12, "dtype": "I64", "shape": [1]}
    path = prep._file(tmp_path, spec)
    path.write_bytes((7).to_bytes(8, "little"))
    spec["sha256"] = opt.sha(path)
    assert prep.tensor(tmp_path, spec).tolist() == [7]
    path.write_bytes((8).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="checksum"):
        prep.tensor(tmp_path, spec)
    with pytest.raises(FileExistsError):
        opt.write(path, {})


def test_routing_distinguishes_permutation_from_lost_mass():
    ids = torch.tensor([[1, 2, 0], [1, 2, 3]])
    weights = torch.tensor([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])
    other = torch.tensor([[2, 1, 0], [1, 2, 4]])
    m = ev.routing((ids, weights), (other, weights))
    assert m["top1_agreement"] == 0.5
    assert m["unchanged_set"] == 0.5
    assert m["top8_overlap"] == pytest.approx(5 / 6)
    assert m["retained_source_mass"] == pytest.approx(0.9)
    assert m["mean_total_variation"] == pytest.approx(0.2)
    other[0, 2] = 1
    with pytest.raises(ValueError, match="choices"):
        ev.routing((ids, weights), (other, weights))


def test_batched_original_matches_explicit_expert_calls():
    rng = torch.Generator().manual_seed(3)
    x = torch.randn(9, 16, generator=rng)
    router = torch.randn(11, 16, generator=rng)
    ids, scores = opt.route(x, router)
    assert torch.allclose(scores.sum(-1), torch.ones(9))
    src = opt.Original.__new__(opt.Original)
    src.gate_up = torch.randn(11, 12, 16, generator=rng)
    src.down = torch.randn(11, 16, 6, generator=rng)
    ref = torch.zeros_like(x)
    for row in range(9):
        for slot, e in enumerate(ids[row]):
            g, u = F.linear(x[row], src.gate_up[e]).chunk(2)
            ref[row] += scores[row, slot] * F.linear(F.silu(g) * u, src.down[e])
    torch.testing.assert_close(src(x, ids, scores), ref, rtol=5e-5, atol=1e-5)
    with pytest.raises(ValueError, match="energy"):
        ev.metrics(ref * torch.nan, ref)


def test_frozen_layers_and_source_checks(tmp_path):
    source = SimpleNamespace(digest="source", layers=1, records=_records())
    root = tmp_path / "layer00"
    root.mkdir()
    digest = opt.write(
        root / "fit.json",
        {
            "layer_idx": 0,
            "tensor_bytes": 64,
            "w4": 1,
            "calibration_tokens": 1024,
            "traffic": {"tensor_bytes": 64, "upgraded_to_w4": [1]},
        },
    )
    lock = {
        "model": opt.MODEL,
        "revision": opt.REVISION,
        "layers": 1,
        "policies": opt.POLICIES,
        "sources_sha256": "source",
        "fit_sha256": [digest],
        "calibration_rows": list(range(8)),
    }
    pin = opt.write(tmp_path / "lock.json", lock)
    assert len(ev.checked_fits(source, tmp_path, pin)) == 1
    source.digest = "changed"
    with pytest.raises(ValueError, match="Mismatched"):
        ev.checked_fits(source, tmp_path, pin)
    source.digest = "source"
    (root / "fit.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="fit changed"):
        ev.checked_fits(source, tmp_path, pin)


def test_replay_guard_checks_renormalised_weights_and_document_offset():
    from scripts.replay_qwen4_prefix import _check

    x = torch.eye(3)
    router = torch.arange(27, dtype=torch.float32).view(9, 3)
    ids, scores = opt.route(x, router)
    records = {
        "layer00.gain.ids": torch.cat([ids.flip(-1), ids]),
        "layer00.gain.scores": torch.cat([scores, scores]),
    }
    _check(x, router, records, 0, 1)
    with pytest.raises(ValueError, match="ids"):
        _check(x, router, records, 0, 0)
    records["layer00.gain.scores"][-1] = 0
    with pytest.raises(ValueError, match="scores"):
        _check(x, router, records, 0, 1)
