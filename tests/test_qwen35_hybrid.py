"""Offline checks for the adaptive 4B precision sweep."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rotquant.trits import TritLinear
from scripts.qwen35_hybrid import force_trits, rank
from scripts.qwen35_mixed_budget import Choice
from scripts.qwen35_trit_recovery import fit
from scripts.verify_qwen35_hybrid import DATA_HASH, SOURCE_HASH, check_lock


def _locked():
    return {
        "data": DATA_HASH,
        "source": SOURCE_HASH,
        "winners": {"best": "b", "hybrid": "b"},
        "plans": {"a": {"estimated_bytes": 21}, "b": {"estimated_bytes": 20, "forced": ["q"]}},
        "scores": {
            k: {"selection": {"tokens": 15, "nll": 3.1, "source_rows": [9]}} for k in ("a", "b")
        },
    }


def test_selection_lock_requires_the_matched_best_recipe():
    a = _locked()
    assert check_lock(a) == ["b"]
    a["winners"]["best"] = "a"
    with pytest.raises(ValueError, match="winner changed"):
        check_lock(a)


@pytest.mark.parametrize("change", ["nonfinite", "different", "heldout", "empty", "incomplete"])
def test_only_selection_scores_choose_a_candidate(change):
    a = _locked()
    if change == "nonfinite":
        a["scores"]["a"]["selection"]["nll"] = math.inf
    elif change == "different":
        a["scores"]["b"]["selection"]["source_rows"] = [10]
    elif change == "empty":
        for row in a["scores"].values():
            row["selection"]["tokens"] = 0
    elif change == "heldout":
        a["scores"]["a"]["test"] = {}
    else:
        del a["scores"]["b"]
    with pytest.raises(ValueError):
        rank(a["scores"], a["plans"])


def test_teacher_recovery_reloads_selected_state():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(33)
        module = nn.Linear(128, 24, bias=False)
        train = torch.randn(48, 128)
        valid = torch.randn(8, 128)
    result, info = fit(module, train, valid, steps=3, blocks=(64, 128))
    assert len(info["options"]) == 4
    assert info["selected"] == min(info["trace"])
    assert info["selected"] == pytest.approx(info["reloaded"], abs=1e-6)
    assert info["block"] == result.act_rotation.block
    assert result.blocks.shape == (24, 1, 28)


def test_trits_release_space_for_another_projection():
    pytest.importorskip("scipy")
    bank = SimpleNamespace(specs={"w4": {"q": {"in_features": 128, "out_features": 32}}})
    extras = {("q", "ternary"): TritLinear.from_linear(nn.Linear(128, 32, bias=False))}
    pool = {"q": [Choice("w4", 4, 0, 1)], "v": [Choice("w4", 4, 0, 1), Choice("w5", 5, 512, 0)]}
    y = force_trits(bank, pool, extras, ["q"], fixed=5000, target=5000)
    assert y["sources"] == {"q": "ternary", "v": "w5"}
    assert y["estimated_bytes"] == 5000 + 32 * 28 - 2048 - 32 - 4 + 512
    assert len(pool["q"]) == 1 and pool["q"][0].donor == "w4"


@pytest.mark.parametrize(
    "field,value",
    [
        ("tokens", -1),
        ("tokens", 15.0),
        ("nll", -0.1),
        ("source_rows", []),
        ("source_rows", [9, 9]),
        ("source_rows", [10]),
        ("ppl", 100.0),
        ("document_nll", [3.0]),
    ],
)
def test_rank_requires_actual_frozen_rows_and_consistent_nll(field, value):
    lock = _locked()
    docs = [{"input_ids": list(range(16)), "source_row": 9}]
    for score in lock["scores"].values():
        score["selection"].update(document_nll=[3.1], ppl=math.exp(3.1))
    assert check_lock(lock, docs) == ["b"]
    for score in lock["scores"].values():
        score["selection"][field] = value
    with pytest.raises(ValueError):
        check_lock(lock, docs)


def test_force_trits_requires_exact_shape():
    bank = SimpleNamespace(specs={"w4": {"q": {"in_features": 128, "out_features": 32}}})
    wrong = TritLinear.from_linear(nn.Linear(256, 16, bias=False))
    with pytest.raises(ValueError, match="layout mismatch"):
        force_trits(bank, {}, {("q", "ternary"): wrong}, ["q"], 5000, 5000)


@pytest.mark.parametrize(
    "change", ["vision", "extra", "missing", "lock", "config", "recovery", "screen", "external"]
)
def test_lock_binds_custom_screen_and_actual_artifacts(tmp_path, change):
    import json

    from scripts.qwen35_hybrid import BASE_AUX, digest, provenance, read_screens, vision_receipt
    from scripts.verify_qwen35_hybrid import checked_inputs

    def save(name, obj):
        (tmp_path / name).write_text(json.dumps(obj))

    args = SimpleNamespace(
        source=tmp_path / "model",
        search=tmp_path,
        recovery=tmp_path,
        cache=tmp_path,
        lock=tmp_path / "lock.json",
        expected_lock_sha256=None,
    )
    save("config.json", {"version": 1})
    inputs = provenance(args.source)
    docs = [{"source_row": 7, "input_ids": [1, 2, 3]}]
    vision = tmp_path / "vision-5.safetensors"
    vision.write_bytes(b"abc")
    receipt = {
        "format": "rotquant-vision-w5-v1",
        "seed": 0,
        "source_bytes": BASE_AUX,
        "packed_bytes": 3,
        "sha256": digest(vision),
    }
    save("vision-5.json", receipt)
    assert vision_receipt(tmp_path, 5) == receipt
    k = "v4_img5_0"
    row = {
        "winner": k,
        "target": 99,
        "inputs": inputs,
        "vision": receipt,
        "vocabulary": {"weights": "v4"},
        "scores": {
            k: {
                "selection": {
                    "nll": 2.0,
                    "tokens": 2,
                    "source_rows": [7],
                    "document_nll": [2.0],
                    "ppl": math.exp(2),
                }
            }
        },
        "plans": {k: {"vocab": 4, "vision_bits": 5, "estimated_bytes": 98}},
    }
    screen = "v4_img5.json"
    save(screen, row)
    save("screen-index.json", {screen: digest(tmp_path / screen)})
    plans, scores, artifacts = read_screens(tmp_path, 99, inputs, docs)
    plans["child"] = {**plans[k], "forced": ["q"]}
    scores["child"] = scores[k]
    save("recovery.json", {"selection": digest(tmp_path / screen)})
    lock = {
        "inputs": inputs,
        "target": 99,
        "plans": plans,
        "scores": scores,
        "artifacts": artifacts,
        "data": DATA_HASH,
        "source": SOURCE_HASH,
        "recovery": digest(tmp_path / "recovery.json"),
        "winners": {"best": "child", "hybrid": "child"},
    }
    save("lock.json", lock)
    save("lock-sha256.json", {"sha256": digest(args.lock)})
    assert checked_inputs(args, docs)[1] == ["child"]
    if change == "vision":
        vision.write_bytes(b"xyz")
        save("vision-5.json", {**receipt, "sha256": digest(vision)})
    elif change == "extra":
        save("v6_img4.json", row)
    elif change == "missing":
        (tmp_path / screen).unlink()
    elif change == "lock":
        save("lock.json", {**lock, "target": 100})
    elif change == "external":
        args.expected_lock_sha256 = "0" * 64
    elif change == "config":
        save("config.json", {})
    elif change == "screen":
        save(screen, {**row, "target": 100})
    else:
        save("recovery.json", {})
    with pytest.raises(ValueError):
        checked_inputs(args, docs)
