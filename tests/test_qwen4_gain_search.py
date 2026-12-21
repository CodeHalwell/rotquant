"""Search, paired evaluation and agent feedback stay inside development data."""

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from rotquant import sdk
from scripts import qwen4_bayes_replay as replay
from scripts import qwen4_gain_compare as check
from scripts import qwen4_gain_export as export
from scripts import qwen4_gain_search as search

tr = search.tr


def test_archived_search_replays_but_does_not_promote_the_screen_leader(tmp_path):
    root = Path(__file__).resolve().parents[1] / "research" / "results"
    bundle = tr._read(root / "qwen4_bayesian_2026_12_15.json")
    path = tmp_path / "search.json"
    digest = tr.write(path, bundle["screen"])
    assert digest == bundle["pins"]["follow/search.json"]
    plan = sdk.review_qwen4_gain_search(path, sha256=digest)
    assert plan == bundle["next_development_only"]
    exported, check_result = bundle["export"], bundle["recheck"]
    packed = bundle["packed_screen_replay"]
    assert digest == exported["search_sha256"] == check_result["search_sha256"]
    assert plan["selected"] == exported["selected"] == check_result["selected"]
    assert plan["profile"] == check_result["profile"]
    assert (
        check_result["candidate_sha256"] == packed["manifest_sha256"] == exported["manifest_sha256"]
    )
    assert packed["start"] + packed["documents"] <= check_result["start"]
    assert packed["packed"]["ppl"] < packed["parent_ppl"]
    losses = {}
    for name, arm in check_result["arms"].items():
        losses[name] = math.fsum(arm["per_document_nll"]) / check_result["documents"]
        assert math.exp(losses[name]) == pytest.approx(arm["ppl"])
    change = 100 * math.expm1(losses["candidate"] - losses["parent"])
    assert change == pytest.approx(check_result["candidate_vs_parent"]["change_percent"])
    assert change > 0 and bundle["decision"]["retain"] == "parent"
    assert not bundle["fresh_confirmation"] and bundle["quality_passed"] is None
    assert not bundle["promoted"]


@pytest.fixture
def summary(tmp_path, monkeypatch):
    grid = search.pool()
    assert len(grid) == len(set(grid.values())) == 5832
    monkeypatch.setattr(search, "pool", lambda: dict(list(grid.items())[:30]))
    records = tmp_path / "records"
    records.write_bytes(b"data")
    monkeypatch.setattr(search.stream, "RECORDS", tr.sha(records))
    monkeypatch.setattr(search.screen, "windows", lambda r, start, count: (start, count))
    monkeypatch.setattr(export, "validated_gains", lambda *args: {})
    monkeypatch.setattr(tr, "verify", lambda *args: {})
    batches = []

    def measure(base, manifest, tokens, points, keys, gains, **opts):
        assert tokens == (16, 8)
        assert opts["native_threads"] is None
        assert not any(set(keys).intersection(previous) for previous in batches)
        batches.append(keys)
        rows = {}
        for key in keys:
            loss = 3.0 + int(key[1:]) / 1024
            rows[key] = {
                "nll": loss,
                "ppl": math.exp(loss),
                "per_document_nll": [loss] * 8,
                "profile": list(points[key]),
            }
        return rows

    monkeypatch.setattr(search, "measure", measure)
    output = tmp_path / "new"
    pin = search.run(
        tmp_path / "base", "a" * 64, tmp_path / "gains", "b" * 64, records, output, queries=2
    )
    assert len(batches) == 2 and 2 <= len(batches[1]) <= 4
    return output / "search.json", pin


def test_review_generates_untried_profiles_and_binds_export(summary, tmp_path, monkeypatch):
    path, pin = summary
    with pytest.raises(ValueError, match="digest"):
        sdk.review_qwen4_gain_search(path, sha256="0" * 64)
    info = sdk.review_qwen4_gain_search(path, sha256=pin)
    assert info["profile"] == [0, 1, 1, 1]
    assert info["leaders"] == dict.fromkeys(("bayes", "random"), "p0000")
    assert info["split"] == "development" and info["quality_passed"] is None
    assert info["proxy"] is True and info["promoted"] is False
    assert len({v["id"] for v in info["next_experiments"]} - info["ppl"].keys()) == 2
    with pytest.raises(ValueError, match="Selection"):
        export.export(
            tmp_path / "base",
            info["base"],
            tmp_path / "rec",
            info["recovery"],
            [1, 1, 1, 1],
            tmp_path / "out",
            selection=(path, pin),
        )
    monkeypatch.setattr(export, "export", lambda *args, **kwargs: (args, kwargs))
    args, kw = sdk.export_qwen4_gain_profile("base", "recovery", "dest", summary=path, sha256=pin)
    assert args[1:4:2] == (info["base"], info["recovery"])
    assert list(args[4]) == info["profile"] and kw["selection"] == (path, pin)


def test_resume_replays_history_preserving_equal_budget_winners(summary, tmp_path):
    path, pin = summary
    before = sdk.review_qwen4_gain_search(path, sha256=pin)
    out = tmp_path / "more"
    args = (tmp_path / "base", "a" * 64, tmp_path / "gains", "b" * 64, tmp_path / "records", out)
    with pytest.raises(ValueError, match="settings"):
        search.run(*args, resume=path, resume_pin=pin, queries=4)
    with pytest.raises(ValueError, match="digest"):
        search.run(*args, resume=path, queries=2)
    next_pin = search.run(*args, resume=path, resume_pin=pin, queries=2)
    after = sdk.review_qwen4_gain_search(out / "search.json", sha256=next_pin)
    assert after["observed"] == before["observed"] + 2
    assert after["leaders"] == before["leaders"] and after["pooled_batches"] == 1
    assert after["ppl"].keys() - before["ppl"].keys() == {
        e["id"] for e in before["next_experiments"]
    }
    assert tr.sha(path) == pin
    data = tr._read(out / "search.json")
    data["followups"][0].reverse()
    bad = out / "changed.json"
    with pytest.raises(ValueError, match="follow-up"):
        search.read_selection(bad, tr.write(bad, data))


@pytest.mark.parametrize(
    "key",
    [
        "start",
        "split",
        "promoted",
        "leader",
        "order",
        "doc",
        "nan",
        "extra",
        "profile",
        "ppl",
        "partial",
        "unknown",
    ],
)
def test_review_rejects_invalid_results_even_if_repinned(summary, key):
    path, _ = summary
    d = tr._read(path)
    s = d["scores"]["p0000"]
    if key == "start":
        d["start"] = 32
    elif key == "split":
        d["split"] = "confirmation"
    elif key == "promoted":
        d["promoted"] = 0
    elif key == "leader":
        d["selected"] = "p0002"
    elif key == "order":
        d["groups"]["bayes"].reverse()
    elif key == "doc":
        s["per_document_nll"][0] += 1
    elif key == "nan":
        s["per_document_nll"][0] = float("nan")
    elif key == "extra":
        d["secret"] = "untrusted"
    elif key == "profile":
        s["profile"][0] = False
    elif key == "ppl":
        s["ppl"] += 1
    elif key == "partial":
        d["scores"].pop(d["groups"]["bayes"][0])
    else:
        d["scores"]["p0999"] = s
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        sdk.review_qwen4_gain_search(path, sha256=tr.sha(path))


def test_gain_applies_per_document_and_expert_after_routing(monkeypatch):
    # Two different profiles, three tokens per document. Shared expert stays constant.
    tokens = torch.zeros(2, 3)
    x = tokens.reshape(6, 1)
    ids = torch.tensor([[0, 1], [0, 2], [2, 1]] * 2)
    scores = torch.tensor([[0.25, 0.75]] * 6)
    monkeypatch.setattr(search, "route", lambda x, router: (ids, scores))
    monkeypatch.setattr(search, "shared", lambda x, fixed: torch.full_like(x, 2))
    monkeypatch.setattr(
        search.screen.batched,
        "_DeviceOriginal",
        lambda mlp, device: lambda x, idx, weights: weights.sum(-1, keepdim=True),
    )
    mlp = dict.fromkeys(tr.PROTECTED, x)
    factors = torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    out = search.advance(lambda h, t, cb: cb(h), mlp, tokens, x, factors)
    torch.testing.assert_close(out.flatten(), torch.tensor([3.75, 4.5, 4.25, 3.0, 3.0, 3.0]))


def test_replay_matches_starts_and_counts_forwards():
    points = {str(i): [i // 3, i % 3] for i in range(12)}
    losses = {k: 1.0 + xy[0] + xy[1] for k, xy in points.items()}
    result = replay.compare(points, losses, initial=3, seeds=3, budgets=(6, 12))
    assert result["optimum_ppl"] == pytest.approx(math.e)
    for item in result["methods"].values():
        assert item["summary"]["12"]["hits"] == 3
        assert item["summary"]["12"]["mean_distinct_forwards"] == 4
        assert all(len(set(p)) == 12 for p in item["paths"])
    with pytest.raises(ValueError):
        replay.compare(points, {}, initial=1)


def test_replay_factors_out_cheap_head_settings():
    points = {str(i): [1 + i // 5, i % 5] for i in range(25)}
    losses = {k: gain / 10 + abs(logit - 2) for k, (gain, logit) in points.items()}
    r = replay.matched_forwards(points, losses, seeds=2)
    assert r["optimum_ppl"] == pytest.approx(math.exp(0.1))
    assert set(r["inner_winners"].values()) == {"2", "7", "12", "17", "22"}
    assert r["methods"]["bayes"]["summary"]["4"]["mean_distinct_forwards"] == 4
    points["1"][-1] = 6
    with pytest.raises(ValueError):
        replay.matched_forwards(points, losses)


def test_metrics_use_paired_log_losses_and_routing(monkeypatch):
    monkeypatch.setattr(check, "COUNT", 2)
    assert search.START + search.COUNT <= check.START
    scores = {
        "bf16": [(2, 0, 1)] * 2,
        "parent": [(3, 0.2, 0.6)] * 2,
        "candidate": [(2.5, 0.1, 0.8)] * 2,
    }
    ids = torch.arange(8).repeat(40, 256, 1)
    routes = {"bf16": ids, "parent": ids + 2, "candidate": ids + 1}
    result = check._metrics(scores, routes)
    assert result["arms"]["candidate"]["top8_overlap"] == 0.875
    assert result["arms"]["parent"]["top8_overlap"] == 0.75
    delta = result["candidate_vs_parent"]
    assert delta["wins"] == 2 and delta["ties"] == 0
    assert delta["ci95"] == pytest.approx([100 * math.expm1(-0.5)] * 2)
    with pytest.raises(ValueError):
        check._metrics(scores, {**routes, "parent": torch.zeros_like(ids)})
    with pytest.raises(ValueError):
        check._metrics({**scores, "bf16": scores["candidate"]}, routes)


def test_comparison_requires_pinned_states(tmp_path):
    settings = check._settings("e" * 64, "b" * 64)
    path = tmp_path / "states.safetensors"
    save_file({"x": torch.ones(1)}, path)
    pin = tr.write(tmp_path / "reference.json", {**settings, "payload_sha256": tr.sha(path)})
    assert check._reference(tmp_path, pin, settings)["x"].item() == 1
    with pytest.raises(ValueError):
        check._reference(tmp_path, pin, {**settings, "start": 16})
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        check._reference(tmp_path, pin, settings)


def test_comparison_binds_the_searched_model_and_the_frozen_protocol(
    summary, tmp_path, monkeypatch
):
    path, pin = summary
    original = {
        "config": {},
        "ple": {},
        "body": {},
        "plan": {},
        "budget": 11_000_000_000,
        "recovery": {"manifest_sha256": "a" * 64},
    }
    profile = {
        "format": "qwen4-gain-profile-v1",
        "parent": "a" * 64,
        "recovery_manifest_sha256": "b" * 64,
        "profile": [0.0, 1.0, 1.0, 1.0],
        "selected": "p0000",
        "search_sha256": pin,
    }
    parent, student = tmp_path / "gains" / "model", tmp_path / "candidate"
    monkeypatch.setattr(
        tr,
        "verify",
        lambda p, d: original if p == parent else {**original, "gain_profile": profile},
    )
    monkeypatch.setattr(tr, "_bytes", lambda p: 1234)
    monkeypatch.setattr(check, "_tokens", lambda records: torch.zeros(32, 128))
    states = torch.zeros(32, 128, 1)
    ids = torch.arange(8).repeat(40, 4096, 1)
    refs = {"bf16": states, "bf16_routes": ids, "parent": states, "parent_routes": ids}
    monkeypatch.setattr(check, "_reference", lambda *args: refs)
    from types import SimpleNamespace

    monkeypatch.setattr(
        check.recovery, "Originals", lambda *args: SimpleNamespace(config={}, final=dict)
    )
    monkeypatch.setattr(check, "_student", lambda *args, **kwargs: (states, ids, {}))
    scores = {
        "bf16": [(1, 0, 1)] * 32,
        "parent": [(1.4, 0.2, 0.6)] * 32,
        "candidate": [(1.3, 0.1, 0.7)] * 32,
    }
    monkeypatch.setattr(check.study, "_score", lambda *args: scores)
    dest = tmp_path / "recheck"
    args = (tmp_path / "cache", None, None, "e" * 64, parent, "b" * 64, dest)
    opts = {
        "reference": tmp_path / "reference",
        "reference_pin": "f" * 64,
        "candidate": student,
        "candidate_pin": "d" * 64,
    }
    with pytest.raises(ValueError, match="pinned search"):
        check.compare(*args, **opts)
    profile["selected"] = "p0001"
    with pytest.raises(ValueError, match="selected profile"):
        check.compare(*args, **opts, search=path)
    assert not dest.exists()
    profile["selected"] = "p0000"
    digest = check.compare(*args, **opts, search=path)
    assert digest == tr.sha(dest / "comparison.json")
    report = tr._read(dest / "comparison.json")
    assert report["search_sha256"] == pin and report["selected"] == "p0000"
    assert report["start"] == 32 and report["scored_tokens"] == 4064
    assert report["candidate_vs_parent"]["wins"] == 32
    assert report["quality_passed"] is None and report["promoted"] is False
