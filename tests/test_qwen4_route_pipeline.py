"""Checks at the boundaries of the Qwen4 teacher, recovery and replay stages."""

import hashlib
import json

import pytest
import torch

from scripts import qwen4_route_fit as fit
from scripts import qwen4_route_headers as headers
from scripts import qwen4_route_teacher as teacher


def test_routing_proxy_centres_logits_and_weights_by_squared_probability():
    choices = torch.tensor([[[1.0, -1.0], [1.0, -1.0]]])
    scores = torch.tensor([[0.5, 0.25]])
    for router in (torch.eye(2), torch.eye(2) + torch.tensor([4.0, -2.0])):
        assert torch.equal(teacher.sensitivity(choices, scores, router), scores.square())
    assert teacher.sensitivity(choices, scores, None).count_nonzero() == 0


def test_tracing_preserves_grouped_expert_order_and_stops_after_fit(monkeypatch):
    monkeypatch.setattr(teacher, "TRAIN", 1)
    original = teacher.TracedOriginal.__new__(teacher.TracedOriginal)
    original.gate_up = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2) / 10
    original.down = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2) / 5
    original.effects = []
    original.downstream = torch.eye(2)
    x = torch.tensor([[1.0, -0.5], [2.0, 1.0]])
    ids = torch.tensor([[2, 0], [0, 2]])
    scores = torch.tensor([[0.4, 0.6], [0.9, 0.1]])
    for value in (x, x * 2):
        expected = teacher.Original.__call__(original, value, ids, scores)
        assert torch.equal(original(value, ids, scores), expected)
    assert len(original.effects) == 1
    assert original.effects[0].shape == ids.shape


def test_calibration_rejects_extra_tokens_and_nonfinite_observations():
    ids = torch.arange(8).repeat(teacher.TRAIN * teacher.WIDTH, 1)
    scores = torch.full_like(ids, 0.125, dtype=torch.float32)
    stats = teacher.stats(3, ids, scores, scores)
    assert stats["counts"] == [len(ids)] * 8 + [0] * 248
    assert sum(stats["mass"]) == len(ids) / 8
    with pytest.raises(ValueError, match="fitting"):
        teacher.stats(3, torch.cat([ids, ids[:1]]), scores, scores)
    with pytest.raises(ValueError, match="Invalid"):
        teacher.stats(3, ids, scores, scores * float("nan"))


def test_margin_uses_next_token_and_best_non_target_competitor():
    logits = torch.tensor([[3, 1, 0], [1, 2, -1], [1, 0, 1], [0, 0, 0]], dtype=torch.float32)
    result = teacher.margin(logits, torch.tensor([2, 0, 2, 0]))
    assert result["rank"] == [1, 3, 1]
    assert result["margin"] == [2, -3, 0]


def test_recovery_preserves_every_symbol_in_mixed_width_pages(monkeypatch):
    monkeypatch.setattr(fit.base, "GROUPS", 2)
    monkeypatch.setattr(fit.base, "COST", {1: 2 * (2 + fit.base.PAYLOAD[1])})
    prefix = torch.ones(2, dtype=torch.float16).view(torch.uint8)
    pages = [torch.cat([prefix, torch.arange(n, dtype=torch.uint8)]) for n in (52, 128)]
    w = torch.ones(2, 2, 128)
    x = torch.ones(2, 4, 128)
    target = torch.bmm(x, w.transpose(1, 2)) * 1.125
    payload, new = fit.recover(pages, w, x, target, torch.ones(2, 4), 0.5)
    for old, updated in zip(pages, payload, strict=True):
        assert torch.equal(old[4:], updated[4:])
        assert not torch.equal(old[:4], updated[:4])
    assert (torch.bmm(x, new.transpose(1, 2)) - target).abs().max() < 16


def test_replay_only_reorders_header_and_rechecks_digest(tmp_path):
    def encode(metadata):
        buf = json.dumps(metadata).encode()
        return len(buf).to_bytes(8, "little") + buf

    src = tmp_path / "source"
    src.write_bytes(encode({"x": 1, "y": 2}) + b"data")
    expected = encode({"y": 2, "x": 1})
    digest = hashlib.sha256(expected + b"data").hexdigest()
    assert headers.replay(src, expected, tmp_path / "restored", digest) == 1
    assert (tmp_path / "restored").read_bytes() == expected + b"data"
    with pytest.raises(ValueError, match="metadata"):
        headers.replay(src, encode({"y": 1}), tmp_path / "wrong", digest)
    with pytest.raises(ValueError, match="payload"):
        headers.replay(src, expected, tmp_path / "corrupt", "0" * 64)


def test_validation_selection_excludes_scored_windows(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    from scripts import qwen4_route_select as select
    from scripts.optimise_qwen4_prefix import write

    records = [{"row": i} for i in range(24)]
    monkeypatch.setattr(select, "records", lambda _: (records, []))
    ref = tmp_path / "reference"
    ref.mkdir()
    write(ref / "training.json", records[:20])
    write(ref / "validation.json", records[20:])
    save_file({"nll": torch.ones(4, 127)}, ref / "validation.safetensors")
    monkeypatch.setattr(select, "_candidate", lambda w, n: {"ppl": 3 if n == "shrink" else 4})
    assert select.select(tmp_path, tmp_path)["selected"] == "shrink"
    monkeypatch.setattr(select, "_candidate", lambda w, n: {"ppl": 3})
    assert select.select(tmp_path, tmp_path)["selected"] == "baseline"
    with pytest.raises(ValueError, match="validation"):
        select._ppl(torch.ones(56, 127))
    with pytest.raises(ValueError, match="validation"):
        select._ppl(torch.full((4, 127), float("nan")))


def test_unseen_route_share_uses_probability_mass():
    from scripts.qwen4_route_evidence import coverage

    ids = torch.tensor([[[0, 1]], [[1, 0]]])
    scores = torch.tensor([[[0.75, 0.25]], [[0.5, 0.5]]])
    counts = torch.tensor([[20, 0], [0, 10]])
    result = coverage(counts, ids, scores)
    assert result["unseen_choices"] == 2
    assert result["unseen_probability_percent"] == 37.5
    assert result["under_16_probability_percent"] == 62.5
    with pytest.raises(ValueError, match="normalised"):
        coverage(counts, ids, scores * 0.5)


def test_diagnostic_deltas_use_signed_sums_in_nats():
    from scripts.qwen4_route_evidence import _control

    teacher = torch.tensor([0.1, 1.0], dtype=torch.double)
    normal = torch.tensor([4.0, 1.0], dtype=torch.double)
    summary = _control({"nll": [2.25, 0.75]}, normal, teacher)
    assert summary["excess_nats"] == pytest.approx(1.9)
    assert summary["change_from_normal_nats"] == -2
    assert summary["confident_spikes"] == 1
