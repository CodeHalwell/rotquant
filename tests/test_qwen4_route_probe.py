"""Independent exact expectations for each intervention and rollback on failure."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

pytest.importorskip("safetensors")

from scripts import qwen4_route_probe as rp


class _Normal(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.bias = bias

    def forward(self, x):
        return x + self.bias


class _Branch:
    def __init__(self, fixed):
        self.fixed = fixed
        self.calls = []

    def experts(self, x, ids, scores):
        self.calls.append((ids, scores))
        delta = (ids * scores).sum(1, keepdim=True) / 256
        return x + delta * x.new_tensor([1, -1, 0.5])


class _Model(nn.Module):
    def __init__(self, branches):
        super().__init__()
        self.text = nn.Module()
        self.text.layers = nn.ModuleList([nn.Module() for _ in branches])
        for layer, branch in zip(self.text.layers, branches, strict=True):
            layer.mlp = _Normal(branch.fixed)
        self.text.layers[1].ple = nn.Module()
        self.text.layers[1].ple.ple_embedding = nn.Module()
        self.text.layers[1].ple.ple_embedding.ngram_embedding = nn.Module()
        self.embedding.lookup = nn.Embedding(31, 3)
        self.lm_head = nn.Linear(3, 31, bias=False)

    @property
    def embedding(self):
        return self.text.layers[1].ple.ple_embedding.ngram_embedding

    def forward(self, tokens, use_cache):
        assert not use_cache
        x = self.embedding.lookup(tokens)
        for layer in self.text.layers:
            x = layer.mlp(x)
        return self.lm_head(x), None


@pytest.fixture
def toy(tmp_path, monkeypatch):
    # An extra document tests that the chosen set is both sparse and out of order.
    for key, value in {"DOCS": 5, "LAYERS": 4, "WIDTH": 68, "HEAD_CHUNK": 5}.items():
        monkeypatch.setattr(rp, key, value)
    gen = torch.Generator().manual_seed(83)
    branches = [_Branch(torch.randn(3, generator=gen) * 0.03) for _ in range(rp.LAYERS)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(917)
        model = _Model(branches).eval()
    rows = [861, 1000, 883, 872, 869]
    ids = torch.randint(31, (rp.DOCS, rp.WIDTH), generator=gen)
    records = [{"row": r, "split": "test", "ids": ids[i].tolist()} for i, r in enumerate(rows)]
    total = rp.DOCS * rp.WIDTH
    keys = torch.randint(243, (rp.LAYERS, total, 1), generator=gen) + torch.arange(8)
    scores = torch.randn(keys.shape, generator=gen).softmax(-1)
    ref = {
        "input_ids": ids,
        "ids": keys,
        "scores": scores,
        "nll": torch.rand(rp.DOCS, rp.WIDTH - 1, generator=gen),
    }
    original = torch.randn(31, 3, generator=gen).bfloat16()
    head = torch.randn(31, 3, generator=gen).bfloat16()

    def source(cache, subset):
        assert cache == tmp_path
        assert [r["row"] for r in subset] == list(rp.ROWS)
        return SimpleNamespace(
            root=cache,
            digest="pinned",
            metadata={"inventory": {rp.HEAD: "head"}},
            rows={"ple_row_ids": torch.arange(31), "ple_row_weights": original},
        )

    def lookup(cache, spec):
        assert spec == "head"
        return head

    monkeypatch.setattr(rp.teacher, "expanded_source", source)
    monkeypatch.setattr(rp.teacher.prep, "tensor", lookup)
    monkeypatch.setattr(rp.moe_cuda, "shared", lambda x, fixed: fixed)
    return (model, branches, tmp_path, records, ref), original.float(), head.float()


def _expected(model, branches, reference, i, ple, head, mode):
    doc = reference["input_ids"][i]
    x = ple[doc] if mode == "source_ple" else model.embedding.lookup(doc)
    region = slice(i * len(doc), (i + 1) * len(doc))
    forced = {"teacher_all": range(4), "teacher_early": range(2), "teacher_late": range(2, 4)}
    for layer, branch in enumerate(branches):
        if layer in forced.get(mode, ()):
            ids = reference["ids"][layer, region]
            probs = reference["scores"][layer, region]
            x = x + (ids * probs).sum(1, keepdim=True) / 256 * torch.tensor([1, -1, 0.5])
        x = x + branch.fixed
    weight = head if mode == "source_head" else model.lm_head.weight
    logits = F.linear(x, weight)[:-1]
    loss = F.cross_entropy(logits, doc[1:], reduction="none")
    target = logits.gather(1, doc[1:, None])
    rank = 1 + (logits > target).sum(-1)
    other = logits.scatter(1, doc[1:, None], -torch.inf).max(-1).values
    return loss, rank, target[:, 0] - other


@torch.inference_mode()
def test_paired_control_metrics_match_independent_projections(toy):
    args, original, head = toy
    model, branches, _, _, ref = args
    modules = [layer.mlp for layer in model.text.layers]
    lookup = model.embedding.lookup
    report = rp.probe(*args, early_layers=2)
    json.dumps(report, allow_nan=False)
    assert report["diagnostic_only"] and list(report["rows"]) == list(map(str, rp.ROWS))
    assert [
        layer.mlp for layer in model.text.layers
    ] == modules and model.embedding.lookup is lookup
    assert not model.lm_head._forward_pre_hooks
    for branch in branches:
        assert len(branch.calls) == 2 * len(rp.ROWS)
    for row, i in zip(rp.ROWS, (4, 2, 0, 3), strict=True):
        doc = report["rows"][str(row)]
        assert doc["index"] == i and doc["teacher_nll"] == ref["nll"][i].tolist()
        assert doc["target_ids"] == ref["input_ids"][i, 1:].tolist()
        controls = doc["controls"]
        assert set(controls) == {
            "normal",
            "source_head",
            "teacher_all",
            "teacher_early",
            "teacher_late",
            "source_ple",
        }
        for mode, actual in controls.items():
            loss, rank, margin = _expected(model, branches, ref, i, original, head, mode)
            torch.testing.assert_close(torch.tensor(actual["nll"]), loss)
            torch.testing.assert_close(torch.tensor(actual["margin"]), margin)
            assert actual["rank"] == rank.tolist()
            assert actual["delta_vs_normal"] == actual["mean_nll"] - controls["normal"]["mean_nll"]
            assert actual["delta_vs_teacher"] == actual["mean_nll"] - doc["teacher_mean_nll"]


@pytest.mark.parametrize("failure", ["head", "force", "ple"])
def test_exceptions_never_leave_hooks_or_swapped_modules(toy, failure, monkeypatch):
    args, _, _ = toy
    model, branches = args[:2]
    modules = [layer.mlp for layer in model.text.layers]
    lookup = model.embedding.lookup

    def fail(*args):
        raise RuntimeError("synthetic failure")

    if failure == "head":
        monkeypatch.setattr(model.lm_head, "forward", fail)
    if failure == "force":
        monkeypatch.setattr(branches[2], "experts", fail)
    if failure == "ple":
        monkeypatch.setattr(rp._SparseRows, "forward", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        rp.probe(*args, early_layers=2)
    assert [layer.mlp for layer in model.text.layers] == modules
    assert model.embedding.lookup is lookup
    assert not model.lm_head._forward_pre_hooks


def test_bad_records_routes_and_reference_rejected(toy):
    args, _, _ = toy
    records, ref = args[-2:]
    with pytest.raises(ValueError, match="boundary"):
        rp.probe(*args, early_layers=0)
    ref["ids"].fill_(1)
    with pytest.raises(ValueError, match="expert IDs"):
        rp.probe(*args, early_layers=2)
    records[1]["ids"][0] += 1
    with pytest.raises(ValueError, match="tokens differ"):
        rp.probe(*args, early_layers=2)
    records[1]["split"] = "calibration"
    with pytest.raises(ValueError, match="test documents"):
        rp.probe(*args, early_layers=2)
