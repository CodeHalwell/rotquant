"""Check the five body conditions independently, including saved-score replay."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

pytest.importorskip("safetensors")

from safetensors.torch import save_file

from scripts import qwen4_route_body as rb


class _Expert:
    fixed = 0.1

    def experts(self, x, ids, scores):
        return x + (ids * scores).sum(-1, keepdim=True) / 100


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = nn.Module()
        self.text.embed_tokens = nn.Embedding(13, 3).bfloat16()
        self.text.dense = nn.Linear(3, 3, bias=False)
        self.text.register_buffer("multiplier", torch.tensor([2**52 + 17]))
        self.text.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in self.text.layers:
            layer.mlp = nn.Identity()
        layer.ple = nn.Module()
        layer.ple.ple_embedding = nn.Module()
        layer.ple.ple_embedding.ngram_embedding = nn.Module()
        self.table.lookup = nn.Embedding(13, 3)
        self.lm_head = nn.Linear(3, 13, bias=False)

    @property
    def table(self):
        return self.text.layers[1].ple.ple_embedding.ngram_embedding

    def forward(self, ids, use_cache):
        assert not use_cache
        x = self.text.dense(self.text.embed_tokens(ids).float()) + self.table.lookup(ids)
        for layer in self.text.layers:
            x = layer.mlp(x)
        return self.lm_head(x), None


def _cache(path, values):
    path.mkdir()
    inventory = {}
    for i, (key, tensor) in enumerate(values.items()):
        spec = {
            "shard": f"part{i}",
            "start": 8,
            "stop": 8 + tensor.nbytes,
            "shape": list(tensor.shape),
            "dtype": "I64" if tensor.dtype == torch.long else "BF16",
        }
        file = rb.body.prep._file(path, spec)
        file.write_bytes(tensor.view(torch.uint8).numpy().tobytes())
        spec["sha256"] = rb.sha(file)
        inventory[key if key == rb.body.HEAD else rb.body.TEXT + key] = spec
    return rb.write(
        path / "sources.json",
        {
            "inventory": inventory,
            "revision": rb.body.prep.REVISION,
            "audit_sha256": rb.body.prep.DIGEST,
        },
    )


@pytest.fixture
def case(tmp_path, monkeypatch):
    for key, value in {"WIDTH": 7, "DOCS": 4, "LAYERS": 2}.items():
        monkeypatch.setattr(rb.probe, key, value)
    monkeypatch.setattr(rb.measure.report.metrics, "_LAYERS", 2)
    monkeypatch.setattr(rb.body, "CHUNK", 9)
    monkeypatch.setattr(rb.probe.moe_cuda, "shared", lambda x, fixed: fixed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(458)
        model = _Toy().eval()
    gen = torch.Generator().manual_seed(71)
    original = {
        "embed_tokens.weight": torch.randn(13, 3, generator=gen).bfloat16(),
        "dense.weight": torch.randn(3, 3, generator=gen).bfloat16(),
        "multiplier": torch.tensor([2**56 + 3]),
        "lm_head.weight": torch.randn(13, 3, generator=gen).bfloat16(),
    }
    monkeypatch.setattr(rb.body, "COUNT", len(original))
    digest = _cache(tmp_path / "cache", original)
    ids = torch.randint(0, 11, (4, 7), generator=gen)
    records = [
        {"row": row, "split": "test", "ids": seq.tolist()}
        for row, seq in zip(reversed(rb.probe.ROWS), ids, strict=True)
    ]
    ple = torch.randn(13, 3, generator=gen).bfloat16()
    rows = {
        "ids": ids.unique(),
        "embeddings": original["embed_tokens.weight"][ids.unique()],
        "ple_row_ids": torch.arange(13),
        "ple_row_weights": ple,
    }
    routes = torch.randint(0, 100, (2, 28, 1), generator=gen) + torch.arange(8)
    ref = {
        "input_ids": ids,
        "ids": routes,
        "scores": torch.randn(2, 28, 8, generator=gen).sort(-1, descending=True).values.softmax(-1),
        "nll": torch.rand(4, 6, generator=gen),
    }
    metadata = {"source_sha256": digest, "records_sha256": "records", "scores_sha256": "teacher"}
    lock = {"manifest_sha256": "pinned"}
    trial = tmp_path / "routed"
    trial.mkdir()
    lock_sha = rb.write(trial / "lock.json", lock)
    measured = tmp_path / "measured/routed"
    measured.mkdir(parents=True)
    normal = torch.stack([torch.tensor(rb.probe._run(model, doc)["nll"]) for doc in ids])
    save_file(dict(ref, nll=normal), measured / "scores.safetensors")
    receipt = {
        **lock,
        **metadata,
        "teacher_sha256": "teacher",
        "lock_sha256": lock_sha,
        "scores_sha256": rb.sha(measured / "scores.safetensors"),
    }
    rb.write(measured / "report.json", receipt)
    monkeypatch.setattr(
        rb.measure, "inputs_for_trial", lambda *a: (metadata, ref, [], records, lock)
    )
    monkeypatch.setattr(rb.measure, "load_model", lambda *a: (model, [_Expert(), _Expert()], None))
    source = SimpleNamespace(root=tmp_path / "cache", digest=digest, rows=rows)
    monkeypatch.setattr(rb.probe.teacher, "expanded_source", lambda *a: source)
    return (tmp_path, tmp_path, "routed", tmp_path / "result.json"), model, original, ple, ref


def _expected(doc, index, mode, before, original, ple, ref):
    full = mode.startswith("source_except_experts")
    table = ple.float() if full else before["ple"]
    embed = original if full or mode == "source_embedding" else before
    dense = original if full or mode == "source_body" else before
    head = original if full else before
    x = (
        F.linear(embed["embed_tokens.weight"][doc].float(), dense["dense.weight"].float())
        + table[doc]
    )
    if mode == "source_except_experts_forced":
        region = slice(index * len(doc), (index + 1) * len(doc))
        for delta in (ref["ids"][:, region] * ref["scores"][:, region]).sum(-1, keepdim=True):
            x = x + delta / 100 + 0.1
    logits = F.linear(x, head["lm_head.weight"].float())[:-1]
    loss = F.cross_entropy(logits, doc[1:], reduction="none")
    true = logits.gather(1, doc[1:, None])
    rank = 1 + (logits > true).sum(-1)
    margin = true[:, 0] - logits.scatter(1, doc[1:, None], -torch.inf).amax(1)
    return loss, rank, margin


def test_body_and_embedding_interventions_are_independent(case):
    args, model, original, ple, ref = case
    before = {
        "ple": model.table.lookup.weight.detach(),
        "embed_tokens.weight": model.text.embed_tokens.weight.detach().clone(),
        "dense.weight": model.text.dense.weight.detach().clone(),
        "lm_head.weight": model.lm_head.weight.detach().clone(),
    }
    result = rb.run(*args)
    assert result["diagnostic_only"] and result == json.loads(args[-1].read_bytes())
    assert torch.equal(model.text.multiplier, original["multiplier"])
    assert torch.equal(model.text.embed_tokens.weight, before["embed_tokens.weight"])
    assert isinstance(model.table.lookup, nn.Embedding)
    assert all(isinstance(layer.mlp, nn.Identity) for layer in model.text.layers)
    assert list(result["rows"]) == list(map(str, rb.probe.ROWS))
    for index, row in enumerate(reversed(result["rows"].values())):
        assert row["index"] == index
        controls = row["controls"]
        assert set(controls) == {
            "normal",
            "source_body",
            "source_embedding",
            "source_except_experts",
            "source_except_experts_forced",
        }
        for mode, result in controls.items():
            expected = _expected(ref["input_ids"][index], index, mode, before, original, ple, ref)
            for key, tensor in zip(("nll", "rank", "margin"), expected, strict=True):
                torch.testing.assert_close(torch.tensor(result[key]), tensor)
            assert result["delta_vs_normal"] == result["mean_nll"] - controls["normal"]["mean_nll"]
            assert (
                result["delta_vs_teacher"]
                == result["mean_nll"] - ref["nll"][index].double().mean().item()
            )
    with pytest.raises(FileExistsError):
        rb.run(*args)


def test_normal_replay_required_before_any_restoration(case):
    args, model, *_ = case
    model.lm_head.weight.detach().zero_()
    original = model.text.dense.weight.detach().clone()
    with pytest.raises(ValueError, match="Normal replay"):
        rb.run(*args)
    assert torch.equal(model.text.dense.weight, original) and not args[-1].exists()


def test_reject_wrong_score_receipt(case):
    args, *_ = case
    (args[0] / "routed/lock.json").write_text("{}")
    with pytest.raises(ValueError, match="different trial"):
        rb.run(*args)
    assert not args[-1].exists()


def test_embedding_restored_on_error(case):
    _, model, *_ = case
    before = model.text.embed_tokens.weight.detach().clone()
    rows = {"ids": torch.tensor([0, 2]), "embeddings": torch.ones(2, 3)}
    with (
        torch.no_grad(),
        pytest.raises(RuntimeError, match="synthetic"),
        rb._embedding(model, rows),
    ):
        raise RuntimeError("synthetic")
    assert torch.equal(before, model.text.embed_tokens.weight)
