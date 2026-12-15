"""Local auto-compressor tests. HF fixtures are constructed from tiny configs only."""

from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rotquant.auto_eval import (
    WIKITEXT_REVISION,
    PrefixReplay,
    evaluate,
    make_splits,
    wikitext_splits,
)


class _Characters:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(text.encode())


def _rows(splits):
    return {k: [row.tolist() for row in v] for k, v in splits.items()}


def _wiki_lines(articles):
    for i in articles:
        yield {"text": ""}
        yield {"text": f" = Article {i} = \n"}
        yield {"text": f"Opening {i}\n"}
        yield {"text": " = = A section = = \n"}
        yield {"text": f"Body {i}\n"}
        yield {"text": "== Another section ==\n"}
        yield {"text": f"Ending {i}"}


def _wiki_tokenizer(text, *, add_special_tokens):
    assert not add_special_tokens
    title, opening, section, body, subsection, ending = text.splitlines()
    i = int(title.split()[2])
    assert (opening, body, ending) == (f"Opening {i}", f"Body {i}", f"Ending {i}")
    assert section.strip() == "= = A section = =" and subsection == "== Another section =="
    # Only the last two test articles are eligible for the long screen.
    length = 93 if i >= 208 else 46
    return {"input_ids": [i * 100 + offset for offset in range(length)]}


def test_pinned_wikitext_official_splits_distinct_articles_and_seeded_windows(monkeypatch):
    calls = []

    def load_dataset(dataset, config, *, split, revision):
        assert (dataset, config) == ("Salesforce/wikitext", "wikitext-2-raw-v1")
        assert revision == WIKITEXT_REVISION == "b08601e04326c79dfdd32d625aee71d232d685c3"
        calls.append(split)
        return _wiki_lines(
            {"train": range(8), "validation": range(100, 106), "test": range(200, 210)}[split]
        )

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    kwargs = {"context_length": 65, "seed": 124}
    groups = wikitext_splits(_wiki_tokenizer, **kwargs)
    assert calls == ["train", "validation", "test"]
    assert _rows(groups) == _rows(wikitext_splits(_wiki_tokenizer, **kwargs))
    assert _rows(groups) != _rows(wikitext_splits(_wiki_tokenizer, context_length=65, seed=0))
    for role, expected in (
        ("calibration", range(8)),
        ("selection", range(100, 106)),
        ("test", range(200, 208)),
        ("long_test", range(208, 210)),
    ):
        rows = groups[role]
        assert sorted(int(x[0, 0]) // 100 for x in rows) == list(expected)
        for row in rows:
            assert row.shape == (1, 65 if role == "long_test" else 32)
            assert row.dtype == torch.long and row.device.type == "cpu"
            assert torch.all(row.diff() == 1)


def test_wikitext_rejects_leaks_missing_coverage_and_expired_budget(monkeypatch):
    calls = []

    def load_dataset(*args, split, **kwargs):
        calls.append(split)
        # A training article repeated in test cannot count as an independent test row.
        return _wiki_lines(
            {"train": range(8), "validation": range(100, 106), "test": [0, *range(201, 210)]}[split]
        )

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))

    def expired():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        wikitext_splits(_wiki_tokenizer, context_length=65, check_budget=expired)
    assert not calls
    with pytest.raises(ValueError, match="WikiText test has too few"):
        wikitext_splits(_wiki_tokenizer, context_length=65)
    with pytest.raises(ValueError, match="WikiText train has too few"):
        wikitext_splits(_wiki_tokenizer, context_length=512)


@pytest.mark.parametrize("ceiling", [32, 128, 512, 32768])
def test_builtin_offline_smoke_is_disjoint(ceiling):
    kwargs = {"data": None, "context_length": ceiling}
    splits = make_splits(_Characters(), **kwargs)
    assert _rows(splits) == _rows(make_splits(_Characters(), **kwargs))
    assert set(splits) == {"calibration", "selection", "test", "long_test"}
    rows = [x for group in splits.values() for x in group]
    assert len(rows) == len({tuple(row[0].tolist()) for row in rows})
    assert all(
        x.ndim == 2
        and x.shape[0] == 1
        and x.dtype == torch.long
        and 2 <= x.numel() <= ceiling
        and x.device.type == "cpu"
        for x in rows
    )
    short = [x.numel() for key, group in splits.items() if key != "long_test" for x in group]
    assert min(x.numel() for x in splits["long_test"]) > max(short)


def test_plain_sampling_is_seeded_across_file_and_document(tmp_path):
    data = tmp_path / "paragraphs.txt"
    sources = ["".join(chr(code + 256 * i) for i in range(35)) for code in range(1, 101)]
    data.write_text("\n \n".join(sources), encoding="utf-8")

    # Unique token ranges identify both the original paragraph and the sampled offset.
    def tokenizer(text, **kwargs):
        return {"input_ids": [list(map(ord, text))]}

    kwargs = {"data": data, "context_length": 16, "seed": 17}
    splits = make_splits(tokenizer, **kwargs)
    assert _rows(splits) == _rows(make_splits(tokenizer, **kwargs))
    assert _rows(splits) != _rows(make_splits(tokenizer, **{**kwargs, "seed": 18}))
    assert [len(v) for v in splits.values()] == [8, 6, 8, 2]
    start = [int(x[0, 0]) for v in splits.values() for x in v]
    assert len({x % 256 for x in start}) == 24
    assert max(x % 256 for x in start) > 24
    assert max(start) > 256


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
    return make_splits(_Characters(), data=path, context_length=32)


def test_jsonl_mixed_split_labels_and_validation(tmp_path):
    data = tmp_path / "docs.jsonl"
    rows = [
        {"text": "abcdef", "split": "calibration"},
        {"text": "defghi"},
        {"text": "jklmno", "split": "selection"},
        {"text": "P" * 32, "split": "long_test"},
    ]
    splits = _jsonl(data, rows)
    assert splits["test"][0][0].tolist() == list(b"defghi")
    assert splits["selection"][0][0].tolist() == list(b"jklmno")
    assert splits["long_test"][0].numel() == 32
    with pytest.raises(ValueError, match="invalid split"):
        _jsonl(data, [*rows, {"text": "abc", "split": "typo"}])
    with pytest.raises(ValueError, match="duplicate"):
        _jsonl(data, [*rows, {"text": " abcdef  ", "split": "test"}])
    with pytest.raises(ValueError, match="duplicate source_row"):
        _jsonl(
            data,
            [
                *rows,
                {"text": "first excerpt", "source_row": 42},
                {"text": "second excerpt", "source_row": 42},
            ],
        )
    with pytest.raises(ValueError, match="distinct"):
        _jsonl(data, rows[:3])
    with pytest.raises(ValueError, match="long_test"):
        _jsonl(data, [*rows[:3], {"text": "xy", "split": "long_test"}])
    with pytest.raises(ValueError, match="at least two"):
        _jsonl(data, [*rows, {"text": "x", "split": "test"}])
    with pytest.raises(ValueError, match="window"):
        _jsonl(
            data,
            [*rows, {"text": "Z" * 99, "split": "test"}, {"text": "Z" * 100, "split": "selection"}],
        )


def _reference(model, rows):
    with torch.no_grad():
        losses = []
        for row in rows:
            logits = model(input_ids=row, use_cache=False).logits.float()
            losses.append(-logits[:, :-1].log_softmax(-1).gather(-1, row[:, 1:, None]).double())
    return torch.cat(losses, 1).mean().item(), [x.mean().item() for x in losses]


class _Custom(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.register_buffer("scores", torch.arange(16).view(4, 4).float())

    def forward(self, input_ids, use_cache):
        assert not use_cache and not self.training and not torch.is_grad_enabled()
        self.calls.append(input_ids.shape)
        return SimpleNamespace(logits=self.scores[input_ids].tanh())


def test_generic_true_logits_no_document_join_token_weights_and_failure():
    model = _Custom()
    rows = [torch.tensor([[0, 1]]), torch.tensor([[3, 1, 1, 0, 0]])]
    actual = evaluate(model, rows, replay=PrefixReplay())
    assert model.training
    assert model.calls == [(1, 2), (1, 5)]
    nll, means = _reference(model.eval(), rows)
    assert actual["tokens"] == 5
    assert actual["nll"] == pytest.approx(nll)
    assert actual["document_nll"] == pytest.approx(means)
    assert actual["ppl"] == pytest.approx(math.exp(nll))
    for invalid in [
        [],
        [torch.zeros(1, 1, dtype=torch.long)],
        [torch.ones(2, 3)],
        [torch.tensor([[-100, 2]])],
    ]:
        with pytest.raises(ValueError):
            evaluate(model, invalid)
    model.scores[0] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        evaluate(model, rows)


def _tiny(kind):
    hf = pytest.importorskip("transformers")
    cls = getattr(hf, kind + "ForCausalLM")
    cfg = getattr(hf, kind + "Config")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(592)
        config = cfg(
            vocab_size=67,
            hidden_size=32,
            intermediate_size=40,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=256,
            tie_word_embeddings=False,
        )
        return cls(config).eval()


@pytest.mark.parametrize("kind", ["Llama", "Qwen2", "Qwen3"])
def test_replay_matches_exact_forward_after_swaps_and_edits(kind):
    model = _tiny(kind)
    rows = [torch.arange(142).remainder(67).unsqueeze(0), torch.tensor([[4, 21, 3, 12]])]
    replay = PrefixReplay()
    original_layers = model.model.layers

    def score(skipped):
        nll, means = _reference(model, rows)
        before = replay.stats()["skipped_layers"]
        scored = evaluate(model, rows, replay=replay)
        assert scored["nll"] == pytest.approx(nll, abs=1e-6)
        assert scored["document_nll"] == pytest.approx(means, abs=1e-6)
        assert replay.stats()["skipped_layers"] - before == skipped * len(rows)
        assert replay.stats()["cached_bytes"] <= replay.stats()["max_bytes"]
        assert model.model.layers is original_layers

    score(0)
    score(3)
    model.model.layers[2].mlp.down_proj = nn.Linear(40, 32, bias=False)
    score(2)
    with torch.no_grad():
        model.model.layers[1].mlp.gate_proj.weight.mul_(0.1)
    score(1)
    with torch.no_grad():
        model.lm_head.weight.neg_()
        model.model.norm.weight.mul_(1.2)
    score(3)
    with torch.no_grad():
        model.model.embed_tokens.weight[4].zero_()
    score(0)
    rows[1][0, 1] = 8
    score(0)
    model.model.rotary_emb.inv_freq.mul_(0.9)
    score(0)
    assert json.loads(json.dumps(replay.stats())) == replay.stats()


def test_cache_cap_and_deadline_during_chunked_head():
    model = _tiny("Llama")
    replay = PrefixReplay(max_bytes=10)
    rows = [torch.arange(151).remainder(67).unsqueeze(0)]
    chunks = []
    hook = model.lm_head.register_forward_hook(lambda _, inputs, out: chunks.append(out.shape[1]))
    try:
        evaluate(model, rows, replay=replay)
        assert chunks == [128, 22]
        assert replay.stats()["cached_bytes"] == 0
        chunks.clear()

        def stop_after_first_chunk():
            if chunks:
                raise TimeoutError

        model.train()
        with pytest.raises(TimeoutError):
            evaluate(model, rows, check_budget=stop_after_first_chunk, replay=replay)
        assert chunks == [128]
        assert model.training and model.lm_head.training
    finally:
        hook.remove()


def test_replay_budget_fits_one_intermediate_checkpoint():
    model = _tiny("Llama")
    rows = [torch.tensor([[1, 3, 5, 7, 11]])]
    cap = rows[0].numel() * model.config.hidden_size * next(model.parameters()).element_size()
    replay = PrefixReplay(max_bytes=cap)
    evaluate(model, rows, replay=replay)
    assert replay.stats()["cached_bytes"] == cap
    model.model.layers[2].mlp.down_proj = nn.Linear(40, 32, bias=False)
    assert evaluate(model, rows, replay=replay) == evaluate(model, rows)
    assert replay.stats()["skipped_layers"] == 2
    assert replay.stats()["cached_bytes"] == cap


@pytest.mark.parametrize("multimodal", [False, True])
def test_hybrid_qwen35_replay_and_packed_weight_mutation(multimodal):
    hf = pytest.importorskip("transformers")
    from rotquant.linear import QuantLinear
    from rotquant.quantize import QuantConfig
    from rotquant.rotate import RandomizedHadamard
    from scripts.preflight_packed_validation import tiny_model

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(344)
        model = tiny_model()
        if not multimodal:
            model = hf.Qwen3_5ForCausalLM(model.config.text_config).eval()
    body = model.model.language_model if multimodal else model.model
    rows = [torch.tensor([[1, 10, 45, 49, 84, 3, 45, 128]])]
    replay = PrefixReplay()
    mlp = body.layers[1].mlp
    mlp.up_proj = QuantLinear.from_linear(
        mlp.up_proj,
        QuantConfig(bits=4, group_size=128),
        weight_rotation=RandomizedHadamard(128, block=128, seed=0),
        fallback=False,
    ).eval()
    for mutate, skip in [(False, 0), (False, 2), (True, 1)]:
        if mutate:
            mlp.up_proj.qweight.scales.zero_()
        nll, _ = _reference(model, rows)
        before = replay.stats()["skipped_layers"]
        assert evaluate(model, rows)["nll"] == pytest.approx(nll, abs=1e-6)
        assert evaluate(model, rows, replay=replay)["nll"] == pytest.approx(nll, abs=1e-6)
        assert replay.stats()["skipped_layers"] - before == skip
