"""Free-generation gating, development-only feedback and deterministic stop handling."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rotquant import adviser, auto, auto_repetition, auto_search, cli, study
from rotquant.auto_bank import Variant


class Tokenizer:
    chat_template = "fixture"
    all_special_tokens = ("<eos>",)
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens):
        return [11, len(text)]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": False,
            "return_dict": False,
        }
        return torch.tensor([1, *self.encode(messages[0]["content"], add_special_tokens=False)])

    def decode(self, ids, *, skip_special_tokens):
        lookup = {2: "" if skip_special_tokens else "<eos>", 3: "<think>", 4: "</think>"}
        return "".join(lookup.get(item, "x") for item in ids)


class Model(torch.nn.Module):
    def __init__(self, *answers):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.outputs = iter(answers)
        self.requests = []

    def generate(self, *, input_ids, attention_mask, stopping_criteria, **kwargs):
        assert not torch.is_grad_enabled()
        assert torch.all(attention_mask == 1)
        assert kwargs["do_sample"] is False
        assert kwargs["no_repeat_ngram_size"] == 0 and kwargs["repetition_penalty"] == 1
        assert not stopping_criteria[0](input_ids, scores=None)
        self.requests.append((input_ids[0].tolist(), kwargs))
        return SimpleNamespace(sequences=torch.tensor([input_ids[0].tolist() + next(self.outputs)]))


def prepare(**settings):
    report = {"smoke": False}
    probe = auto_repetition.prepare(
        Model(), Tokenizer(), auto.CompressionConfig(**settings), report, set()
    )
    return probe, report


def test_different_coding_loop_is_rejected_even_at_same_rate():
    probe, report = prepare()
    assert report["repetition"]["passed"] is None
    complete = [6, 2]
    repeated = [7, 8, 9, 10] * 16 + [2]
    baseline = Model(repeated, complete, complete)
    candidate = Model(complete, repeated, list(range(11, 267)))
    reference = probe.measure(baseline, lambda: None)
    result = probe.measure(candidate, lambda: None, reference=reference)
    assert baseline.requests == candidate.requests
    assert result["completion_rate"] == pytest.approx(2 / 3)
    assert result["reference_repetition_rate"] == result["repetition_rate"] == pytest.approx(1 / 3)
    assert result["rows"][1]["repetition"] == {"start": 0, "period": 4, "length": 64}
    assert result["new_loops"] == ["imports"]
    assert result["invalid_answers"] == []
    assert result["passed"] is False
    assert not result["rows"][2]["completed"]


def test_duplicate_blocks_are_diagnostic_even_on_partial_replies():
    probe, _ = prepare()
    complete = [6, 2]
    reference = probe.measure(Model(*([complete] * 3)), lambda: None)
    section = list(range(10, 74))
    duplicate = [*section, 85, *section, 86]
    for eos in (True, False):
        reply = duplicate + ([2] if eos else [])
        result = probe.measure(Model(complete, reply, complete), lambda: None, reference=reference)
        assert result["duplicate_block_rate"] == pytest.approx(1 / 3)
        assert result["rows"][1]["repeated_block"]["length"] == 64
        assert result["repetition_rate"] == 0
        assert result["passed"] is eos


def test_new_capped_copy_rejected_by_prompt_even_at_same_duplicate_rate():
    probe, _ = prepare(repetition_tokens=128)
    complete = [6, 2]
    capped = list(range(10, 74)) * 2
    reference = probe.measure(Model(capped, complete, complete), lambda: None)
    for answers, expected in (
        ((complete, capped, complete), ["imports"]),
        ((capped, complete, complete), []),
    ):
        result = probe.measure(Model(*answers), lambda: None, reference=reference)
        assert result["repetition_rate"] == 0
        assert result["duplicate_block_rate"] == result["reference_duplicate_block_rate"]
        assert result["new_capped_copies"] == expected
        assert result["passed"] is (not expected)
        assert auto_repetition.summary(result)["new_capped_copies"] == expected


def test_greedy_generation_detects_a_real_repeated_token_stream():
    hf = pytest.importorskip("transformers")
    config = hf.LlamaConfig(
        vocab_size=256,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
    )
    with torch.random.fork_rng(devices=[]):
        model = hf.LlamaForCausalLM(config).eval()
    # An all-zero readout makes the unmodified HF greedy sampler choose ID 0 every time.
    with torch.no_grad():
        model.get_output_embeddings().weight.zero_()
    probe = auto_repetition.prepare(
        model,
        Tokenizer(),
        auto.CompressionConfig(context_length=96, repetition_tokens=64),
        {"smoke": False},
        set(),
    )
    result = probe.measure(model, lambda: None)
    assert result["repetition_rate"] == 1
    assert all(
        row["repetition"] == {"start": 0, "length": 64, "period": 1} for row in result["rows"]
    )


@pytest.mark.parametrize("bad", [[], [2], [6], [3, 6, 2], [3, 6, 4, 2], [3, *range(11, 266)]])
def test_empty_interrupted_or_hidden_responses_never_pass(bad):
    probe, _ = prepare()
    answer = [3, 6, 4, 9, 2]
    reference = probe.measure(Model(*([answer] * 3)), lambda: None)
    result = probe.measure(Model(bad, answer, answer), lambda: None, reference=reference)
    assert result["invalid_answers"] == ["gateway"]
    assert not result["passed"]


def test_hidden_repetition_and_draft_do_not_count_against_the_visible_reply():
    probe, _ = prepare(repetition_tokens=130)
    probe.tokenizer.decode = lambda ids, *, skip_special_tokens: "".join(
        {2: "" if skip_special_tokens else "<eos>", 3: "<think>", 4: "</think>"}.get(i, chr(i))
        for i in ids
    )
    probe.tokenizer.encode = lambda text, *, add_special_tokens: list(map(ord, text))
    clean = [90, 2]
    reference = probe.measure(Model(clean, clean, clean), lambda: None)
    hidden_loop = [3, *([90] * 64), 4, *clean]
    draft = list(range(64, 128))
    capped = [3, *draft, 4, *draft]
    result = probe.measure(Model(hidden_loop, capped, clean), lambda: None, reference=reference)
    assert result["passed"] and result["duplicate_block_rate"] == 0
    assert not result["rows"][1]["completed"] and result["rows"][1]["generated_tokens"] == 130
    assert result["rows"][1]["output_sha256"] == auto_search.fingerprint(capped)
    visible_loop = [3, 90, 4, *([90] * 64), 2]
    result = probe.measure(Model(visible_loop, clean, clean), lambda: None, reference=reference)
    assert not result["passed"] and result["new_loops"] == ["gateway"]
    assert result["rows"][0]["repetition"]["start"] == 0


def test_corrupt_generation_and_budget_abort():
    probe, _ = prepare()
    for seq in [[1, 2, 3], list(range(10, 267))]:
        with pytest.raises(ValueError, match="coding stop"):
            probe.measure(Model(seq), lambda: None)
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise auto._Expired

    with pytest.raises(auto._Expired):
        probe.measure(Model([8, 2]), check)
    assert probe.info["status"] == "interrupted" and probe.info["passed"] is None
    assert probe.info["partial"]["valid"] is False


def test_timed_out_restart_keeps_the_partial_duplicate_diagnostic():
    probe, _ = prepare()

    class TimedOut(Model):
        def generate(self, *, input_ids, stopping_criteria, **kwargs):
            ids = torch.cat([input_ids, torch.tensor([list(range(10, 74)) * 2])], dim=1)
            stopping_criteria[0](ids, scores=None)
            pytest.fail("Expected generation to stop")

    budget = iter([True, False])

    def check():
        if not next(budget):
            raise auto._Expired

    with pytest.raises(auto._Expired):
        probe.measure(TimedOut(), check)
    assert not probe.info["partial"]["valid"]
    assert probe.info["partial"]["repeated_block"]["length"] == 64
    assert probe.info["passed"] is None


def test_inconclusive_reference_stops_adaptation():
    measurement = study._measurement(
        {"status": "no_qualified_model", "repetition": {"status": "inconclusive"}},
        auto.CompressionConfig(),
        "RQ4",
        0,
        Path("trial"),
    )
    assert not measurement["passes_selection"]
    assert study._next({"tier": "RQ4", "trials": [measurement], "tolerance": 0.02})["stop"]


def test_disabled_smoke_and_short_context_are_explicitly_unmeasured():
    for kwargs in ({"repetition_tokens": 0}, {"context_length": 64}):
        probe, report = prepare(**kwargs)
        assert probe is None
        assert (
            report["repetition"]["status"] == "skipped" and report["repetition"]["passed"] is None
        )
    report = {"smoke": True}
    assert auto_repetition.prepare(None, None, auto.CompressionConfig(), report, set()) is None
    with pytest.raises(ValueError, match="positions"):
        prepare(context_length=66, repetition_tokens=64)
    probe, _ = prepare(context_length=96, repetition_tokens=64)
    assert all(p.cap == 64 for p in probe.prompts)
    for limit in (False, -1, 63, 64.0, 2048):
        with pytest.raises(ValueError, match="repetition_tokens"):
            auto.CompressionConfig(repetition_tokens=limit)
    args = cli.parser().parse_args(["compress", "test", "--repetition-tokens", "128"])
    assert args.repetition_tokens == 128


@pytest.mark.parametrize(
    "measurement", [{}, {"repetition": {"passed": False}}, {"repetition": {"passed": None}}]
)
def test_first_ppl_winner_cannot_short_circuit_the_search(measurement):
    metrics = {"tokens": 42, "ppl": 1.0}
    result = auto_search.search(
        {"q": [Variant("q", 3, 10, 0.2, "x"), Variant("q", 4, 11, 0.1, "y")]},
        fixed=1,
        cap=12,
        baseline={**metrics, "repetition": {"repetition_rate": 0}},
        max_trials=2,
        tolerance=0.02,
        measure=lambda p: {
            **metrics,
            **(measurement if p["q"].bits == 3 else {"repetition": {"passed": True}}),
        },
    )
    assert [t.passes for t in result] == [False, True]
    assert auto_search.rank_trials(result)[0].plan["q"].bits == 4


def test_agent_uses_coding_feedback_but_never_sees_raw_outputs_or_reloaded_results():
    probe, _ = prepare()
    ref = probe.measure(Model([7, 2], [7, 2], [7, 2]), lambda: None)
    result = probe.measure(Model([7, 2], [9] * 64 + [2], [7, 2]), lambda: None, reference=ref)
    cfg = auto.CompressionConfig(bits=(4,))
    report = {
        "status": "development_only",
        "settings": {"bits": [4], "max_ppl_increase": 0.02},
        "selection": {
            "passes_selection": False,
            "increase": 0.001,
            "selection": {"tokens": 9, "repetition": result},
        },
        "export": {"artifact_bytes": 10},
        "repetition": {"reload": {"secret": "hidden"}},
    }
    observation = adviser.observe(report)
    assert adviser.advise(observation)["bits"] == [4, 5]
    trial = study._measurement(report, cfg, "RQ4", 0, Path("trial"))
    assert trial["repetition"]["new_loops"] == ["imports"]
    assert study.frontier([trial]) == []
    assert not trial["passes_selection"]
    assert study._next({"tier": "RQ4", "tolerance": 0.02, "trials": [trial]})["settings"][
        "bits"
    ] == [4, 5]
    for data in (trial, observation):
        assert "secret" not in json.dumps(data)
        assert "output_sha256" not in json.dumps(data)
        assert "rows" not in json.dumps(data)
