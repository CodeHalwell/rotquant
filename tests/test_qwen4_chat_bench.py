"""Regression checks for the streaming reasoning benchmark and opt-in runtime."""

import json

import pytest

from scripts import build_qwen4_server as build
from scripts import qwen4_chat_bench as chat


def _events(reasoning="a", content="b", finish="stop", n=41, ms=1000):
    def delta(field, text):
        return json.dumps({"model": chat.MODEL, "choices": [{"delta": {field: text}}]})

    stats = {
        "model": chat.MODEL,
        "choices": [],
        "usage": {"completion_tokens": 41, "prompt_tokens": 40},
        "timings": {
            "predicted_n": n,
            "predicted_ms": ms,
            "cache_n": 23,
            "prompt_n": 17,
            "prompt_ms": 100,
        },
    }
    return [
        (0.1, delta("role", "assistant")),
        (0.2, delta("reasoning_content", reasoning)),
        (0.8, delta("content", content)),
        (
            1.2,
            json.dumps({"model": chat.MODEL, "choices": [{"delta": {}, "finish_reason": finish}]}),
        ),
        (1.21, json.dumps(stats)),
        (1.22, "[DONE]"),
    ]


def test_first_token_comes_from_prompt_and_first_answer_is_separate():
    msg, row = chat.parse_stream(_events(), 1.25)
    assert msg == {"role": "assistant", "content": "b", "reasoning_content": "a"}
    assert row["decode_tps"] == 40 and row["ui_tps"] == 41
    assert row["first_answer_s"] == 0.8 and row["first_delta_s"] == 0.2
    assert row["end_to_end_tps"] == 41 / 1.25
    assert "content" not in row and "reasoning_content" not in row
    assert (
        row["response_sha256"]
        != chat.parse_stream(_events(reasoning="c"), 1.25)[1]["response_sha256"]
    )


def test_capped_reasoning_is_not_a_completed_answer():
    _, row = chat.parse_stream(_events(content="", finish="length"), 1.25)
    assert row["finish"] == "length" and row["first_answer_s"] is None
    assert row["answer_chars"] == 0


@pytest.mark.parametrize(
    "events",
    [
        _events()[:-1],
        _events(n=40),
        _events(reasoning=""),
        _events(ms=0),
        _events(finish="error"),
        _events(ms=float("nan")),
        [(0.1, '{"error":"failure"}')] + _events(),
        [(0.1, '{"model":"other","choices":[]}')] + _events(),
    ],
)
def test_not_a_valid_reasoning_measurement(events):
    with pytest.raises(ValueError):
        chat.parse_stream(events, 1.25)


def test_stats_use_elapsed_time_and_all_requests():
    rows = [chat.parse_stream(_events(ms=ms), ms / 1000 + 0.25)[1] for ms in (500, 1500)]
    result = chat.aggregate(rows)
    assert result["decode_tps"] == 40
    assert result["at_least_40"] == 1
    assert result["at_least_60"] == 1
    assert result["end_to_end_at_least_60"] == 0
    assert result["end_to_end_tps"] == 82 / 2.5
    with pytest.raises(ValueError):
        chat.aggregate([])


def test_new_chat_and_follow_up_cache_and_tool_policy():
    messages = [{"role": "user", "content": "hello"}]
    plain = chat.request_body(messages, 0, 512, False)
    assert plain["chat_template_kwargs"]["enable_thinking"] is True
    assert plain["stream"] and not plain["cache_prompt"] and "tools" not in plain
    messages = messages + [
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "how?"},
    ]
    enabled = chat.request_body(messages, 1, 512, True)
    assert (
        enabled["cache_prompt"] and enabled["chat_template_kwargs"] == plain["chat_template_kwargs"]
    )
    assert [d["function"]["name"] for d in enabled["tools"]] == ["get_datetime", "get_info"]


@pytest.mark.parametrize("low", [False, True])
def test_build_chat_extends_pinned_hybrid_and_records_hash(tmp_path, monkeypatch, low):
    applied = []

    def prepare(checkout, output, **options):
        assert options["metal_hybrid"] is True
        return output / "src", {}

    monkeypatch.setattr(build, "prepare", prepare)
    monkeypatch.setattr(build, "_apply", lambda source, patch: applied.append(patch.name))
    monkeypatch.setattr(build, "_backend", lambda *_: [])
    monkeypatch.setattr(build, "digest", lambda path: "a" * 64)
    monkeypatch.setattr(build.subprocess, "run", lambda *a, **k: None)
    build.build(tmp_path, tmp_path, 1, metal_chat=not low, metal_chat_low=low)
    expected = ["rotquant-qwen4-chat-metal.patch"]
    if low:
        expected.append("rotquant-qwen4-low-server.patch")
    assert applied == expected
    inputs = json.loads((tmp_path / "build.json").read_text())["inputs"]
    assert all(inputs[name] == "a" * 64 for name in expected)


def test_coverage_keeps_capped_and_empty_answers_separate():
    assert chat.completed(chat.parse_stream(_events(), 2)[1])
    assert not chat.completed(chat.parse_stream(_events(finish="length"), 2)[1])
    assert not chat.completed(chat.parse_stream(_events(content="   "), 2)[1])


def test_existing_output_is_never_reused(tmp_path):
    with pytest.raises(FileExistsError):
        chat.benchmark(8098, tmp_path, 1, False, 0)


@pytest.mark.parametrize("low", [False, True])
def test_everyday_keeps_reasoning_and_reports_coverage(monkeypatch, tmp_path, low):
    import io

    dummy = {"data": [{"id": chat.MODEL}]}
    monkeypatch.setattr(
        chat.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(dummy).encode())
    )

    def fake_chat(url, output, label, body):
        assert body["chat_template_kwargs"]["enable_thinking"] is True
        assert body.get("thinking_budget_tokens") == (512 if low else None)
        assert not body["cache_prompt"]
        msg, row = chat.parse_stream(
            _events(finish="length" if label.endswith("1") else "stop"), 1.25
        )
        return msg, row | {"cache_n": 0}

    monkeypatch.setattr(chat, "run_chat", fake_chat)
    result = chat.benchmark(8098, tmp_path / "fresh", 1, False, 0, everyday=True, low=low)
    assert result["summary"]["incomplete"]["requests"] == 1
    assert result["summary"]["answer"]["requests"] == len(chat.QUESTIONS) - 1
    assert result["reasoning_effort"] == ("low" if low else "default")


def test_low_is_separate_from_original_control(tmp_path):
    with pytest.raises(ValueError, match="everyday"):
        chat.benchmark(8098, tmp_path / "fresh", 1, False, 0, low=True)


def _measured_pass(folder, *, inherit=False, answer="b", ms=500):
    import hashlib

    folder.mkdir()
    rows = []
    for i, text in enumerate(chat.QUESTIONS, 1):
        body = chat.request_body([{"role": "user", "content": text}], 1, 1900, False)
        if not inherit:
            body["thinking_budget_tokens"] = 512
        label = f"r0-question{i}"
        request = json.dumps(body).encode()
        (folder / f"{label}.request.json").write_bytes(request)
        events = _events(content=answer, ms=ms)
        end = json.loads(events[-2][1])
        end["timings"].update(cache_n=0, prompt_n=40)
        events[-2] = (1.21, json.dumps(end))
        (folder / f"{label}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        _, row = chat.parse_stream(events, 1.25)
        row.update(label=label, request_sha256=hashlib.sha256(request).hexdigest())
        rows.append(row)
    summary = {
        "model": chat.MODEL,
        "rounds": 1,
        "tools": False,
        "reasoning_effort": "default" if inherit else "low",
        "results": rows,
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    return folder


def test_matched_comparison_checks_live_default_against_explicit_low(tmp_path):
    from scripts.qwen4_chat_compare import matched

    abba = [
        _measured_pass(tmp_path / name, ms=1000 if name[0] == "a" else 500)
        for name in ("a1", "b1", "b2", "a2")
    ]
    live = _measured_pass(tmp_path / "live", inherit=True)
    result = matched(*abba, live)
    assert result["decode_change_pct"] == 100
    assert result["candidate"]["at_least_60"] == 10
    assert result["live_default"]["summary"]["tokens"] == 205
    with pytest.raises(ValueError, match="independent"):
        matched(*abba[:3], abba[0])
    with pytest.raises(ValueError, match="Unmatched replay"):
        matched(*abba, _measured_pass(tmp_path / "drift", inherit=True, answer="changed"))
    with pytest.raises(ValueError, match="complete everyday"):
        matched(*abba, abba[0])


@pytest.mark.parametrize("tamper", ["stream", "budget", "coverage"])
def test_summary_requires_replayable_streams(tmp_path, tamper):
    from scripts.qwen4_chat_compare import checked_pass

    folder = _measured_pass(tmp_path / "pass")
    if tamper == "stream":
        path = folder / "r0-question2.jsonl"
        path.write_text(path.read_text().replace("reasoning_content", "ignored"))
    elif tamper == "budget":
        path = folder / "r0-question5.request.json"
        path.write_text(path.read_text().replace("512", "2048"))
    else:
        path = folder / "summary.json"
        data = json.loads(path.read_text())
        data["results"].pop()
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        checked_pass(folder)
