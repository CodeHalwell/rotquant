"""Local Glimmer protocol, channel boundaries and per-request isolation without Metal."""

import http.client
import json
import subprocess
import threading
from types import SimpleNamespace

import pytest

from scripts import glimmer_server as api

TEXT = [{"role": "user", "content": "Hello"}]


def test_resolve_only_matching_checkpoint_and_respect_explicit_choice(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        api.locate(None, "expected", tmp_path)
    model = tmp_path / "runs/glimmer-test/model"
    model.mkdir(parents=True)
    (model / "model.rqmx").write_bytes(b"data")
    (model / "model.json").write_text(
        json.dumps({"format": "RQGLM3D", "sha256": "expected", "bytes": 4})
    )
    old = tmp_path / "runs/glimmer-old/model"
    old.mkdir(parents=True)
    (old / "model.json").write_bytes((model / "model.json").read_bytes())
    assert api.locate(None, "expected", tmp_path) == model.resolve()
    with pytest.raises(ValueError, match="Choose a Glimmer"):
        api.locate(tmp_path / "missing", "expected", tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        api.locate(model, "wrong", tmp_path)
    (model / "model.rqmx").write_bytes(b"short")
    with pytest.raises(ValueError, match="does not match"):
        api.locate(model, "expected", tmp_path)
    (model / "model.json").write_text("[]")
    with pytest.raises(ValueError, match="does not match"):
        api.locate(model, "expected", tmp_path)


def test_incompatible_tokenizer_fails_before_metal_or_readiness(tmp_path, monkeypatch):
    (tmp_path / "final.json").write_text('{"sha256":"expected"}')
    monkeypatch.setattr(api, "locate", lambda *args: tmp_path)
    monkeypatch.setattr(api.bench, "memory_ok", lambda folder: None)
    monkeypatch.setattr(api.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(api.chat.gl.fetch, "TOK", tmp_path)
    package = tmp_path / "gguf"
    package.mkdir()
    (package / "__init__.py").touch()
    monkeypatch.setattr(api.chat.gl.hub, "GGUF_PACKAGE", tmp_path)
    monkeypatch.setattr(api.chat.mix, "Reader", lambda folder: SimpleNamespace(header=b"test"))
    monkeypatch.setattr(api.chat, "vocabulary", lambda header: (["hello"], "template"))

    def incompatible(*args):
        raise subprocess.CalledProcessError(1, "llama-tokenize")

    monkeypatch.setattr(api.chat, "prompt", incompatible)
    with pytest.raises(RuntimeError, match="inkling2"):
        api.Runtime(tmp_path, 2048, tmp_path)


def test_replay_uses_fixture_date_without_affecting_normal_chats(monkeypatch):
    from transformers.utils import chat_template_utils

    reader = SimpleNamespace(header=b"metadata", index={"bytes": 8})
    vocab = [""] * 202048
    dates = []

    def render(**kwargs):
        dates.append(kwargs.get("current_date", "template default"))
        return ["prompt"], None

    monkeypatch.setattr(chat_template_utils, "render_jinja_template", render)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: b"[200000,200022]")
    monkeypatch.setenv("ROTQUANT_GLIMMER_REPLAY_DATE", "2026-12-20")
    api.chat.prompt(reader, "Hello", vocab, "template")
    monkeypatch.delenv("ROTQUANT_GLIMMER_REPLAY_DATE")
    api.chat.prompt(reader, "Hello", vocab, "template")
    assert dates == ["2026-12-20", "template default"]


def test_verified_stream_splits_glimmer_headers_and_multibyte_text():
    vocab = [
        "Ġto",
        "=self",
        "<|message|>",
        "notes",
        "<|eom|>",
        "<|start|>",
        "assistant",
        "=user",
        "Ã",
        "©",
        "<|eot|>",
        "=unknown",
        "ignored",
    ]
    events = []
    parser = api.Channels(vocab, events.append)
    ids = [0, 1, 2, 3, 4, 5, 6, 0, 11, 2, 12, 4, 5, 6, 0, 7, 2, 8, 9, 10]
    for token in ids:
        parser.feed([token])
    result = parser.finish()
    assert result == {"role": "assistant", "reasoning_content": "notes", "content": "é"}
    assert events == [{"reasoning_content": "notes"}, {"content": "é"}]
    assert api.chat.reply(vocab, ids) == result["content"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"messages": [{"role": "assistant", "content": "A"}]},
        {"messages": TEXT + TEXT},
        {"messages": TEXT, "max_tokens": True},
        {"messages": TEXT, "stream": "false"},
        {"messages": TEXT, "model": "another"},
        {"messages": TEXT, "temperature": 0.5},
        {"messages": TEXT, "tools": []},
        {"messages": TEXT, "max_completion_tokens": 0},
        {"messages": [{"role": "user", "content": [{"type": "image"}]}]},
    ],
)
def test_invalid_request_never_reaches_the_model(body):
    with pytest.raises(api.InvalidRequest):
        api.validate(body)


def test_visible_history_only_and_context_clamp(monkeypatch):
    history = [
        {"role": "system", "content": "Be brief."},
        *TEXT,
        {"role": "assistant", "content": "Hi", "reasoning_content": "private"},
    ]
    messages, limit = api.validate({"messages": history + TEXT, "max_completion_tokens": 512})
    runtime = object.__new__(api.Runtime)
    runtime.context = 2048
    runtime.folder = runtime.reader = runtime.template = runtime.draft = runtime.profile = (
        runtime.bridge
    ) = None
    runtime.session = SimpleNamespace(lookup=SimpleNamespace(hot={0: 1}))
    runtime.vocab = ["Ġto", "=user", "<|message|>", "Reply", "<|eot|>"]
    monkeypatch.setattr(api.bench, "memory_ok", lambda folder: None)

    def prompt(*args, history):
        assert (
            history[-1] == {"role": "assistant", "content": "Hi"} and history[0]["role"] == "system"
        )
        return [42] * 2043

    monkeypatch.setattr(api.chat, "prompt", prompt)

    def generate(session, ids, n, vocab, **kwargs):
        assert not session.lookup.hot
        assert n == 5 and kwargs["kv_bits"] == 8 and kwargs["speculate"] == 4 and kwargs["batch"]
        kwargs["on_tokens"]([0, 1, 2, 3, 4])
        return {"answer": "Reply"}

    monkeypatch.setattr(api.chat, "generate", generate)
    msg, _ = runtime.complete(messages, limit, lambda _: None)
    assert msg["content"] == "Reply"
    runtime.context = 2043
    with pytest.raises(api.InvalidRequest, match="shorter"):
        runtime.complete(messages, limit, lambda _: None)


class Stub:
    context = 2048

    def complete(self, messages, limit, send):
        if limit == 1:
            raise api.InvalidRequest("too long")
        send({"reasoning_content": "step"})
        if limit == 2:
            raise RuntimeError("do not send details")
        send({"content": "ok"})
        return {"role": "assistant", "content": "ok", "reasoning_content": "step"}, {
            "prompt_tokens": 3,
            "generated_tokens": 2,
            "stop": "eos",
            "tokens_per_second": 25.0,
            "rounds": [{"seconds": 1.0}, {"seconds": 0.04}],
            "kv_bits": 8,
            "kv_bytes": 123,
            "draft_sha256": "test",
            "hidden_layers": [52],
            "output_sha256": "reply",
        }


@pytest.fixture
def endpoint():
    with api.Server(0, Stub()) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()

        def call(route="/v1/chat/completions", body=None):
            with_connection = http.client.HTTPConnection(*server.server_address, timeout=4)
            try:
                with_connection.request(
                    "GET" if body is None else "POST",
                    route,
                    None if body is None else json.dumps(body),
                    headers={"Content-Type": "application/json"},
                )
                response = with_connection.getresponse()
                return response.status, response.read()
            finally:
                with_connection.close()

        try:
            yield server, call
        finally:
            server.shutdown()
            worker.join(2)


def test_studio_readiness_stream_and_reuse(endpoint):
    server, call = endpoint
    request = {"messages": TEXT, "stream": True, "stream_options": {"include_usage": True}}
    with server.busy:
        assert json.loads(call("/health")[1]) == {"status": "ok"}
        assert json.loads(call("/v1/models")[1])["data"][0]["id"] == api.MODEL_ID
        assert call(body=request)[0] == 429
    assert call(body=dict(request, max_tokens=1))[0] == 400
    status, raw = call(body=request)
    assert status == 200 and raw.endswith(b"data: [DONE]\n\n")
    rows = [json.loads(x[6:]) for x in raw.splitlines() if x.startswith(b"data: {")]
    assert rows[1]["choices"][0]["delta"] == {"reasoning_content": "step"}
    assert rows[2]["choices"][0]["delta"] == {"content": "ok"}
    final = rows[-1]
    assert final["usage"]["total_tokens"] == 5 and final["timings"]["predicted_ms"] == 40
    assert final["rotquant"]["kv_bits"] == 8 and final["rotquant"]["hidden_layers"] == [52]
    status, raw = call(body=dict(request, stream=False))
    assert status == 200 and json.loads(raw)["choices"][0]["message"]["content"] == "ok"


def test_stream_failure_is_not_reported_as_a_completed_answer(endpoint):
    _, call = endpoint
    _, data = call(body={"messages": TEXT, "stream": True, "max_tokens": 2})
    assert b'"error"' in data and b"[DONE]" not in data and b"do not send details" not in data
    assert call(body={"messages": TEXT})[0] == 200
