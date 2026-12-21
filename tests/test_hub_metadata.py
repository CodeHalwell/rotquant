"""Exercise the HTTP boundary without any network, credentials, or model weights."""

import io
import json

import pytest

from scripts import hub_metadata as hub

MODEL = "org/model"
SHA = "abc0" * 10
CONFIG = b'{"model_type":"llama","architectures":["LlamaForCausalLM"]}\n'


class Response(io.BytesIO):
    def __init__(self, body=b"", status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = headers

    def getheader(self, key, default=None):
        return self.headers.get(key, default)


def info(**fields):
    data = {
        "id": MODEL,
        "sha": SHA,
        "private": False,
        "gated": False,
        "siblings": [
            {"rfilename": path}
            for path in ("config.json", "model.safetensors", "shard/index.bin", "modeling.py")
        ],
        "config": json.loads(CONFIG),
        "pipeline_tag": "text-generation",
        "library_name": "transformers",
        "safetensors": {"total": 1000},
    }
    return Response(json.dumps({**data, **fields}).encode())


@pytest.fixture
def transport(monkeypatch):
    calls, replies = [], []

    class Connection:
        def __init__(self, host, timeout):
            assert host == "huggingface.co"
            assert 0 < timeout <= 10

        def request(self, method, path, headers):
            assert method == "GET"
            assert headers == {"Accept-Encoding": "identity"}
            calls.append(path)

        def getresponse(self):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        def close(self):
            pass

    monkeypatch.setenv("HF_TOKEN", "must-not-be-sent")
    monkeypatch.setenv("HF_ENDPOINT", "https://example.org")
    monkeypatch.setattr(hub, "HTTPSConnection", Connection)
    return calls, replies


@pytest.mark.parametrize(
    ("source", "model", "ref"),
    [
        ("  gpt2 ", "gpt2", None),
        ("org/model", MODEL, None),
        ("https://hf.co/org/model/", MODEL, None),
        ("https://huggingface.co/Org/Name-1.2_a?foo=bar#read", "Org/Name-1.2_a", None),
        ("https://hf.co/gpt2/tree/main", "gpt2", "main"),
        ("https://HF.co/org/model/tree/v1.0/subdir/", MODEL, "v1.0"),
        ("https://hf.co/org/model/tree/refs%2Fpr%2F5", MODEL, "refs/pr/5"),
        ("https://huggingface.co/org/model/raw/main/config.json", MODEL, "main"),
        ("https://hf.co/org/model/commit/" + SHA, MODEL, SHA),
        ("https://hf.co/org/model/resolve/" + SHA + "/file.gguf?download=true", MODEL, SHA),
    ],
)
def test_source(source, model, ref):
    assert hub.parse_source(source) == (model, ref)


@pytest.mark.parametrize(
    "source",
    [
        None,
        " ",
        "../model",
        "a/b/c",
        "a/b.git",
        "https://hf.co/",
        "https://hf.co/../x",
        "https://huggingface.co.example.org/org/model",
        "https://huggingface.co@example.org/org/model",
        "https://name:secret@hf.co/org/model",
        "https://hf.co:443/org/model",
        "https://[invalid/org/model",
        "http://huggingface.co/org/model",
        "file:///my/config.json",
        "https://hf.co/owner%2Fmodel",
        "https://hf.co/org/model%3Ftoken=secret",
        "https://hf.co/org/model/blob/main",
        "https://hf.co/org/model/tree/%2Fbad",
        "https://hf.co/org/model/tree/branch%2F..%2Fother",
        "https://hf.co/org/model/tree/main%0aheader",
        "https://hf.co/org/model/not-a-ref/main",
        "https://hf.co/api/models/org/model",
        "https://hf.co/datasets/example",
        "https://hf.co/spaces/a/b",
        "https://hf.co/org/model\\shadow",
        "https://hf.co/org/" + "A" * 96 + "B",
    ],
)
def test_rejects_before_connecting(source, transport):
    with pytest.raises(ValueError, match="Invalid Hugging Face") as err:
        hub.fetch_metadata(source)
    assert "secret" not in str(err.value)
    assert transport[0] == []


def test_weight_link_requests_only_info_and_pinned_raw_config(transport):
    calls, replies = transport
    replies.extend([info(), Response(CONFIG)])
    source = "https://hf.co/org/model/blob/refs%2Fpr%2F7/model.safetensors?token=secret#read"
    result = hub.fetch_metadata(source)
    assert calls == [
        "/api/models/org/model/revision/refs%2Fpr%2F7" + hub._QUERY,
        f"/org/model/raw/{SHA}/config.json",
    ]
    assert result == {
        "model": MODEL,
        "revision": SHA,
        "config": CONFIG,
        "files": ["config.json", "model.safetensors", "shard/index.bin", "modeling.py"],
        "gated": False,
        "pipeline_tag": "text-generation",
        "library": "transformers",
        "parameters": 1000,
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "gguf_architecture": None,
    }


def test_alias_redirect_canonicalises_the_id_but_never_forwards_redirect_query(transport):
    calls, replies = transport
    replies.extend(
        [
            Response(status=307, Location="/api/models/Org/Model/revision/main?token=secret"),
            info(),
            Response(CONFIG),
        ]
    )
    assert hub.fetch_metadata("https://hf.co/gpt2/tree/main")["model"] == MODEL
    assert calls == [
        "/api/models/gpt2/revision/main" + hub._QUERY,
        "/api/models/Org/Model/revision/main" + hub._QUERY,
        f"/org/model/raw/{SHA}/config.json",
    ]


@pytest.mark.parametrize(
    "url",
    [
        "https://host.invalid/api/models/model",
        "//host.invalid/api/models/model",
        "https://hf.co/org/model",
        "/org/model/resolve/main/model.gguf",
        "/api/models/org/model/revision/new",
        "/api/models/../model",
        "/api/models/org/model%2Fother",
    ],
)
def test_bad_redirects_never_followed(transport, url):
    calls, replies = transport
    replies.append(Response(status=307, Location=url))
    with pytest.raises(ValueError, match="redirect"):
        hub.fetch_metadata(MODEL)
    assert len(calls) == 1


def test_no_raw_config_redirects(transport):
    calls, replies = transport
    replies.extend([info(), Response(status=302, Location="/org/model/resolve/main/config.json")])
    with pytest.raises(ValueError, match="redirect"):
        hub.fetch_metadata(MODEL)
    assert len(calls) == 2


@pytest.mark.parametrize("code", [200, 401, 403, 404])
def test_gated_access_is_anonymous_and_never_retried(transport, code):
    calls, replies = transport
    replies.extend([info(gated="manual"), Response(CONFIG, code)])
    data = hub.fetch_metadata(MODEL)
    assert len(calls) == 2
    assert data["gated"] and data["model_type"] == "llama"
    assert data["config"] == (CONFIG if code == 200 else None)


def test_gguf_without_config_retains_only_safe_hints(transport):
    calls, replies = transport
    replies.append(
        info(
            siblings=[{"rfilename": "model.gguf"}],
            config={"model_type": "bad\ntext", "architectures": [True, 3, "A B", "Valid"]},
            gguf={"architecture": "qwen2"},
            pipeline_tag="unsafe\n",
            safetensors={"total": True},
        )
    )
    result = hub.fetch_metadata(MODEL)
    assert len(calls) == 1
    assert result["gguf_architecture"] == "qwen2"
    assert result["architectures"] == ["Valid"]
    assert all(result[k] is None for k in ("config", "model_type", "parameters", "pipeline_tag"))


@pytest.mark.parametrize(
    "response",
    [
        info(id="malicious/name"),
        info(sha="main"),
        info(sha="0" * 40),
        info(private=True),
        info(siblings=[{"rfilename": "../config.json"}]),
        Response(b"invalid"),
        Response(b"[]" * (2 << 20) + b"1"),
        Response(status=401),
        Response(status=429),
        Response(status=503),
        TimeoutError("secret error"),
    ],
)
def test_metadata_failures_stop_before_config(transport, response):
    calls, replies = transport
    replies.append(response)
    with pytest.raises(ValueError) as err:
        hub.fetch_metadata("https://hf.co/org/model/tree/" + SHA)
    assert len(calls) == 1
    assert "secret" not in str(err.value)


def test_oversized_config_rejected(transport):
    _, replies = transport
    replies.extend([info(), Response(b"x" * (1 << 20) + b"x")])
    with pytest.raises(ValueError, match="inspection limit"):
        hub.fetch_metadata(MODEL)
