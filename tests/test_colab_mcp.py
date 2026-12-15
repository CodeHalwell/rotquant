"""No Colab access. Exercise the argv boundary and optional MCP stdio protocol."""

import asyncio
import io
import json
import subprocess
import sys
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from rotquant import colab_mcp as mcp

JOB = "rq-0123456789abcdef"
RECIPE = {"format": "rotquant-recipe-v1", "model": "org/base", "revision": "a" * 40}
CORPUS = [
    {"text": "Public text", "split": s, "id": "ignored"} for s in ["calibration", "selection"]
]


@pytest.fixture
def server(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "base.json").write_text(json.dumps(RECIPE))
    (root / "dev.jsonl").write_text("\n".join(map(json.dumps, CORPUS)))
    monkeypatch.setattr(mcp, "_cli", lambda *_: pytest.fail("Unexpected Colab call"))
    return mcp.ColabTools(root, "session-a")


@pytest.mark.parametrize(
    "key,value",
    [
        ("recipe", "../base.json"),
        ("recipe", ".secret.json"),
        ("recipe", "/etc/config.json"),
        ("data", "../holdout.jsonl"),
        ("model", "org/../escape"),
        ("model", "./local"),
        ("model", "--upload-model"),
        ("model", "org/model;echo"),
        ("rounds", 33),
        ("rounds", True),
        ("tiers", ["RQ1", "RQ1"]),
        ("tiers", ["RQ7"]),
        ("tiers", []),
    ],
)
def test_reject_bad_inputs(server, key, value):
    with pytest.raises(ValueError):
        server.start(**{"recipe": "base.json", key: value})


@pytest.mark.parametrize(
    "fields",
    [
        {"model": "../model"},
        {"revision": "../dev"},
        {"cache_dir": "../cache"},
        {"holdout_data": "hidden.jsonl"},
        {"holdout_ledger": "ledger.db"},
        {"data": "./corpus.jsonl"},
        {"settings": {"prior_checkpoint": "../hidden"}},
        {"settings": {"reuse_text": "/private"}},
        {"settings": {"agent": "./agent"}},
        {"settings": {"bits": ["../secret"]}},
    ],
)
def test_no_embedded_paths_even_with_overrides(server, fields):
    (server.root / "base.json").write_text(json.dumps({**RECIPE, **fields}))
    with pytest.raises(ValueError):
        server.start("base.json", model="org/new", data="dev.jsonl")


@pytest.mark.parametrize(
    "fields",
    [
        {"split": "test"},
        {"split": "long_test"},
        {"text": "Authorization: example"},
        {"text": "hf_" + "x" * 25},
        {"answer": "hidden"},
        {"split": None},
    ],
)
def test_reject_other_splits_and_credentials(server, fields):
    with (server.root / "dev.jsonl").open("a") as stream:
        print("\n" + json.dumps({"split": "selection", "text": "no", **fields}), file=stream)
    with pytest.raises(ValueError):
        server.start("base.json", data="dev.jsonl")


def test_no_links_or_foreign_jobs(server):
    root = server.root
    (root / "alias.json").symlink_to("base.json")
    (root / "linked.jsonl").hardlink_to(root / "dev.jsonl")
    (root / "alias").symlink_to(root)
    with pytest.raises(ValueError):
        mcp.ColabTools(root / "alias", "session")
    with pytest.raises(ValueError):
        server.start("alias.json")
    with pytest.raises(ValueError):
        server.start("base.json", data="linked.jsonl")
    for path in ("../receipt.json", JOB, "--session"):
        with pytest.raises(ValueError):
            server.status(path)
    (server.output / "holdouts.sqlite3").symlink_to(root / "dev.jsonl")
    with pytest.raises(ValueError):
        server.start("base.json")


def fake_backend(server, monkeypatch, *, plan=False):
    calls = []
    receipt = server.output / JOB / "receipt.json"
    info = {
        "format": "rotquant-colab-v1",
        "job_id": JOB,
        "session": server.session,
        "receipt": str(receipt),
        "ledger": str(server.output / "holdouts.sqlite3"),
        "owned": False,
        "confirm": False,
        "weights": False,
        "state": "submitted",
        "sha256": "a" * 64,
    }

    def call(*args):
        calls.append(args)
        if args[0] == "run":
            assert "--detach" in args and "--confirm" not in args
            assert args[args.index("--session") + 1] == server.session
            assert args[args.index("--output-root") + 1] == server.output
            assert args[args.index("--holdout-ledger") + 1] == server.output / "holdouts.sqlite3"
            actual = json.loads(args[1].read_bytes())
            if plan:
                assert "--plan-only" in args and "--data" not in args
                assert actual == RECIPE
            else:
                assert args[args.index("--model") + 1] == "org/new"
                assert actual == {"format": RECIPE["format"], "model": "org/new"}
                assert args[args.index("--tiers") + 1] == "RQ1,RQ4"
                assert args[args.index("--rounds") + 1] == "2"
                assert "ignored" not in args[args.index("--data") + 1].read_text()
            receipt.parent.mkdir()
            receipt.write_text(json.dumps(info))
            return info
        assert args[1] == receipt
        if args[0] == "status" or len(calls) == 3:
            return {**info, "state": "running", "log": "secret"}
        assert args == ("resume", receipt, "--once")
        return {
            "colab": {**info, "state": "complete"},
            "status": "development_only",
            "trials": [{"tier": "RQ1", "bytes": 45000, "increase": 0.018, "token": "secret"}],
            "log": "secret",
        }

    monkeypatch.setattr(mcp, "_cli", call)
    return receipt, calls


def test_scoped_job_and_recovery(server, monkeypatch):
    receipt, calls = fake_backend(server, monkeypatch)
    assert server.start("base.json", "org/new", "dev.jsonl", ["RQ1", "RQ4"], 2)["job_id"] == JOB
    assert not calls[0][1].exists()
    assert server.status(JOB) == {"session": "session-a", "job_id": JOB, "state": "running"}
    assert server.resume(JOB)["state"] == "running"
    reopened = mcp.ColabTools(server.root, server.session)
    summary = reopened.collect(JOB)
    assert "secret" not in json.dumps(summary)
    assert summary["trials"] == [{"tier": "RQ1", "bytes": 45000, "increase": 0.018}]
    assert summary["state"] == "complete"
    with pytest.raises(ValueError):
        mcp.ColabTools(server.root, "session-b").resume(JOB)
    receipt.write_text(receipt.read_text() + " ")
    with pytest.raises(ValueError):
        server.status(JOB)
    assert len(calls) == 4


def test_plan_and_session_mismatch(server, monkeypatch):
    fake_backend(server, monkeypatch, plan=True)
    assert server.start("base.json", plan_only=True)["state"] == "submitted"
    monkeypatch.setattr(mcp, "_cli", lambda *_: {"session": "other", "job_id": JOB})
    with pytest.raises(ValueError, match="identity"):
        server.collect(JOB)


def test_no_subprocess_credentials_or_error_output(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "private")

    def run(args, **kwargs):
        assert args == [sys.executable, "-m", "rotquant.colab", "status", "job"]
        assert "HF_TOKEN" not in kwargs["env"] and not kwargs.get("shell")
        assert kwargs["stdin"] == kwargs["stderr"] == subprocess.DEVNULL
        return subprocess.CompletedProcess(args, 1, stdout=b"private")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError) as err:
        mcp._cli("status", "job")
    assert "private" not in str(err.value)


def test_real_controller_and_archive_with_simulated_transport(server, monkeypatch):
    pytest.importorskip("huggingface_hub")
    from rotquant import colab

    archive = server.root / "result.zip"
    with zipfile.ZipFile(archive, "x") as z:
        z.writestr("result.json", json.dumps({"status": "planned", "minimum_tensor_bytes": 262144}))
    states = iter(["preparing", "complete"])

    def execute(receipt, action, **kwargs):
        if action == "start":
            assert kwargs["argv"] == ["recipe", "recipe.json", "--plan-only"]
            assert not kwargs["confirm"] and not kwargs["weights"]
            return {"state": "submitted"}
        assert action == "status"
        return {
            "state": next(states),
            "sha256": colab.digest(archive),
            "bytes": archive.stat().st_size,
        }

    def transfer(op, flag, session, src, dst, **kwargs):
        assert flag == "-s" and session == server.session
        if op == "upload":
            with zipfile.ZipFile(src) as z:
                manifest = json.loads(z.read("recipe.json"))
                assert manifest["revision"] == RECIPE["revision"]
                assert all(not name.startswith(("model/", "data/")) for name in z.namelist())
        else:
            assert op == "download"
            Path(dst).write_bytes(archive.read_bytes())

    def run(*args):
        with redirect_stdout(io.StringIO()) as stdout:
            assert colab.main(list(map(str, args))) == 0
        return json.loads(stdout.getvalue())

    monkeypatch.setattr(colab, "_exec", execute)
    monkeypatch.setattr(colab, "_call", transfer)
    monkeypatch.setattr(mcp, "_cli", run)
    job = server.start("base.json", plan_only=True)["job_id"]
    assert server.status(job)["state"] == "preparing"
    assert server.resume(job)["status"] == "planned"
    result = server.collect(job)
    assert result["minimum_tensor_bytes"] == 262144
    assert (server.root / result["result_dir"] / "result.json").is_file()


def test_official_sdk_stdio_tool_listing(tmp_path):
    if not hasattr(pytest.importorskip("mcp.server"), "MCPServer"):
        pytest.skip("optional MCP v2 SDK")
    from mcp import Client, StdioServerParameters

    async def check():
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "rotquant.colab_mcp",
                "--root",
                str(Path(tmp_path).resolve()),
                "--session",
                "test",
            ],
        )
        async with Client(params) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools) == {"colab_start", "colab_resume", "colab_collect", "colab_status"}
            assert "session" not in tools["colab_start"].input_schema["properties"]
            rejected = await client.call_tool("colab_start", {"recipe": "../escape.json"})
            assert rejected.is_error

    asyncio.run(check())
