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
VOLUME = "/content/drive/Shareddrives/Study Group/rotquant"
SNAPSHOT = "Qwen3.5-4B_v1"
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


@pytest.mark.parametrize(
    "volume",
    [
        "/content",
        "/content/local",
        "/mnt/data/../escape",
        "/etc/test/path",
        "--mount-drive",
        "/mnt/output/hf_" + "x" * 30,
    ],
)
def test_operator_volume_is_a_remote_folder_only(server, volume):
    with pytest.raises(ValueError):
        mcp.ColabTools(server.root, server.session, volume)


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "../other",
        "org/other",
        "/mnt/data",
        "--model",
        "name name",
        "a" * 97,
        "hf_" + "x" * 25,
        "name\n",
        True,
    ],
)
def test_volume_model_rejects_paths_and_invalid_names(server, name):
    with pytest.raises(ValueError, match="model"):
        mcp.ColabTools(server.root, server.session, VOLUME, name)


def test_volume_model_requires_operator_volume(server):
    with pytest.raises(ValueError, match="volume"):
        mcp.ColabTools(server.root, server.session, volume_model=SNAPSHOT)
    with pytest.raises(SystemExit) as exc:
        mcp.main(
            ["--root", str(server.root), "--session", server.session, "--volume-model", SNAPSHOT]
        )
    assert exc.value.code == 2


def test_volume_model_preserves_input_scope_and_requires_explicit_data(server):
    tools = mcp.ColabTools(server.root, server.session, VOLUME, SNAPSHOT)
    with pytest.raises(TypeError):
        tools.start("base.json", volume_model="another")
    with pytest.raises(ValueError, match="override"):
        tools.start("base.json", model="org/another", plan_only=True)
    with pytest.raises(ValueError, match="development"):
        tools.start("base.json")
    with pytest.raises(ValueError):
        tools.start("base.json", data="../dev.jsonl")
    (server.root / "bad.jsonl").write_text(json.dumps({"text": "private", "split": "test"}))
    with pytest.raises(ValueError):
        tools.start("base.json", data="bad.jsonl")
    for edits in (
        {"model": "../other"},
        {"volume_model": "override"},
        {"revision": "latest"},
        {"data": "dev.jsonl"},
        {"settings": {"reuse_text": "/private"}},
    ):
        (server.root / "bad.json").write_text(json.dumps({**RECIPE, **edits}))
        with pytest.raises(ValueError):
            tools.start("bad.json", plan_only=True)


def test_storage_only_returns_projected_capacity(server, monkeypatch):
    tools = mcp.ColabTools(server.root, server.session, VOLUME)

    def probe(*args):
        assert args == ("storage", "--session", server.session, "--volume", VOLUME)
        return {
            "session": server.session,
            "volume": VOLUME,
            "mounted": True,
            "device": "NVIDIA A100-SXM4-40GB",
            "free_bytes": 0,
            "total_bytes": 100,
            "local_free_bytes": 10,
            "local_total_bytes": 50,
            "gpu_free_bytes": 123,
            "gpu_total_bytes": 200,
            "drive_mount_busy": True,
            "log": "secret",
            "message": "secret",
            "credentials": "secret",
        }

    monkeypatch.setattr(mcp, "_cli", probe)
    assert tools.storage() == {
        "session": server.session,
        "mounted": True,
        "device": "NVIDIA A100-SXM4-40GB",
        "free_bytes": 0,
        "total_bytes": 100,
        "local_free_bytes": 10,
        "local_total_bytes": 50,
        "gpu_free_bytes": 123,
        "gpu_total_bytes": 200,
    }
    for method in (tools.start, tools.storage):
        with pytest.raises(TypeError):
            method(volume="/mnt/other/data")
        with pytest.raises(TypeError):
            method(mount_drive=True)


def test_storage_hides_untrusted_and_unavailable_fields(server, monkeypatch):
    def probe(*args):
        assert args == ("storage", "--session", server.session)
        return {
            "session": server.session,
            "volume": None,
            "mounted": False,
            "device": "Tesla T4\nsecret",
            "free_bytes": 1,
            "total_bytes": 10,
            "local_free_bytes": False,
            "local_total_bytes": 10,
            "gpu_free_bytes": 10,
            "gpu_total_bytes": 1,
            "log": "secret",
        }

    monkeypatch.setattr(mcp, "_cli", probe)
    report = server.storage()
    assert report.pop("session") == server.session and report.pop("mounted") is False
    assert all(item is None for item in report.values())


@pytest.mark.parametrize(
    "fields", [{"session": "other"}, {"volume": VOLUME}, {"mounted": True}, {"mounted": "yes"}]
)
def test_storage_rejects_unexpected_identity(server, monkeypatch, fields):
    monkeypatch.setattr(
        mcp, "_cli", lambda *_: {"session": server.session, "mounted": False, **fields}
    )
    with pytest.raises(ValueError, match="identity"):
        server.storage()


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
    if server.volume:
        info["volume"] = server.volume
    if server.volume_model:
        info["volume_model"] = server.volume_model

    def call(*args):
        calls.append(args)
        if args[0] == "run":
            assert "--detach" in args and "--confirm" not in args
            assert "--interactive" not in args and "--mount-drive" not in args
            if server.volume:
                assert args[args.index("--volume") + 1] == server.volume
            else:
                assert "--volume" not in args
            assert args[args.index("--session") + 1] == server.session
            assert args[args.index("--output-root") + 1] == server.output
            assert args[args.index("--holdout-ledger") + 1] == server.output / "holdouts.sqlite3"
            actual = json.loads(args[1].read_bytes())
            if server.volume_model:
                assert args[args.index("--volume-model") + 1] == server.volume_model
                assert (
                    "--offline" in args and "--model" not in args and "--upload-model" not in args
                )
                assert actual == {"format": RECIPE["format"], "model": RECIPE["model"]}
            else:
                assert "--volume-model" not in args and "--offline" not in args
                assert args[args.index("--model") + 1] == actual["model"]
                assert actual == (
                    RECIPE if plan else {"format": RECIPE["format"], "model": "org/new"}
                )
            if plan:
                assert "--plan-only" in args and "--data" not in args
            else:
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
            "trials": [
                {
                    "tier": "RQ1",
                    "bytes": 45000,
                    "increase": 0.018,
                    "token": "secret",
                    "repetition": {
                        "passed": False,
                        "repetition_rate": 0.5,
                        "reference_repetition_rate": 0.0,
                        "completion_rate": 2,
                        "duplicate_block_rate": "secret",
                        "new_capped_copies": ["secret"],
                        "rows": ["secret"],
                    },
                }
            ],
            "log": "secret",
        }

    monkeypatch.setattr(mcp, "_cli", call)
    return receipt, calls


@pytest.mark.parametrize("plan", [True, False])
def test_volume_model_pinned_for_every_submission_and_restart(server, monkeypatch, plan):
    tools = mcp.ColabTools(server.root, server.session, VOLUME, SNAPSHOT)
    receipt, calls = fake_backend(tools, monkeypatch, plan=plan)
    result = tools.start(
        "base.json",
        plan_only=plan,
        data=None if plan else "dev.jsonl",
        tiers=["RQ1", "RQ4"],
        rounds=2,
    )
    assert result["job_id"] == JOB and SNAPSHOT not in json.dumps(result)
    assert json.loads(receipt.read_bytes())["volume_model"] == SNAPSHOT
    assert json.loads((server.root / "base.json").read_bytes()) == RECIPE
    for name in (None, "Other"):
        with pytest.raises(ValueError, match="receipt"):
            mcp.ColabTools(server.root, server.session, VOLUME, name).status(JOB)
    assert len(calls) == 1
    restarted = mcp.ColabTools(server.root, server.session, VOLUME, SNAPSHOT)
    assert restarted.status(JOB)["state"] == "running"


def test_missing_volume_model_pin_rejected_before_registration(server, monkeypatch):
    tools = mcp.ColabTools(server.root, server.session, VOLUME, SNAPSHOT)
    receipt, _ = fake_backend(tools, monkeypatch, plan=True)
    original = mcp._cli

    def changed(*args):
        result = original(*args)
        receipt.write_text(json.dumps({k: v for k, v in result.items() if k != "volume_model"}))
        return result

    monkeypatch.setattr(mcp, "_cli", changed)
    with pytest.raises(ValueError, match="receipt"):
        tools.start("base.json", plan_only=True)
    assert not (tools.output / f".issued-{JOB}").exists()


def test_receipts_bound_to_pinned_volume_across_restarts(server, monkeypatch):
    tools = mcp.ColabTools(server.root, server.session, VOLUME)
    receipt, calls = fake_backend(tools, monkeypatch, plan=True)
    tools.start("base.json", plan_only=True)
    with pytest.raises(ValueError, match="receipt"):
        server.status(JOB)
    with pytest.raises(ValueError, match="receipt"):
        mcp.ColabTools(server.root, server.session, "/mnt/other/data").collect(JOB)
    assert len(calls) == 1
    reopened = mcp.ColabTools(server.root, server.session, VOLUME)
    info = json.loads(receipt.read_bytes())
    for state in ("reserving", "syncing"):
        monkeypatch.setattr(
            mcp, "_cli", lambda *_, state=state: {**info, "state": state, "log": "secret"}
        )
        assert reopened.status(JOB) == {"job_id": JOB, "session": server.session, "state": state}
    assert VOLUME not in json.dumps(reopened.resume(JOB))


def test_unexpected_volume_refused_before_receipt_is_registered(server, monkeypatch):
    receipt, _ = fake_backend(server, monkeypatch, plan=True)
    original = mcp._cli

    def changed(*args):
        result = original(*args)
        receipt.write_text(json.dumps({**result, "volume": VOLUME}))
        return result

    monkeypatch.setattr(mcp, "_cli", changed)
    with pytest.raises(ValueError, match="receipt"):
        server.start("base.json", plan_only=True)
    assert not (server.output / f".issued-{JOB}").exists()


def test_scoped_job_and_recovery(server, monkeypatch):
    receipt, calls = fake_backend(server, monkeypatch)
    assert server.start("base.json", "org/new", "dev.jsonl", ["RQ1", "RQ4"], 2)["job_id"] == JOB
    assert not calls[0][1].exists()
    assert server.status(JOB) == {"session": "session-a", "job_id": JOB, "state": "running"}
    assert server.resume(JOB)["state"] == "running"
    reopened = mcp.ColabTools(server.root, server.session)
    summary = reopened.collect(JOB)
    assert "secret" not in json.dumps(summary)
    assert summary["trials"] == [
        {
            "tier": "RQ1",
            "bytes": 45000,
            "increase": 0.018,
            "repetition": {
                "passed": False,
                "repetition_rate": 0.5,
                "reference_repetition_rate": 0.0,
                "new_capped_copy_count": 1,
            },
        }
    ]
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


@pytest.mark.parametrize(
    "volume,model,plan",
    [(None, None, True), (VOLUME, None, True), (VOLUME, SNAPSHOT, True), (VOLUME, SNAPSHOT, False)],
)
def test_real_controller_and_archive_with_simulated_transport(
    server, monkeypatch, volume, model, plan
):
    pytest.importorskip("huggingface_hub")
    from rotquant import colab

    server = mcp.ColabTools(server.root, server.session, volume, model)
    status = "planned" if plan else "development_only"
    archive = server.root / "result.zip"
    with zipfile.ZipFile(archive, "x") as z:
        z.writestr("result.json", json.dumps({"status": status, "minimum_tensor_bytes": 262144}))
        if model:
            z.writestr(
                "results/staged-model.json",
                json.dumps(
                    {
                        "format": "rotquant-staged-model-v1",
                        "volume_model": model,
                    }
                ),
            )
    states = iter(["preparing", "complete"])

    def execute(receipt, action, **kwargs):
        if action == "storage":
            assert kwargs == {"volume": volume}
            assert receipt["session"] == server.session
            return {"volume": volume, "mounted": volume is not None, "device": "Tesla T4"}
        if action == "start":
            if plan:
                assert kwargs["argv"] == ["recipe", "recipe.json", "--plan-only"]
            else:
                assert kwargs["argv"] == ["study", "recipe.json", "--tiers", "RQ4", "--rounds", "3"]
            assert kwargs.get("volume") == receipt.get("volume") == volume
            assert kwargs.get("volume_model") == receipt.get("volume_model") == model
            assert not kwargs["confirm"] and not kwargs["weights"]
            return {"state": "submitted"}
        assert action == "status"
        return {
            "state": next(states),
            "sha256": colab.digest(archive),
            "bytes": archive.stat().st_size,
            "volume_synced": volume is not None,
        }

    def transfer(op, flag, session, src, dst, **kwargs):
        assert flag == "-s" and session == server.session
        if op == "upload":
            with zipfile.ZipFile(src) as z:
                manifest = json.loads(z.read("recipe.json"))
                if model:
                    assert manifest["model"] == "./model" and manifest["offline"] is True
                    assert "revision" not in manifest
                    assert json.loads(z.read("volume-model.json")) == {
                        "name": model,
                        "plan_only": plan,
                    }
                else:
                    assert manifest["revision"] == RECIPE["revision"]
                    assert "volume-model.json" not in z.namelist()
                assert not any(name.startswith("model/") for name in z.namelist())
                assert any(name.startswith("data/") for name in z.namelist()) is not plan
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
    storage = server.storage()
    assert storage["mounted"] is (volume is not None)
    assert storage["device"] == "Tesla T4" and "volume" not in storage
    job = server.start("base.json", plan_only=plan, data=None if plan else "dev.jsonl")["job_id"]
    assert server.status(job)["state"] == "preparing"
    assert server.resume(job)["status"] == status
    result = server.collect(job)
    if volume:
        assert result["volume_synced"] is True
        assert volume not in json.dumps(result)
        assert SNAPSHOT not in json.dumps(result)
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
                "--volume",
                VOLUME,
                "--volume-model",
                SNAPSHOT,
            ],
        )
        async with Client(params) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools) == {
                "colab_start",
                "colab_resume",
                "colab_collect",
                "colab_status",
                "colab_storage",
            }
            assert tools["colab_storage"].annotations.read_only_hint is True
            assert not tools["colab_storage"].input_schema.get("properties")
            for tool in tools.values():
                assert not set(tool.input_schema.get("properties", {})) & {
                    "session",
                    "volume",
                    "volume_model",
                    "mount_drive",
                    "interactive",
                    "restore_session",
                }
            rejected = await client.call_tool("colab_start", {"recipe": "../escape.json"})
            assert rejected.is_error
            override = await client.call_tool(
                "colab_start", {"recipe": "valid.json", "model": "org/different", "plan_only": True}
            )
            assert override.is_error

    asyncio.run(check())
