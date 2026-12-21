"""Colab controller, persistent reservations and worker protocol. No remote runtime."""

import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from rotquant import cli, colab, colab_worker
from rotquant.eval import holdouts

DEV = "a" * 64
DOC = "b" * 64
WINDOW = "c" * 64


class LocalTransport:
    """Replace only CLI transfer and kernel RPC. The controller owns real files and SQLite."""

    def __init__(self, root):
        self.root = root
        self.calls = []
        self.replies = []
        self.queue = []
        self.fail = None
        self.recipe = root / "recipe.json"
        self.recipe.write_text(
            json.dumps(
                {
                    "format": "rotquant-recipe-v1",
                    "model": "./local",
                    "holdout_ledger": "./original/holdouts.sqlite3",
                }
            )
        )
        model = root / "local"
        model.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (model / name).write_bytes(b"{}")
        self.dev = root / "dev.txt"
        self.dev.write_text("calibration text\n\nselection text")
        self.archive()

    def archive(self, status="complete", raw=b'{"status":"development_only","qualified":false}'):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as bundle:
            bundle.writestr("result.json", raw)
            bundle.writestr("run.log", "worker")
            bundle.writestr("results/development.json", json.dumps([DEV]))
        self.payload = out.getvalue()
        self.terminal = {
            "state": status,
            "bytes": len(self.payload),
            "sha256": hashlib.sha256(self.payload).hexdigest(),
        }

    def submit(self, owned=False, **kwargs):
        target = {"new_gpu": "T4"} if owned else {"session": "user-session"}
        return colab.submit(
            self.recipe,
            output_root=self.root,
            upload_model=True,
            data=self.dev,
            **{**target, **kwargs},
        )

    def call(self, op, flag, session, *args, **kwargs):
        self.calls.append((op, session))
        assert flag == "-s"
        if self.fail == op:
            raise RuntimeError(f"{op} unavailable")
        if op == "upload":
            assert Path(args[0]).is_file()
            self.sha = colab.digest(Path(args[0]))
        elif op == "download":
            Path(args[1]).write_bytes(self.payload)
        else:
            assert op in ("new", "stop")

    def execute(self, receipt, action, **kwargs):
        assert self.sha == receipt["sha256"]
        if action == "start":
            self.argv = kwargs["argv"]
            return {"state": "submitted"}
        if action == "reply":
            self.replies.append(kwargs)
            return {"state": "acknowledged"}
        assert action == "status"
        value = self.queue.pop(0) if self.queue else self.terminal
        if isinstance(value, Exception):
            raise value
        return value.copy()


@pytest.fixture
def remote(tmp_path, monkeypatch):
    remote = LocalTransport(tmp_path.resolve())
    monkeypatch.setattr(colab, "_call", remote.call)
    monkeypatch.setattr(colab, "_exec", remote.execute)
    return remote


def test_colab_inspection_reaches_studio_without_reading_worker_paths(remote, monkeypatch, capsys):
    import torch

    from rotquant import sdk

    # Emulate the runtime boundary with the actual plan-only bundle and worker CLI.
    runtime = remote.root / "runtime"
    runtime.mkdir()

    def transfer(op, flag, session, *args, **kwargs):
        if op == "upload":
            with zipfile.ZipFile(args[0]) as bundle:
                bundle.extract("recipe.json", runtime)
                bundle.extract("model/config.json", runtime)
        return remote.call(op, flag, session, *args, **kwargs)

    monkeypatch.setattr(colab, "_call", transfer)
    receipt = remote.submit(plan_only=True)
    assert remote.argv == ["recipe", "recipe.json", "--plan-only"]
    monkeypatch.chdir(runtime)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "simulated")
    plan = {
        "architecture": "ExampleForCausalLM",
        "budget_conflicts": [],
        "per_bit": {"4": {"tensor_bytes": 1234, "tensor_cache_workspace_bytes": None}},
        "minimum_serving_bytes": None,
    }

    def preflight(model, **opts):
        assert Path(model) == runtime / "model"
        assert opts["plan_only"] and opts["settings"].target_device == "cuda"
        # Deliberately leave no plan/report.json on disk.
        return {"status": "planned", "plan": plan}

    monkeypatch.setattr(sdk.auto, "compress", preflight)
    job = {"argv": remote.argv, "confirm": False, "weights": False}
    assert colab_worker.study(job) == 0
    Path("result.json").write_text(capsys.readouterr().out)
    remote.terminal = colab_worker.package(job, 0)
    remote.payload = Path("output.zip").read_bytes()
    assert colab.main(["resume", receipt["receipt"], "--once"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "planned" and not result["qualified"]
    assert result["plan"] == plan
    assert result["colab"]["job_id"] == receipt["job_id"]


@pytest.mark.parametrize("owned", [True, False])
def test_detached_job_polls_collects_and_reopens_offline(remote, owned):
    r = remote.submit(owned, tiers=("RQ1", "RQ4"), rounds=2)
    assert r["owned"] is owned and r["state"] == "submitted"
    assert remote.argv == ["study", "recipe.json", "--tiers", "RQ1,RQ4", "--rounds", "2"]
    path = Path(r["receipt"])
    raw = path.read_bytes()
    assert json.loads(raw) == r
    remote.queue = [{"state": "preparing"}, {"state": "running", "log": "token=private"}]
    assert colab.resume(path, once=True)["state"] == "preparing"
    assert "private" not in colab.status(path)["log"]
    result = colab.resume(path, once=True)
    assert not result["qualified"] and result["colab"]["job_id"] == r["job_id"]
    assert result["colab"]["session"] == r["session"]
    expected = ["new", "upload", "download", "stop"] if owned else ["upload", "download"]
    assert remote.calls == [(op, r["session"]) for op in expected]
    remote.queue = [RuntimeError("offline")]
    assert colab.resume(path, once=True)["status"] == "development_only"
    assert path.read_bytes() == raw and len(remote.calls) == len(expected)
    reused = holdouts.claim_holdout(
        r["ledger"], development=[], confirmation=[DEV], run_id="fresh-run", skip_reused=True
    )
    assert not reused["fresh"] and reused["previous_runs"] == [r["job_id"]]


@pytest.mark.parametrize("owned", [True, False])
def test_failed_upload_releases_only_a_new_session(remote, owned):
    remote.fail = "upload"
    with pytest.raises(RuntimeError, match="upload"):
        remote.submit(owned)
    assert [op for op, _ in remote.calls] == (["new", "upload", "stop"] if owned else ["upload"])
    assert not list(remote.root.glob("rq-*/receipt.json"))


def test_owned_release_retry_uses_verified_local_archive(remote):
    path = remote.submit(True)["receipt"]
    remote.fail = "stop"
    with pytest.raises(RuntimeError, match="stop"):
        colab.resume(path, once=True)
    remote.fail = None
    colab.resume(path, once=True)
    colab.resume(path, once=True)
    assert [op for op, _ in remote.calls] == ["new", "upload", "download", "stop", "stop"]


def test_bounded_retries_and_once(remote):
    path = remote.submit()["receipt"]
    remote.queue = [RuntimeError("offline") for _ in range(5)]
    with pytest.raises(RuntimeError, match="offline"):
        colab.resume(path, once=True)
    assert len(remote.queue) == 4
    with pytest.raises(RuntimeError, match="offline"):
        colab.resume(path, interval=0)
    assert remote.queue == []
    remote.queue = [subprocess.TimeoutExpired("exec", 180), {"state": "running"}]
    assert colab.resume(path, interval=0)["status"] == "development_only"


@pytest.mark.parametrize(
    "changes",
    [
        {"session": None},
        {"session": "../other"},
        {"session": "cli", "new_gpu": "T4"},
        {"session": None, "new_gpu": "unknown"},
        {"tiers": ()},
        {"tiers": ("RQ8", "RQ8")},
        {"tiers": ("RQ7",)},
        {"rounds": 0},
        {"rounds": 33},
        {"rounds": True},
        {"weights": "false"},
        {"confirm": True},
        {"confirm": True, "plan_only": True},
    ],
)
def test_reject_invalid_submission_before_remote_calls(remote, changes):
    with pytest.raises(ValueError):
        remote.submit(**changes)
    assert not remote.calls


@pytest.mark.parametrize(
    "change",
    [{"volume_model": n} for n in ("", ".", "..", "/tmp", "../model", "name/path", "x" * 97, True)]
    + [{"upload_model": True}, {"model": "org/repo"}, {"volume": None}, {"data": None}],
)
def test_bad_model_selection_is_rejected_before_colab(remote, change):
    kwargs = {
        "session": "existing",
        "volume": colab.DRIVE,
        "volume_model": "demo",
        "data": remote.dev,
    }
    with pytest.raises(ValueError):
        colab.submit(remote.recipe, **{**kwargs, **change})
    assert not remote.calls


def test_volume_model_cli_plan_reaches_worker_and_validates_result(remote, monkeypatch, capsys):
    original = remote.execute

    def execute(receipt, action, **kwargs):
        if action == "storage":
            return {"mounted": True, "volume": kwargs["volume"]}
        if action == "start":
            assert kwargs["volume_model"] == receipt["volume_model"] == "dense_2"
            assert "--plan-only" in kwargs["argv"]
        return original(receipt, action, **kwargs)

    monkeypatch.setattr(colab, "_exec", execute)
    args = [
        "run",
        str(remote.recipe),
        "--session",
        "existing",
        "--volume",
        colab.DRIVE,
        "--volume-model",
        "dense_2",
        "--output-root",
        str(remote.root),
        "--plan-only",
        "--detach",
    ]
    assert colab.main(args) == 0
    r = json.loads(capsys.readouterr().out)
    assert colab._receipt(r["receipt"])["volume_model"] == "dense_2"
    out = io.BytesIO(remote.payload)
    with zipfile.ZipFile(out, "a") as z:
        z.writestr(
            "results/staged-model.json",
            json.dumps({"format": "rotquant-staged-model-v1", "volume_model": "wrong-source"}),
        )
    remote.payload = out.getvalue()
    remote.terminal.update(
        bytes=len(remote.payload), sha256=hashlib.sha256(remote.payload).hexdigest()
    )
    with pytest.raises(ValueError, match="mounted model"):
        colab.resume(r["receipt"])


@pytest.mark.parametrize(
    "changes",
    [
        {"format": "other"},
        {"job_id": "rq-0000000000000000"},
        {"session": "--stop"},
        {"sha256": None},
        {"receipt": "/elsewhere"},
        {"owned": True},
        {"confirm": 0},
        {"ledger": "relative.sqlite3"},
        {"weights": None},
    ],
)
def test_malformed_or_relocated_receipts_fail_before_poll(remote, changes):
    r = remote.submit()
    path = Path(r["receipt"])
    path.write_text(json.dumps({**r, **changes}))
    with pytest.raises(ValueError):
        colab.status(path)


@pytest.mark.parametrize("fault", ["payload", "length", "result", "unverified", "local", "marker"])
def test_tampering_never_returns_stale_results(remote, fault):
    path = Path(remote.submit()["receipt"])
    dest = path.parent / "output"
    if fault == "payload":
        remote.payload = b"x" + remote.payload[1:]
    elif fault == "length":
        remote.terminal["bytes"] += 1
    elif fault == "result":
        remote.archive(raw=b"[]")
    elif fault == "unverified":
        dest.mkdir()
        (dest / "result.json").write_text('{"qualified":true}')
    else:
        colab.resume(path, once=True)
        if fault == "local":
            (dest / "result.json").write_text('{"qualified":true}')
        else:
            marker = path.parent / "collected.json"
            marker.write_text(json.dumps({**json.loads(marker.read_bytes()), "session": "other"}))
    with pytest.raises((ValueError, RuntimeError)):
        colab.resume(path, once=True)
    if fault in ("payload", "length", "result"):
        assert not dest.exists() and not (path.parent / "collected.json").exists()


def test_failed_worker_preserves_diagnostics_and_releases_owned_runtime(remote):
    remote.archive("failed", b"")
    path = Path(remote.submit(True)["receipt"])
    with pytest.raises(RuntimeError, match="worker failed"):
        colab.resume(path, once=True)
    assert (path.parent / "output/run.log").read_text() == "worker"
    assert remote.calls[-1][0] == "stop"


def test_holdout_reply_retry_is_idempotent_only_for_the_reserved_run(remote):
    holdout = remote.root / "holdout.txt"
    holdout.write_text("unseen text")
    receipt = remote.submit(confirm=True, holdout_data=holdout)
    assert "--confirm" in remote.argv

    def request(suffix, **updates):
        claim = {
            "run": f"/content/{receipt['job_id']}/results/{suffix}",
            "development": [DEV],
            "confirmation": [DOC, WINDOW],
            "skip": True,
            **updates,
        }
        key = hashlib.sha256(json.dumps(claim, sort_keys=True).encode()).hexdigest()
        return {"state": "reserving", "key": key, "claim": claim}

    remote.queue = [request("first"), request("first"), request("other")]
    for _ in range(3):
        status = colab.status(receipt["receipt"])
        assert status["state"] == "reserving" and "claim" not in status
    assert remote.replies[0] == remote.replies[1] and remote.replies[0]["overlaps"] == {}
    assert set(remote.replies[2]["overlaps"]) == {DOC, WINDOW}
    for bad in (
        request("x", run="/other/run"),
        request("x", confirmation=["invalid"]),
        {**request("x"), "key": "0" * 64},
    ):
        with pytest.raises(ValueError):
            colab._claim(receipt, bad)
    with pytest.raises(ValueError):
        colab._claim({**receipt, "confirm": False}, request("x"))
    assert len(remote.replies) == 3


def test_worker_uses_controller_for_aliases_and_resets_context(tmp_path, monkeypatch):
    import torch

    monkeypatch.chdir(tmp_path)
    Path("results").mkdir()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "simulated")

    def acknowledge(_):
        state = json.loads(Path("status.json").read_bytes())
        assert state["state"] == "reserving"
        key = state["key"]
        claim = json.loads(Path(key + ".claim").read_bytes())
        assert claim["development"] == [DEV]
        if not claim["confirmation"]:
            colab_worker.write(key + ".reply", {"overlaps": {}})
            return
        assert set(claim["confirmation"]) == {DOC, WINDOW}
        colab_worker.write(key + ".reply", {"overlaps": {WINDOW: "previous"}})

    monkeypatch.setattr(colab_worker.time, "sleep", acknowledge)

    def study(args):
        holdouts.record_development("unused.sqlite3", development=[DEV], run_id="run")
        assert len(list(Path(".").glob("*.reply"))) >= 1
        verdict = holdouts.claim_holdout(
            "unused.sqlite3",
            development=[DEV],
            confirmation=[DOC],
            windows=[WINDOW],
            run_id="run",
            skip_reused=True,
        )
        assert not verdict["fresh"] and verdict["previous_runs"] == ["previous"]
        return 2

    monkeypatch.setattr(cli, "main", study)
    assert colab_worker.study({"argv": ["study"], "confirm": True}) == 2
    assert holdouts.ledger_controller.get() is None
    assert json.loads(Path("status.json").read_bytes()) == {"state": "running"}
    assert not Path("unused.sqlite3").exists()
    with pytest.raises(ValueError, match="Unexpected confirmation"):
        colab_worker.study({"argv": ["study"], "confirm": False})
    assert holdouts.ledger_controller.get() is None


@pytest.mark.parametrize("code,weights", [(0, False), (2, True), (1, False)])
def test_worker_archives_and_terminal_status(tmp_path, monkeypatch, code, weights):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(colab_worker.sys, "argv", ["worker"])
    Path("results").mkdir()
    Path("run.log").write_text("worker")
    Path("results/report.json").write_text("{}")
    Path("results/weights.safetensors").write_bytes(b"weights")
    Path("results/link.json").symlink_to(Path("run.log").resolve())
    colab_worker.write("job.json", {"weights": weights})

    def launch(job):
        assert json.loads(Path("status.json").read_bytes())["state"] == "preparing"
        if code == 1:
            raise RuntimeError("startup failed")
        colab_worker.write(
            "result.json", {"status": "development_only" if code == 0 else "incomplete"}
        )
        return code

    monkeypatch.setattr(colab_worker, "launch", launch)
    assert colab_worker.worker() == code
    state = json.loads(Path("status.json").read_bytes())
    assert state["state"] == ("failed" if code == 1 else "complete")
    assert state["sha256"] == colab.digest(Path("output.zip"))
    assert state["bytes"] == Path("output.zip").stat().st_size
    with zipfile.ZipFile("output.zip") as bundle:
        assert "results/report.json" in bundle.namelist()
        assert ("results/weights.safetensors" in bundle.namelist()) == weights
        assert "results/link.json" not in bundle.namelist()


def test_development_reservation_precedes_detached_worker_measurements(remote):
    r = remote.submit()
    assert Path(r["ledger"]) == remote.root / "original/holdouts.sqlite3"
    run = f"/content/{r['job_id']}/results/first"
    claim = {"run": run, "development": [DEV], "confirmation": [], "skip": False}
    key = hashlib.sha256(json.dumps(claim, sort_keys=True).encode()).hexdigest()
    remote.queue = [{"state": "reserving", "claim": claim, "key": key}] * 2
    for _ in range(2):
        colab.status(r["receipt"])
    assert remote.replies == [{"key": key, "overlaps": {}}] * 2
    verdict = holdouts.claim_holdout(
        r["ledger"], development=[], confirmation=[DEV], run_id="another", skip_reused=True
    )
    assert not verdict["fresh"] and verdict["previous_runs"] == [run]
    assert remote.calls == [("upload", r["session"])]


def test_ledger_override_and_shared_cache_default(remote):
    explicit = remote.root / "custom.sqlite"
    assert Path(remote.submit(holdout_ledger=explicit)["ledger"]) == explicit
    remote.recipe.write_text(
        json.dumps(
            {"format": "rotquant-recipe-v1", "model": "./local", "cache_dir": "./shared-cache"}
        )
    )
    assert Path(remote.submit()["ledger"]) == remote.root / "shared-cache/holdouts.sqlite3"


def test_interrupted_collection_reopens_verified_directory_before_stop(remote, monkeypatch):
    path = Path(remote.submit(True)["receipt"])
    original = Path.rename

    def interrupted(src, dst):
        if src.name == "collecting.json":
            raise InterruptedError
        return original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupted)
        with pytest.raises(InterruptedError):
            colab.resume(path, once=True)
    assert (path.parent / "output/result.json").exists()
    assert colab.resume(path, once=True)["status"] == "development_only"
    assert [op for op, _ in remote.calls] == ["new", "upload", "download", "stop"]
    assert json.loads((path.parent / "collected.json").read_bytes())["finalized"]


@pytest.mark.parametrize(
    "volume",
    [
        "",
        "relative/path",
        "/content",
        "/mnt/a",
        "/content/drive/../job",
        "/tmp/volume/output",
        "/mnt/a/\n",
    ],
)
def test_bad_volume_never_submits(remote, volume):
    with pytest.raises(ValueError):
        remote.submit(volume=volume)
    assert not remote.calls


def test_no_volume_without_explicit_existing_mount(remote, monkeypatch):
    def unavailable(receipt, action, **kwargs):
        assert action == "storage"
        return {"volume": kwargs["volume"], "mounted": False}

    monkeypatch.setattr(colab, "_exec", unavailable)
    with pytest.raises(ValueError, match="existing"):
        remote.submit(True, volume=colab.DRIVE)
    with pytest.raises(ValueError, match="Mount"):
        remote.submit(volume=colab.DRIVE)
    assert not remote.calls


def test_only_explicit_interactive_mount_rechecks_success(monkeypatch):
    replies = iter([False, False, True, True])
    calls = []

    def probe(receipt, action, **kwargs):
        assert receipt["session"] == "my-session" and action == "storage"
        return {"volume": colab.DRIVE, "mounted": next(replies), "drive_mount_busy": False}

    monkeypatch.setattr(colab, "_exec", probe)
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: calls.append(argv))
    monkeypatch.setattr(colab.sys.stdin, "isatty", lambda: True)
    with pytest.raises(ValueError, match="interactive"):
        colab.storage("my-session", mount_drive=True)
    assert not calls
    for _ in range(2):
        assert colab.storage("my-session", mount_drive=True, interactive=True)["mounted"]
    assert calls == [[*colab.CLI, "drivemount", "-s", "my-session", "/content/drive"]]


def test_mounted_archive_authenticates_after_original_vm_disappears(remote, monkeypatch):
    import time

    from rotquant import colab_storage as volumes
    from rotquant import colab_transfer as chunks
    from rotquant.colab_persistence import mounted_job

    # Two disjoint filesystems and a persistent folder stand in for the two kernels.
    stage = remote.root / "runtime"
    drive = remote.root / "volume"
    new = remote.root / "replacement"
    new.mkdir()

    def resolve(volume, job, *, create=False):
        assert volume == colab.DRIVE
        path = drive / job
        if create:
            path.mkdir(parents=True)
        return path

    monkeypatch.setattr(volumes, "volume_path", resolve)

    def probe(volume):
        return {"volume": volume, "mounted": True, "local_free_bytes": 1 << 30}

    def execute(receipt, action, **opts):
        name = receipt["job_id"]
        values = {**opts, "sha256": receipt["sha256"]}
        if action in ("storage", "archive"):
            return mounted_job(action, name, values, resolve, probe)
        if action == "start":
            assert opts["volume"] == colab.DRIVE
            return {"state": "submitted"}
        assert receipt["session"] == "replacement"
        assert action in ("pull_parts", "clean_parts")
        return chunks.remote_transfer(action, name, values, new, archive_root=drive / name)

    transfers = []

    def transport(op, flag, session, src, dst, **kwargs):
        assert flag == "-s"
        transfers.append((op, session))
        if op == "upload":
            with zipfile.ZipFile(src) as bundle:
                assert len(bundle.read(".volume-key")) == 32
                bundle.extractall(stage / Path(dst).stem)
        elif op == "download":
            Path(dst).write_bytes((new / Path(src).name).read_bytes())
        else:
            pytest.fail(op)

    monkeypatch.setattr(colab, "_exec", execute)
    monkeypatch.setattr(colab, "_call", transport)
    r = remote.submit(volume=colab.DRIVE)
    path = Path(r["receipt"])
    raw = path.read_bytes()
    root = stage / r["job_id"]
    mounted = volumes.MountedRun(root, r)
    progress = mounted.folder / "progress.json"
    beat = json.loads(progress.read_bytes())
    beat["metrics"] = {"trials": 3, "tier": "RQ1", "log": "private", "bytes": -1, "tokens": True}
    progress.write_text(json.dumps({**beat, "timestamp": time.time() - 600}))
    status = colab.status(path, restore_session="replacement")
    assert status["state"] == "snapshot" and status["stale"]
    assert status["metrics"] == {"trials": 3, "tier": "RQ1"}
    assert status["free_bytes"] == beat["free_bytes"]
    with pytest.raises(RuntimeError, match="No verified"):
        colab.resume(path, restore_session="replacement", interval=0)
    (root / "output.zip").write_bytes(remote.payload)
    mounted.finish(
        {**remote.terminal, "exit_code": 0}, (root / ".volume-key").read_bytes(), colab.digest
    )
    assert not (mounted.folder / ".volume-key").exists()
    saved = mounted.folder / "status.json"
    signed = saved.read_bytes()
    saved.write_text(json.dumps({**json.loads(signed), "bytes": 1}))
    with pytest.raises(ValueError, match="signature"):
        colab.resume(path, restore_session="replacement")
    assert transfers == [("upload", "user-session")]
    saved.write_bytes(signed)
    result = colab.resume(path, restore_session="replacement")
    assert result["colab"]["restored_from"] == "replacement" and result["colab"]["volume_synced"]
    assert result["colab"]["session"] == "user-session"
    assert colab.resume(path) == result and path.read_bytes() == raw
    assert transfers == [("upload", "user-session"), ("download", "replacement")]
    output = path.parent / "output"
    output.rename(path.parent / "prior-output")
    with pytest.raises(ValueError, match="Missing"):
        colab.resume(path)
    assert colab.resume(path, restore_session="replacement") == result
    assert transfers.count(("download", "replacement")) == 2
    (output / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        colab.resume(path, restore_session="replacement")
    assert transfers.count(("download", "replacement")) == 2


def test_volume_confirmations_require_the_original_reservations(tmp_path):
    ledger = tmp_path / "ledger.db"
    r = {"job_id": "rq-test", "volume": colab.DRIVE, "ledger": ledger, "confirm": True}
    output = tmp_path / "restored"
    path = output / "results/study-1/confirm-RQ1"
    path.mkdir(parents=True)
    splits = {
        "test": {"documents": [DOC], "windows": [WINDOW]},
        "long_test": {"documents": [DEV], "windows": [DEV]},
    }
    (path / "report.json").write_text(
        json.dumps({"holdout": {"fresh": True}, "dataset": {"splits": splits}})
    )
    with pytest.raises(ValueError, match="original holdout ledger"):
        colab._verify_confirmations(r, output)
    assert not ledger.exists()
    holdouts.record_development(ledger, development=[], run_id="another")
    with pytest.raises(ValueError, match="reservation"):
        colab._verify_confirmations(r, output)
    holdouts.claim_holdout(
        ledger,
        development=[],
        confirmation=[DOC, DEV],
        windows=[WINDOW, DEV],
        run_id="/content/rq-test/results/study-1/confirm-RQ1",
    )
    colab._verify_confirmations(r, output)
