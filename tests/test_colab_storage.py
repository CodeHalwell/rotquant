"""Worker-side Colab storage fixtures. No mount, GPU, network or subprocess is used."""

import builtins
import hashlib
import hmac
import io
import json
import os
import zipfile
from pathlib import Path
from types import FunctionType, SimpleNamespace

import pytest

from rotquant import colab_storage as storage
from rotquant import colab_worker as worker
from rotquant.colab_persistence import archived_status, mounted_job

JOB = "rq-0123456789abcdef"
INPUT = "ab" * 32
KEY = b"private!" * 4
DRIVE = "/content/drive/MyDrive/rotquant"


@pytest.fixture
def mounts(tmp_path, monkeypatch):
    """Execute the controller's standalone resolver, redirecting only its root paths."""
    paths = {tmp_path / "content/drive", tmp_path / "mnt/data"}
    for path in paths:
        path.mkdir(parents=True)
    (tmp_path / "content/drive/MyDrive").mkdir()
    (tmp_path / "content/drive/Shareddrives/Research team").mkdir(parents=True)
    (tmp_path / "content/temporary").mkdir()

    def substitute(name, *args, **kwargs):
        if name == "pathlib":
            return SimpleNamespace(Path=lambda value: tmp_path / value.lstrip("/"))
        return builtins.__import__(name, *args, **kwargs)

    env = {
        "__builtins__": {**vars(builtins), "__import__": substitute},
        "open": lambda name: io.StringIO(),
    }
    resolver = FunctionType(storage.volume_path.__code__, env)
    resolver.__kwdefaults__ = storage.volume_path.__kwdefaults__
    monkeypatch.setattr(os.path, "ismount", lambda path: path in paths)
    monkeypatch.setattr(storage, "volume_path", resolver)
    return paths


@pytest.mark.parametrize(
    "volume",
    [DRIVE, "/content/drive/Shareddrives/Research team/runs", "/mnt/data/archive/rotquant"],
)
def test_check_is_read_only_and_creation_exclusive(mounts, tmp_path, volume):
    target = storage.volume_path(volume, JOB)
    assert target == tmp_path / volume[1:] / JOB
    assert not target.parent.exists()
    assert storage.volume_path(volume, JOB, create=True) == target
    (target / "existing").write_text("preserve")
    with pytest.raises(FileExistsError):
        storage.volume_path(volume, JOB, create=True)
    assert (target / "existing").read_text() == "preserve"
    assert storage.volume_path(volume, JOB) == target


@pytest.mark.parametrize(
    "job_id", [None, 1, "rq-012", JOB.upper(), JOB + "/", JOB + "\n", "../" + JOB]
)
def test_reject_bad_job_id(mounts, job_id):
    with pytest.raises(ValueError, match="job ID"):
        storage.volume_path(DRIVE, job_id, create=True)


@pytest.mark.parametrize(
    "volume",
    [
        None,
        "",
        "/content",
        "/content/drive",
        "/mnt/data",
        "/content/temporary/new",
        "/content/drive/MyDrive",
        "/content/drive/Missing/folder",
        "/content/drive/Shareddrives/Research team",
        "/content/drive/Shareddrives/absent/folder",
        "/tmp/data/a",
        "//mnt/data/a",
        "mnt/data/a",
        "/mnt/data/../a",
        "/mnt/data/a/./b",
        "/mnt/data/a//b",
        "/mnt/data/a\\b",
        "/mnt/data/a\nb",
        "/mnt/data/end ",
    ],
)
def test_reject_root_unmounted_or_ambiguous_path(mounts, volume):
    with pytest.raises(ValueError):
        storage.volume_path(volume, JOB, create=True)


@pytest.mark.parametrize("leaf", ["alias", "alias/sub", "alias/" + JOB])
@pytest.mark.parametrize("dangling", [True, False])
def test_reject_symlink_at_any_level(mounts, tmp_path, leaf, dangling):
    path = tmp_path / "mnt/data" / leaf
    path.parent.mkdir(exist_ok=True)
    dest = tmp_path / "outside"
    if not dangling:
        dest.mkdir()
    path.symlink_to(dest, target_is_directory=True)
    folder = "/mnt/data/alias/sub" if leaf.endswith("/sub") else "/mnt/data/alias"
    with pytest.raises(ValueError, match="symlink"):
        storage.volume_path(folder, JOB, create=True)
    assert not dest.exists() or not list(dest.iterdir())


@pytest.fixture
def run(mounts, tmp_path, monkeypatch):
    root = tmp_path / "scratch" / JOB
    root.mkdir(parents=True)
    monkeypatch.chdir(root)
    monkeypatch.setattr(worker.sys, "argv", ["colab_worker.py"])
    job = {"volume": DRIVE, "sha256": INPUT, "weights": True, "confirm": False, "argv": ["private"]}
    worker.write("job.json", job)
    Path(".volume-key").write_bytes(KEY)
    Path("run.log").write_text("worker")
    Path("results").mkdir()
    Path("results/weights.safetensors").write_bytes(b"tiny fixture")
    folder = storage.volume_path(DRIVE, JOB)

    def launch(_):
        worker.set_status("running")
        worker.write(
            "result.json",
            {
                "prompt": "private prompt",
                "trials": [
                    {"tier": "RQ1", "increase": 0.1, "tokens": 20, "bytes": 10, "recipe": "private"}
                ],
                "confirmations": [],
            },
        )
        return 0

    monkeypatch.setattr(worker, "launch", launch)
    return folder


def read(path):
    return json.loads(Path(path).read_bytes())


@pytest.mark.parametrize("code", [0, 1])
def test_verified_signed_archive_is_published_last(run, monkeypatch, code):
    if code:
        monkeypatch.setattr(worker, "launch", lambda _: code)
    order = []
    rename = Path.replace

    def record(src, dst):
        if dst.parent == run:
            order.append(dst.name)
        return rename(src, dst)

    monkeypatch.setattr(Path, "replace", record)
    assert worker.worker() == code
    assert order == [
        "job.json",
        "progress.json",
        "progress.json",
        "output.zip",
        "progress.json",
        "status.json",
    ]
    assert set(run.iterdir()) == {run / name for name in order}
    assert read(run / "job.json") == {
        "job_id": JOB,
        "sha256": INPUT,
        "weights": True,
        "confirm": False,
    }
    progress = read(run / "progress.json")
    assert progress["timestamp"] > 0 and progress["free_bytes"] >= 0
    assert "private" not in json.dumps(progress)
    assert progress["state"] == progress["status"] == ("failed" if code else "complete")
    if not code:
        assert progress["metrics"] == {
            "tier": "RQ1",
            "trials": 1,
            "increase": 0.1,
            "tokens": 20,
            "bytes": 10,
            "confirmations": 0,
        }
    assert Path("output.zip").read_bytes() == (run / "output.zip").read_bytes()
    with zipfile.ZipFile(run / "output.zip") as archive:
        assert set(archive.namelist()) == {"run.log", "results/weights.safetensors"} | (
            set() if code else {"result.json"}
        )
    local = read("status.json")
    marker = read(run / "status.json")
    signature = marker.pop("signature")
    payload = json.dumps(marker, sort_keys=True, separators=(",", ":")).encode()
    assert signature == hmac.new(KEY, payload, hashlib.sha256).hexdigest()
    assert marker["input_sha256"] == INPUT and marker["job_id"] == JOB
    assert marker["sha256"] == worker.digest(run / "output.zip")
    assert marker["bytes"] == (run / "output.zip").stat().st_size
    assert local["volume_synced"] is True
    assert KEY not in (run / "output.zip").read_bytes()
    receipt = {"job_id": JOB, "sha256": INPUT, "receipt": str(Path.cwd() / "receipt.json")}
    response = mounted_job("archive", JOB, read("job.json"), storage.volume_path, None)
    assert archived_status(receipt, response) == local
    response["marker"]["bytes"] += 1
    with pytest.raises(ValueError, match="signature"):
        archived_status(receipt, response)


@pytest.mark.parametrize("bad", [None, b"invalid"])
def test_missing_key_stops_before_launch(run, monkeypatch, bad):
    if bad is None:
        Path(".volume-key").unlink()
    else:
        Path(".volume-key").write_bytes(bad)
    monkeypatch.setattr(worker, "launch", lambda _: pytest.fail("unsigned run started"))
    assert worker.worker() == 1
    assert read("status.json")["state"] == "failed"
    assert not run.exists()


@pytest.mark.parametrize(
    "failure", ["offline", "disconnected", "corruption", "symlink", "duplicate"]
)
def test_failed_sync_preserves_collectible_local_archive(run, mounts, monkeypatch, failure):
    launch = worker.launch
    if failure == "offline":
        mounts.clear()
    if failure == "duplicate":
        run.mkdir(parents=True)
        (run / "job.json").write_text("keep")
    if failure == "corruption":
        monkeypatch.setattr(
            storage.shutil,
            "copyfileobj",
            lambda src, dst, length: dst.write(b"x" * len(src.read())),
        )

    def disconnect(job):
        assert read("status.json") == {"state": "preparing"}
        if failure == "disconnected":
            mounts.clear()
        if failure == "symlink":
            (run / "output.zip").symlink_to(Path.cwd() / "run.log")
        return launch(job)

    monkeypatch.setattr(worker, "launch", disconnect)
    assert worker.worker() == 0
    state = read("status.json")
    assert state["state"] == "complete" and state["volume_synced"] is False
    assert state["volume_error"] and "private" not in state["volume_error"]
    assert state["sha256"] == worker.digest(Path("output.zip"))
    assert not (run / "status.json").exists()
    assert Path("run.log").read_text() == "worker"
    if failure == "duplicate":
        assert (run / "job.json").read_text() == "keep"
    if failure == "corruption":
        assert {p.name for p in run.iterdir()} == {"progress.json", "job.json"}


def test_inflight_measurements_are_filtered(run):
    mounted = storage.MountedRun(Path.cwd(), read("job.json"))
    root = Path("results/study-abc")
    root.mkdir()
    trial = {
        "tier": "private",
        "tokens": 512,
        "increase": "private",
        "bytes": None,
        "text": "secret",
    }
    worker.write(root / "study.json", {"trials": [trial]})
    mounted.progress("reserving")
    value = read(run / "progress.json")
    assert value["state"] == "reserving" and value["metrics"] == {"trials": 1, "tokens": 512}
    assert not (run / "status.json").exists()
