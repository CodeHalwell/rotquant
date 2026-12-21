"""Run the actual controller-generated kernel code offline, including archive pulls."""

import builtins
import inspect
import io
import json
import os
import re
import shutil
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

from rotquant import colab, colab_storage, colab_transfer

JOB = "rq-0123456789abcdef"
WEIGHTS = bytes(range(256)) * 8


class Replacement:
    """Only the mounted storage survives. The new VM has no /content/<job>."""

    def __init__(self, root):
        self.root = root
        self.mounts = {root / "mnt/research", root / "content/drive"}
        for path in self.mounts:
            path.mkdir(parents=True)
        (root / "content/drive/MyDrive").mkdir()
        self.downloads = []

    def path(self, value):
        path = Path(value)
        if path.is_relative_to(self.root):
            return path  # Path(archive_root) already refers to the redirected volume.
        assert path.parts[:2] in (("/", "content"), ("/", "mnt"))
        return self.root / path.relative_to("/")

    def execute(self, code, namespace):
        # _exec ships exec(source, {}). Scope the virtual filesystem to that
        # fresh namespace, keeping the controller's own files and imports real.
        def substitute(name, *args, **kwargs):
            if name == "pathlib":
                return SimpleNamespace(Path=self.path)
            return builtins.__import__(name, *args, **kwargs)

        def mountinfo(name):
            assert name == "/proc/self/mountinfo"
            return io.StringIO()

        namespace.update(__builtins__={**vars(builtins), "__import__": substitute}, open=mountinfo)
        exec(code, namespace)  # noqa: S102

    def call(self, action, flag, session, *args, **kwargs):
        assert (flag, session) == ("-s", "replacement")
        if action == "exec":
            assert args[:-1] == ("--timeout", "180", "-f")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exec(Path(args[-1]).read_text(), {"exec": self.execute})  # noqa: S102
            return stdout.getvalue()
        assert action == "download"
        src, dest = args
        assert re.fullmatch(rf"/content/{JOB}-[a-f0-9]{{16}}\.[0-7]\.bin", src)
        self.downloads.append(src)
        shutil.copyfile(self.path(src), dest)


def publish(tmp_path, monkeypatch, volume):
    vm = Replacement(tmp_path / "runtime")
    monkeypatch.setattr(os.path, "ismount", lambda path: path in vm.mounts)
    monkeypatch.setattr(colab, "_call", vm.call)
    local = tmp_path / "desktop" / JOB
    local.mkdir(parents=True)
    path = local / "receipt.json"
    receipt = {
        "format": colab.FORMAT,
        "job_id": JOB,
        "sha256": "ab" * 32,
        "session": "original",
        "receipt": str(path.resolve()),
        "ledger": str(tmp_path / "ledger.sqlite3"),
        "volume": volume,
        "owned": False,
        "confirm": False,
        "weights": True,
    }
    colab.write(path, receipt)
    key = b"k" * 32
    (local / ".volume-key").write_bytes(key)
    worker = tmp_path / "original" / JOB
    worker.mkdir(parents=True)
    archive = worker / "output.zip"
    with zipfile.ZipFile(archive, "x") as bundle:
        bundle.writestr("result.json", '{"status":"development_only"}')
        bundle.writestr("results/model.safetensors", WEIGHTS)
    detail = {
        "state": "complete",
        "exit_code": 0,
        "bytes": archive.stat().st_size,
        "sha256": colab.digest(archive),
    }
    with monkeypatch.context() as patch:
        namespace = {}
        vm.execute(inspect.getsource(colab_storage.volume_path), namespace)
        patch.setattr(colab_storage, "volume_path", namespace["volume_path"])
        mounted = colab_storage.MountedRun(worker, receipt)
        mounted.finish(detail, key, colab.digest)
    # Leave no original runtime archive for an accidental fallback.
    archive.unlink()
    return vm, path, mounted.folder / "output.zip"


@pytest.mark.parametrize(
    "volume,chunk", [(colab.DRIVE, 1 << 20), ("/mnt/research/Team's run", 128)]
)
def test_restore_via_injected_archive_and_chunk_handlers(
    tmp_path, monkeypatch, capsys, volume, chunk
):
    vm, path, archive = publish(tmp_path, monkeypatch, volume)
    monkeypatch.setattr(colab_transfer, "CHUNK", chunk)
    original = path.read_bytes()
    expected = colab.digest(archive)
    assert colab.main(["resume", str(path), "--restore-session", "replacement", "--once"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "development_only"
    info = result["colab"]
    assert info["session"] == "original" and info["restored_from"] == "replacement"
    assert info["volume_synced"] and info["finalized"] and info["sha256"] == expected
    output = path.parent / "output"
    assert (output / "results/model.safetensors").read_bytes() == WEIGHTS
    assert len(vm.downloads) == (archive.stat().st_size + chunk - 1) // chunk
    assert not list((vm.root / "content").glob(f"{JOB}*"))
    assert path.read_bytes() == original and colab.digest(archive) == expected
    monkeypatch.setattr(colab, "_call", lambda *_a, **_k: pytest.fail("Already collected"))
    assert colab.resume(path) == result


@pytest.mark.parametrize("failure", ["unmounted", "changed"])
def test_archive_rechecked_after_signed_status(tmp_path, monkeypatch, failure):
    vm, path, archive = publish(tmp_path, monkeypatch, colab.DRIVE)

    def call(*args, **kwargs):
        response = vm.call(*args, **kwargs)
        if args[0] == "exec" and '"marker"' in response:
            if failure == "unmounted":
                vm.mounts.clear()
            else:
                archive.write_bytes(b"!" + archive.read_bytes()[1:])
        return response

    monkeypatch.setattr(colab, "_call", call)
    error = "mounted volume" if failure == "unmounted" else "digest mismatch"
    with pytest.raises(ValueError, match=error):
        colab.resume(path, restore_session="replacement", once=True)
    assert bool(vm.downloads) == (failure == "changed")
    assert not list((vm.root / "content").glob(f"{JOB}*"))
    assert not (path.parent / "output").exists()
    assert not (path.parent / "collected.json").exists()
