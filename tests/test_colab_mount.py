"""Exercise the exact source sent to Colab without mounting or contacting a runtime."""

import builtins
import inspect
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rotquant.colab_mount import inspect_storage
from rotquant.colab_storage import volume_path

DRIVE = "/content/drive/MyDrive/rotquant"
ROOT = "12 1 0:0 / / rw - overlay overlay rw\n"


@pytest.fixture
def kernel(monkeypatch, tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    mounts = tmp_path / "mountinfo"
    mounts.write_text(ROOT)

    def redirect(path):
        if path.is_relative_to("/content"):
            return tmp_path / path.relative_to("/content")
        return mounts if path == Path("/proc/self/mountinfo") else path

    for attr in ("lstat", "iterdir", "read_text"):
        method = getattr(Path, attr)
        monkeypatch.setattr(Path, attr, lambda path, method=method: method(redirect(path)))

    gpu = Mock(return_value=SimpleNamespace(stdout="Tesla T4, 913, 15360\n"))
    monkeypatch.setattr(subprocess, "run", gpu)
    disks = {"/content": SimpleNamespace(free=111, total=500)}

    def usage(path):
        if str(path) not in disks:
            raise FileNotFoundError
        return disks[str(path)]

    monkeypatch.setattr(shutil, "disk_usage", usage)
    validator = Mock(side_effect=ValueError("No mounted volume"))
    namespace = {"volume_path": validator}
    # Exercise exactly the local functions the controller sends to a blank kernel.
    exec(inspect.getsource(inspect_storage), namespace)  # noqa: S102

    def probe(*args, **kwargs):
        result = namespace["inspect_storage"](*args, **kwargs)
        assert all(call.args[0][0] == "nvidia-smi" for call in gpu.call_args_list)
        return json.loads(json.dumps(result, allow_nan=False))

    return SimpleNamespace(
        drive=drive,
        mounts=mounts,
        gpu=gpu,
        disks=disks,
        validate=validator,
        probe=probe,
        namespace=namespace,
    )


def test_local_storage_and_gpu_in_bytes(kernel):
    report = kernel.probe()
    kernel.validate.assert_not_called()
    assert report["volume"] is None
    assert report["mounted"] is report["drive_mount_busy"] is False
    assert report["free_bytes"] is report["total_bytes"] is None
    assert (report["local_free_bytes"], report["local_total_bytes"]) == (111, 500)
    assert report["device"] == "Tesla T4"
    assert report["gpu_free_bytes"] == 913 * 1024**2
    assert report["gpu_total_bytes"] == 15360 * 1024**2
    assert kernel.gpu.call_args.kwargs["timeout"] > 0


@pytest.mark.parametrize("failure", [FileNotFoundError, subprocess.TimeoutExpired("nvidia-smi", 4)])
def test_unavailable_capacity_stays_unknown(kernel, failure):
    kernel.gpu.side_effect = failure
    kernel.disks.clear()
    report = kernel.probe()
    assert report["local_free_bytes"] is report["local_total_bytes"] is None
    assert report["device"] is report["gpu_free_bytes"] is report["gpu_total_bytes"] is None


def test_default_drive_target_never_created_or_mounted(kernel):
    kernel.drive.rmdir()
    report = kernel.probe(mount_drive=True)
    assert report["volume"] == DRIVE
    assert report["mounted"] is report["drive_mount_busy"] is False
    assert "consent" in report["message"]
    kernel.validate.assert_called_once_with(DRIVE, "rq-0000000000000000", create=False)
    assert not kernel.drive.exists()


@pytest.mark.parametrize(
    "entry",
    [
        "13 12 0:1 / /mnt/elsewhere rw - fuse.drive drive rw",
        "13 12 0:1 / /content/drive rw - ext4 /dev/sda rw",
        "13 12 0:1 / /content/drive/other rw - fuse.rclone data rw",
        "malformed",
        None,
    ],
)
def test_existing_mount_or_unknown_mount_table_blocks_drive_cli(kernel, entry):
    if entry is None:
        kernel.mounts.unlink()
    else:
        kernel.mounts.write_text(ROOT + entry)
    report = kernel.probe(mount_drive=True)
    assert report["drive_mount_busy"] and not report["mounted"]
    assert "/mnt/elsewhere" not in report["message"]


@pytest.mark.parametrize("kind", ["file", "symlink", "nonempty"])
def test_drive_target_conflicts_block_drive_cli(kernel, kind):
    if kind == "nonempty":
        (kernel.drive / "private").touch()
    else:
        kernel.drive.rmdir()
        if kind == "file":
            kernel.drive.touch()
        else:
            kernel.drive.symlink_to("missing")
    report = kernel.probe(mount_drive=True)
    assert report["drive_mount_busy"] and not report["mounted"]


@pytest.mark.parametrize("volume", [DRIVE, "/mnt/persistent/new/run"])
def test_new_subfolders_report_mounted_parent_capacity(kernel, volume):
    root = Path(volume).parents[1]
    busy = volume == DRIVE
    fs = "fuse.drive drive" if busy else "ext4 /dev/sda"
    kernel.mounts.write_text(ROOT + f"13 12 0:1 / {root} rw - {fs} rw")
    kernel.disks[str(root)] = SimpleNamespace(free=0, total=9999)
    kernel.validate.side_effect = lambda path, job, *, create: Path(path) / job
    kernel.gpu.return_value.stdout = "T4, [N/A], [N/A]\n"
    report = kernel.probe(volume)
    assert report["drive_mount_busy"] is busy
    assert report["mounted"] and report["volume"] == volume
    assert report["free_bytes"] == 0 and report["total_bytes"] == 9999
    assert report["device"] == "T4" and report["gpu_free_bytes"] is None
    assert all(not call.kwargs["create"] for call in kernel.validate.call_args_list)


def test_missing_volume_and_detach_during_probe_never_report_local_disk(kernel):
    folder = "/content/local/rotquant"
    kernel.disks[folder] = kernel.disks["/content"]
    for failure in [
        ValueError("No mounted volume"),
        [Path(folder) / "job", OSError("disconnected at /private/path")],
    ]:
        kernel.validate.side_effect = failure
        report = kernel.probe(folder)
        assert not report["mounted"]
        assert report["free_bytes"] is report["total_bytes"] is None
        assert "/private/path" not in report["message"]


def test_real_validator_requires_mount_even_for_existing_drive_folder(kernel, monkeypatch):
    real_open = builtins.open

    def redirect_mounts(path, *args, **kwargs):
        if path == "/proc/self/mountinfo":
            path = kernel.mounts
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", redirect_mounts)
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    exec(inspect.getsource(volume_path), kernel.namespace)  # noqa: S102
    (kernel.drive / "MyDrive").mkdir()
    kernel.disks["/content/drive/MyDrive"] = SimpleNamespace(free=777, total=1000)
    assert not kernel.probe(DRIVE)["mounted"]
    kernel.mounts.write_text(ROOT + "13 12 0:1 / /content/drive rw - fuse.drive drive rw")
    report = kernel.probe(DRIVE)
    assert report["mounted"] and report["free_bytes"] == 777
    assert not (kernel.drive / "MyDrive" / "rotquant").exists()
    assert not kernel.probe(DRIVE + "/..")["mounted"]
