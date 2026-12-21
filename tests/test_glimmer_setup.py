"""Exercise the Studio installer without network access, a large model or Metal."""

import hashlib
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import glimmer_download as hub
from scripts import glimmer_setup as launcher

ROOT = Path(__file__).resolve().parents[1]


def test_release_matches_trained_draft_and_published_manifest():
    results = ROOT / "research/results"
    manifest = results / "glimmer_budget_2026_12_20/model.json"
    draft = json.loads((results / "glimmer_hidden_2026_12_20/final.json").read_bytes())
    info = json.loads(manifest.read_bytes())
    assert hub.FILES["model.json"] == (manifest.stat().st_size, hub.digest(manifest))
    assert hub.FILES["model.rqmx"] == (info["bytes"], draft["sha256"])
    assert info["format"] == "RQGLM3D" and info["sha256"] == draft["sha256"]
    assert hub.REPO == "HallD/Muse-Glimmer-1.5-30B-RotQuant-11GB"
    assert hub.REVISION == "c1b28555175f9bc5b3d0e1f3fb1d9573cd10880b"


@pytest.fixture
def release(monkeypatch):
    files = {"model.json": b"receipt", "model.rqmx": b"weights"}
    monkeypatch.setattr(
        hub,
        "FILES",
        {
            name: (len(content), hashlib.sha256(content).hexdigest())
            for name, content in files.items()
        },
    )
    monkeypatch.setattr(hub.shutil, "disk_usage", lambda _: SimpleNamespace(free=hub.RESERVE + 100))
    return files


def test_managed_download_verifies_and_reuses_each_file(tmp_path, monkeypatch, release, capsys):
    folder = tmp_path / "models" / "glimmer-11gb" / hub.REVISION
    calls = []

    def download(repo, name, *, local_dir, revision, token, force_download, tqdm_class):
        assert (repo, local_dir, revision, token) == (hub.REPO, folder, hub.REVISION, False)
        calls.append((name, force_download))
        if name == "model.rqmx":
            with tqdm_class(total=7) as bar:
                bar.update_transfer(5)
                bar.update(3)
        (folder / name).write_bytes(release[name])

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    assert hub.checkpoint(tmp_path) == folder
    assert "Glimmer setup: download 42" in capsys.readouterr().out
    assert hub.checkpoint(tmp_path) == folder
    assert calls == [("model.json", False), ("model.rqmx", False)]
    (folder / "model.rqmx").write_bytes(b"corrupt")
    hub.checkpoint(tmp_path)
    assert calls[2:] == [("model.rqmx", True)]
    (folder / "model.json").unlink()
    hub.checkpoint(tmp_path)
    assert calls[3:] == [("model.json", False)]


def test_incomplete_or_bad_download_never_succeeds(tmp_path, monkeypatch, release):
    folder = hub.location(tmp_path)
    folder.mkdir(parents=True)
    (folder / "model.json").write_bytes(release["model.json"])
    fetch = Mock(side_effect=OSError("interrupted"))
    monkeypatch.setattr(hub, "fetch", fetch)
    with pytest.raises(OSError, match="interrupted"):
        hub.checkpoint(tmp_path)
    fetch.assert_called_once_with(folder, "model.rqmx", repair=False)
    fetch.side_effect = lambda *args, **kwargs: (folder / "model.rqmx").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="verification"):
        hub.checkpoint(tmp_path)
    assert not (folder / ".downloaded").exists()


def test_insufficient_disk_and_links_fail_before_fetch(tmp_path, monkeypatch, release):
    fetch = Mock()
    monkeypatch.setattr(hub, "fetch", fetch)
    monkeypatch.setattr(hub.shutil, "disk_usage", lambda _: SimpleNamespace(free=hub.RESERVE))
    with pytest.raises(RuntimeError, match="GiB"):
        hub.checkpoint(tmp_path)
    (hub.location(tmp_path) / "model.json").symlink_to(tmp_path / "private")
    with pytest.raises(ValueError, match="regular file"):
        hub.checkpoint(tmp_path)
    fetch.assert_not_called()


@pytest.mark.parametrize("override", ["argument", "environment", None])
def test_studio_launch_respects_local_selection(tmp_path, monkeypatch, override):
    monkeypatch.delenv("ROTQUANT_GLIMMER_MODEL", raising=False)
    tools = tmp_path / "python/bin"
    local = tmp_path / "local model"
    args = ["--context", "1536", "--port", "9821"]
    if override == "argument":
        args.extend(["--model", str(local)])
    if override == "environment":
        monkeypatch.setenv("ROTQUANT_GLIMMER_MODEL", str(local))
    monkeypatch.setattr(launcher, "setup", lambda: nullcontext((tmp_path, tools)))
    monkeypatch.setattr(launcher, "runtime", lambda home: home / "cached-runtime")
    monkeypatch.setattr(launcher, "preflight", Mock())
    monkeypatch.setattr(launcher, "run", Mock())
    monkeypatch.setattr(launcher.os, "execv", Mock())
    launcher.main(args)
    launcher.preflight.assert_called_once_with(9821)
    if override:
        launcher.run.assert_not_called()
    else:
        launcher.run.assert_called_once_with(
            tools / "python", "-Bu", "-m", "scripts.glimmer_download", tmp_path
        )
    python, command = launcher.os.execv.call_args.args
    assert python == tools / "python"
    assert command[:4] == [python, "-Bu", "-m", "scripts.glimmer_server"]
    assert dict(zip(command[4::2], command[5::2], strict=True)) == {
        "--port": "9821",
        "--context": "1536",
        "--runtime": tmp_path / "cached-runtime",
        "--model": local if override else hub.location(tmp_path),
    }


def test_failed_hub_call_prevents_server_start(tmp_path, monkeypatch):
    monkeypatch.delenv("ROTQUANT_GLIMMER_MODEL", raising=False)
    monkeypatch.setattr(launcher, "setup", lambda: nullcontext((tmp_path, tmp_path)))
    monkeypatch.setattr(launcher, "run", Mock(side_effect=subprocess.CalledProcessError(1, "hub")))
    monkeypatch.setattr(launcher, "preflight", Mock())
    monkeypatch.setattr(launcher.os, "execv", Mock())
    with pytest.raises(subprocess.CalledProcessError):
        launcher.main([])
    launcher.os.execv.assert_not_called()


def test_tokenizer_build_is_pinned_atomic_and_reusable(tmp_path, monkeypatch):
    builds = tmp_path / "builds"
    monkeypatch.setattr(launcher.shutil, "which", lambda _: None)
    attempts = []

    def run(*args, **kwargs):
        if "fetch" in args:
            assert args[-1] == "7b923e60af99239b876f33c192b736623ab573cf"
            package = args[2] / "gguf-py/gguf"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("reader")
        if "--build" in args:
            assert args[:3] == ("uv", "tool", "run")
            attempts.append(args)
            if len(attempts) == 1:
                raise OSError("interrupted")
            binary = args[args.index("--build") + 1] / "bin/llama-tokenize"
            binary.parent.mkdir(parents=True)
            binary.write_text("tokenizer")
            binary.chmod(0o755)

    monkeypatch.setattr(launcher, "run", run)
    with pytest.raises(OSError, match="interrupted"):
        launcher.runtime(tmp_path)
    assert not list(builds.iterdir())
    folder = launcher.runtime(tmp_path)
    assert launcher.runtime(tmp_path) == folder and len(attempts) == 2
    for file in ["gguf-py/gguf/__init__.py", "llama-tokenize"]:
        (folder / file).write_text("changed")
        assert launcher.runtime(tmp_path) == folder
        assert (folder / file).read_text() != "changed"
    assert len(attempts) == 4
