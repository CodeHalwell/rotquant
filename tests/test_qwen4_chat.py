"""Offline checks for the public Qwen4 launcher. No compiler or models required."""

import io
import json
import socket
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import qwen4_chat as chat


def test_starter_and_manual_guide_pin_the_same_models():
    guide = (chat.INTEGRATION / "README.md").read_text()
    assert (chat.ROOT / "run.sh").stat().st_mode & 0o111
    for size, release in chat.RELEASES.items():
        assert release.repo == f"HallD/Qwen4-35B-A3B-RotQuant-{size.upper()}"
        assert all(v in guide for v in (release.repo, release.revision, release.manifest))


def test_host_and_port_are_checked_before_install(monkeypatch):
    monkeypatch.setattr(chat.platform, "system", lambda: "Linux")
    with pytest.raises(RuntimeError, match="Apple Silicon"):
        chat.preflight(8125)
    monkeypatch.setattr(chat.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(chat.platform, "machine", lambda: "arm64")
    with pytest.raises(ValueError, match="65535"):
        chat.preflight(65536)
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        with pytest.raises(RuntimeError, match="another --port"):
            chat.preflight(occupied.getsockname()[1])


def test_partial_download_requires_a_complete_hub_call(tmp_path, monkeypatch):
    release = chat.RELEASES["12gb"]
    folder = tmp_path / "models" / "12gb" / release.revision
    model = folder / "model"
    model.mkdir(parents=True)
    (model / "manifest.json").write_text("wrong")
    fetch = Mock(side_effect=subprocess.CalledProcessError(1, "hf"))
    monkeypatch.setattr(chat, "run", fetch)
    with pytest.raises(subprocess.CalledProcessError):
        chat.checkpoint(tmp_path, "12gb", tmp_path)
    fetch.side_effect = None
    with pytest.raises(ValueError, match="manifest"):
        chat.checkpoint(tmp_path, "12gb", tmp_path)
    assert not (folder / ".downloaded").exists()
    monkeypatch.setattr(chat, "digest", lambda path: release.manifest)
    for _ in range(2):
        assert chat.checkpoint(tmp_path, "12gb", tmp_path) == model
    assert fetch.call_count == 3
    fetch.assert_called_with(tmp_path / "hf", "download", release.repo, "--revision",
                             release.revision, "--include", "model/*", "--local-dir", folder)


def test_reuse_only_a_completed_build(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "build_key", lambda ui: f"test-build-{ui}")
    monkeypatch.setattr(chat, "check_build_tools", Mock())
    calls = []

    def fake_run(*args):
        if "scripts.build_qwen4_server" in args:
            output = args[-1]
            calls.append(output)
            server = output / "build/bin/llama-server"
            server.parent.mkdir(parents=True)
            server.write_text("test-server")
            (output / "build.json").write_text(json.dumps({
                "revision": chat.REVISION, "server_sha256": chat.digest(server),
            }))

    monkeypatch.setattr(chat, "run", fake_run)
    build_ui = Mock(side_effect=RuntimeError("interrupted"))
    monkeypatch.setattr(chat, "build_ui", build_ui)
    with pytest.raises(RuntimeError, match="interrupted"):
        chat.runtime(tmp_path, tmp_path, True)
    assert not list((tmp_path / "builds").iterdir())

    def ui(_, dest):
        dest.mkdir()
        (dest / "index.html").touch()

    build_ui.side_effect = ui
    first = chat.runtime(tmp_path, tmp_path, True)
    assert chat.runtime(tmp_path, tmp_path, True) == first
    assert chat.runtime(tmp_path, tmp_path, False) == first
    assert chat.check_build_tools.call_count == 2
    assert len(calls) == 2
    (first / "build/bin/llama-server").write_text("corrupt")
    assert chat.runtime(tmp_path, tmp_path, True) != first


@pytest.mark.parametrize(("flags", "size", "port", "ui", "browser"), [
    ([], "12gb", 8125, True, True),
    (["--model", "15gb", "--no-open"], "15gb", 8125, True, False),
    (["--api-only", "--port", "9040"], "12gb", 9040, False, False),
    (["--api-only", "--ctx-size", "32768"], "12gb", 8125, False, False),
])
def test_verified_server_command(tmp_path, monkeypatch, flags, size, port, ui, browser):
    monkeypatch.setenv("ROTQUANT_HOME", str(tmp_path))
    for name in ("preflight", "run", "serve"):
        monkeypatch.setattr(chat, name, Mock())
    monkeypatch.setattr(chat, "checkpoint", Mock(return_value=tmp_path / "model"))
    monkeypatch.setattr(chat, "runtime", Mock(return_value=tmp_path / "runtime"))
    chat.main(flags)
    chat.preflight.assert_called_once_with(port)
    command, actual_port, actual_browser = chat.serve.call_args.args
    assert (actual_port, actual_browser) == (port, browser)
    assert command[1:4] == ["-m", "scripts.qwen4_hybrid", "serve"]
    opts = dict(zip(command[4::2], command[5::2]))
    assert opts["--digest"] == chat.RELEASES[size].manifest
    assert opts["--model"] == tmp_path / "model"
    assert opts["--alias"] == f"rotquant-qwen4-{size}"
    assert opts["--ctx-size"] == ("32768" if "--ctx-size" in flags else "8192")
    assert opts["--reasoning-budget"] == "512"
    assert opts["--port"] == str(port)
    assert ("--chat-ui" in opts) == ui


def test_browser_waits_for_health(monkeypatch):
    process = Mock()
    process.poll.side_effect = [None, None, None, 0]
    process.wait.return_value = 0
    monkeypatch.setattr(chat.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(chat.subprocess, "run", Mock())
    opener = Mock()
    opener.open.side_effect = [OSError(), io.BytesIO(b'{"status":"ok"}')]
    monkeypatch.setattr(chat, "build_opener", lambda handler: opener)
    monkeypatch.setattr(chat.time, "sleep", Mock())
    assert chat.serve([Path("server")], 9000, True) == 0
    assert opener.open.call_count == 2
    chat.subprocess.run.assert_called_once_with(["open", "http://127.0.0.1:9000/"], check=False)
