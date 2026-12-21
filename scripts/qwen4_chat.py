"""Install and serve the pinned Qwen4 releases on an Apple Silicon Mac."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from scripts.build_rq3_runtime import INTEGRATION, REVISION, ROOT
from scripts.native_hashing import digest


@dataclass(frozen=True)
class Release:
    repo: str
    revision: str
    manifest: str


RELEASES = {
    "12gb": Release(
        "HallD/Qwen4-35B-A3B-RotQuant-12GB",
        "f40d96e9c2a8daca9429a608e3a87654c276296f",
        "3118aaf96126ef05f11529389816c7961ca64ab23d9f2355928d82b0e4871c22",
    ),
    "15gb": Release(
        "HallD/Qwen4-35B-A3B-RotQuant-15GB",
        "265ae7b74e5f3314575d4e16c55b2c84f35355f6",
        "19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb",
    ),
}
UI_PATCHES = ("rotquant-qwen4-chat-ui.patch", "rotquant-qwen4-chat-low.patch")
UI_VERSION = "rotquant-low2-17252c7"


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def preflight(port):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This launcher requires a native arm64 terminal on an Apple Silicon Mac.")
    if not 1 <= port <= 65535:
        raise ValueError("Choose a --port between 1 and 65535.")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Cannot bind 127.0.0.1:{port}. Choose another --port.") from exc


def check_build_tools(ui):
    tools = ["git", "cmake", "clang++", "xcrun"]
    if ui:
        tools.extend(["node", "npm"])
    missing = [tool for tool in tools if not shutil.which(tool)]
    if missing:
        raise RuntimeError(f"Missing {', '.join(missing)}. See docs/qwen4_quickstart.md.")
    run("xcrun", "--find", "clang++", stdout=subprocess.DEVNULL)
    if ui:
        version = subprocess.check_output(["node", "--version"], text=True).strip()
        major, minor = map(int, version.lstrip("v").split(".")[:2])
        if not (major == 20 and minor >= 19 or major == 22 and minor >= 12 or major >= 24):
            raise RuntimeError(f"Found Node {version}. Use Node 24 for chat or pass --api-only.")


def checkpoint(home, size, tools):
    release = RELEASES[size]
    folder = home / "models" / size / release.revision
    model = folder / "model"
    # Keep CLI metadata and completion markers outside the strict model inventory.
    # A partial download must be resumable even if manifest.json arrived first.
    marker = folder / ".downloaded"
    if not marker.exists() or not (model / "manifest.json").is_file():
        print(f"Downloading {release.repo} into {folder}", flush=True)
        run(tools / "hf", "download", release.repo, "--revision", release.revision,
            "--include", "model/*", "--local-dir", folder)
        if digest(model / "manifest.json") != release.manifest:
            raise ValueError(f"Unexpected manifest in {model}. Move {folder} aside and retry.")
        marker.touch()
    # qwen4_hybrid.serve validates every shard and the GGUF before loading, even on cache hits.
    return model


def build_key(ui):
    """Rebuild on source changes, independently of the chosen checkpoint."""
    paths = [ROOT / "scripts" / name for name in (
        "build_qwen4_server.py", "build_rq3_runtime.py", "qwen4_recovery_score.cpp",
    )]
    paths += [INTEGRATION / "rotquant-native-v2.patch", INTEGRATION / "rotquant-native-v2-files.json"]
    paths += list(INTEGRATION.glob("rotquant-qwen4*.patch"))
    paths += [p for p in (ROOT / "native").rglob("*") if p.suffix in {
        ".h", ".hpp", ".c", ".cpp", ".mm", ".cmake", ".in", ".txt",
    } and p.is_file() and "build" not in p.relative_to(ROOT).parts]
    key = hashlib.sha256(f"{REVISION}/{ui}/{UI_VERSION}".encode())
    for path in sorted(paths):
        key.update(str(path.relative_to(ROOT)).encode())
        key.update(digest(path).encode())
    return key.hexdigest()[:20]


def build_ui(upstream, dest):
    print("Building the Low reasoning browser UI", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        archive = stage / "ui.tar"
        run("git", "-C", upstream, "archive", "-o", archive, REVISION, "tools/ui")
        run("tar", "-xf", archive, "-C", stage)
        for patch in UI_PATCHES:
            run("git", "apply", INTEGRATION / patch, cwd=stage)
        ui = stage / "tools/ui"
        run("npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund", cwd=ui)
        run("npm", "run", "build", cwd=ui, env={**os.environ, "LLAMA_BUILD_NUMBER": UI_VERSION})
        shutil.copytree(ui / "dist", dest)


def runtime(home, tools, ui):
    # Link paths in the CMake output refer to the original build directory.
    # Publish a pointer only after a successful build, never relocate the binaries.
    builds = home / "builds"
    builds.mkdir(exist_ok=True)
    # The UI is mounted at launch. The same Metal binary works in API mode.
    for with_ui in ([True] if ui else [False, True]):
        pointer = builds / f"{build_key(with_ui)}.json"
        if not pointer.is_file():
            continue
        record = json.loads(pointer.read_text())
        folder = builds / record["folder"]
        server = folder / "build/bin/llama-server"
        if (server.is_file() and digest(server) == record["server_sha256"]
                and (not ui or (folder / "ui/index.html").is_file())):
            return folder
    check_build_tools(ui)
    key = build_key(ui)
    pointer = builds / f"{key}.json"
    print("Building the pinned llama.cpp server for Metal", flush=True)
    folder = Path(tempfile.mkdtemp(prefix=f"{key}-", dir=builds))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp)
            run("git", "init", "-q", checkout)
            run("git", "-C", checkout, "fetch", "--depth", "1",
                "https://github.com/ggml-org/llama.cpp.git", REVISION)
            run(tools / "python", "-m", "scripts.build_qwen4_server", "--checkout", checkout,
                "--metal-chat-low", "--output", folder)
            if ui:
                build_ui(checkout, folder / "ui")
        receipt = json.loads((folder / "build.json").read_text())
        if receipt["revision"] != REVISION or digest(folder / "build/bin/llama-server") != receipt["server_sha256"]:
            raise ValueError("The server did not match the pinned build receipt.")
        record = {"folder": folder.name, "server_sha256": receipt["server_sha256"]}
        temp = folder / "ready.json"
        temp.write_text(json.dumps(record))
        temp.replace(pointer)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


def serve(command, port, browser):
    if not browser:
        os.execv(command[0], command)
    # Open a tab only after our own model is available. Never proxy loopback requests.
    address = f"http://127.0.0.1:{port}/"
    opener = build_opener(ProxyHandler({}))
    process = subprocess.Popen(command)
    try:
        while process.poll() is None:
            try:
                with opener.open(address + "health", timeout=1) as response:
                    ready = json.load(response).get("status") == "ok"
            except (OSError, ValueError):
                ready = False
            if ready and process.poll() is None:
                subprocess.run(["open", address], check=False)
                break
            time.sleep(0.5)
        return process.wait()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@contextmanager
def setup():
    """Serialize Studio installs that share the locked Python environment."""
    import fcntl

    home = Path(os.environ.get("ROTQUANT_HOME") or "~/Library/Caches/RotQuant").expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    with (home / ".setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run("uv", "sync", "--locked", "--python", "3.12", "--extra", "eval", "--no-install-project",
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(home / "python")})
        yield home, home / "python/bin"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./run.sh", description=__doc__)
    parser.add_argument("--model", choices=RELEASES, type=str.lower, default="12gb")
    parser.add_argument("--port", type=int, default=8125)
    parser.add_argument("--ctx-size", type=int, default=8192, help="Context tokens (1024 to 131072)")
    parser.add_argument("--no-open", action="store_true", help="Serve the UI without opening a tab")
    parser.add_argument("--api-only", action="store_true", help="Skip Node, the UI and the browser")
    args = parser.parse_args(argv)
    if not 1024 <= args.ctx_size <= 131072:
        parser.error("--ctx-size must be between 1024 and 131072")
    ui = not args.api_only
    preflight(args.port)
    with setup() as (home, tools):
        folder = runtime(home, tools, ui)
        model = checkpoint(home, args.model, tools)
    command = [
        tools / "python", "-m", "scripts.qwen4_hybrid", "serve",
        "--model", model, "--digest", RELEASES[args.model].manifest,
        "--server", folder / "build/bin/llama-server", "--alias", f"rotquant-qwen4-{args.model}",
        "--port", str(args.port), "--decode-threads", "2", "--ctx-size", str(args.ctx_size),
        "--reasoning-budget", "512",
    ]
    if ui:
        command.extend(["--chat-ui", folder / "ui"])
    print(f"Verifying {model} before serving at http://127.0.0.1:{args.port}/"
          + ("" if ui else "v1") + "  (Ctrl+C to stop)", flush=True)
    return serve(command, args.port, ui and not args.no_open)


def stop(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"RotQuant: {error}")
