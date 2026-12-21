"""Install and serve the public 11 GB Glimmer release on Apple silicon."""

import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

from scripts.glimmer_download import location, status
from scripts.native_hashing import digest
from scripts.qwen4_chat import preflight, run, setup, stop

# llama.cpp 1.2.0 matches the reference tokenizer. The older Qwen4 server
# revision cannot load Glimmer's inkling2 pre-tokenizer.
REVISION = "7b923e60af99239b876f33c192b736623ab573cf"


def signature(folder):
    key = hashlib.sha256(REVISION.encode())
    for path in [folder / "llama-tokenize", *sorted((folder / "gguf-py").rglob("*.py"))]:
        key.update(str(path.relative_to(folder)).encode())
        key.update(digest(path).encode())
    return key.hexdigest()


def runtime(home):
    builds = home / "builds"
    builds.mkdir(exist_ok=True)
    dest = builds / f"glimmer-{REVISION}"
    marker = dest / "ready"
    if (
        marker.is_file()
        and os.access(dest / "llama-tokenize", os.X_OK)
        and (dest / "gguf-py/gguf/__init__.py").is_file()
        and marker.read_text() == signature(dest)
    ):
        return dest

    status("tokenizer")
    run("xcrun", "--find", "clang++", stdout=subprocess.DEVNULL)
    cmake = (
        ["cmake"]
        if shutil.which("cmake")
        else ["uv", "tool", "run", "--from", "cmake==3.31.6", "cmake"]
    )
    with tempfile.TemporaryDirectory(dir=builds) as tmp:
        source = Path(tmp) / "source"
        build = Path(tmp) / "build"
        stage = Path(tmp) / "runtime"
        run("git", "init", "-q", source)
        run(
            "git",
            "-C",
            source,
            "fetch",
            "--depth",
            "1",
            "https://github.com/ggml-org/llama.cpp.git",
            REVISION,
        )
        run("git", "-C", source, "checkout", "--quiet", "--detach", REVISION)
        run(
            *cmake,
            "-S",
            source,
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DGGML_METAL=OFF",
            "-DGGML_OPENMP=OFF",
            "-DGGML_CCACHE=OFF",
            "-DLLAMA_OPENSSL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_SERVER=OFF",
            "-DLLAMA_BUILD_APP=OFF",
            "-DLLAMA_BUILD_TOOLS=ON",
        )
        run(*cmake, "--build", build, "--target", "llama-tokenize", "--parallel", "6")
        # Only the static tokenizer and pinned GGUF metadata reader survive the build.
        shutil.copytree(source / "gguf-py/gguf", stage / "gguf-py/gguf")
        shutil.copy2(build / "bin/llama-tokenize", stage / "llama-tokenize")
        (stage / "ready").write_text(signature(stage))
        if dest.exists():
            dest.rename(Path(tmp) / "stale")
        stage.rename(dest)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8125)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument(
        "--model", type=Path, default=os.environ.get("ROTQUANT_GLIMMER_MODEL") or None
    )
    args = parser.parse_args(argv)
    preflight(args.port)
    if not 1 <= args.context <= 2048:
        parser.error("Choose a Glimmer context of 1 to 2048 tokens.")
    status("environment")
    with setup() as (home, tools):
        python = tools / "python"
        folder = args.model
        if folder is None:
            run(python, "-Bu", "-m", "scripts.glimmer_download", home)
            folder = location(home)
        tools_dir = runtime(home)
    status("metal")
    os.execv(
        python,
        [
            python,
            "-Bu",
            "-m",
            "scripts.glimmer_server",
            "--runtime",
            tools_dir,
            "--model",
            folder,
            "--port",
            str(args.port),
            "--context",
            str(args.context),
        ],
    )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    main()
