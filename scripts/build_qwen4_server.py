"""Build the experimental RotQuant Qwen4 CPU or Apple Metal server in a new directory.

Run from the project root with python -m scripts.build_qwen4_server --output DIR.
Only the pinned git object is read. The source checkout may have other patches.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from scripts.build_rq3_runtime import INTEGRATION, REVISION, ROOT, verify_patched_source
from scripts.native_hashing import digest

HEADERS = ("qwen4_llama.h", "qwen4_body.h", "qwen4_experts.h", "qwen4_trellis.h")
METAL_FILES = ("qwen4_metal.h", "qwen4_metal.mm")


def _apply(source, patch):
    for flags in (["--check"], []):
        subprocess.run(["git", "apply", *flags, patch.resolve()], cwd=source, check=True)


def prepare(checkout, output, *, metal_experts=False, metal_hybrid=False):
    contract = json.loads((INTEGRATION / "rotquant-native-v2-files.json").read_bytes())
    patch = INTEGRATION / "rotquant-native-v2.patch"
    overlay = INTEGRATION / "rotquant-qwen4.patch"
    if contract["base_revision"] != REVISION or contract["patch_sha256"] != digest(patch):
        raise ValueError("Unexpected RotQuant v2 patch")
    source = output / "src"
    source.mkdir(parents=True, exist_ok=False)
    archive = output / "source.tar"
    with archive.open("xb") as stream:
        subprocess.run(["git", "-C", checkout, "archive", REVISION], stdout=stream, check=True)
    subprocess.run(["tar", "-xf", archive.resolve()], cwd=source, check=True)
    archive.unlink()
    _apply(source, patch)
    verify_patched_source(source, contract["files_sha256"])
    _apply(source, overlay)
    inputs = [patch, overlay]
    if metal_experts or metal_hybrid:
        graph = INTEGRATION / "rotquant-qwen4-graph.patch"
        _apply(source, graph)
        inputs.append(graph)
    if metal_hybrid:
        hybrid = INTEGRATION / "rotquant-qwen4-hybrid-metal.patch"
        _apply(source, hybrid)
        inputs.append(hybrid)
    output_bias = INTEGRATION / "rotquant-qwen4-output-bias.patch"
    _apply(source, output_bias)
    inputs.append(output_bias)
    confidence = INTEGRATION / "rotquant-qwen4-confidence.patch"
    _apply(source, confidence)
    inputs.append(confidence)
    for name in HEADERS + (METAL_FILES if metal_experts or metal_hybrid else ()):
        path = ROOT / "native" / name
        shutil.copyfile(path, source / "src/models" / name)
        inputs.append(path)
    return source, {path.name: digest(path) for path in inputs}


def _backend(metal, metal_experts):
    if not (metal or metal_experts):
        return ["-DGGML_METAL=OFF"]
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("The Qwen4 Metal build requires Apple Silicon")
    return [
        "-DGGML_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON",
        f"-DRQ4_METAL_EXPERTS={'ON' if metal_experts else 'OFF'}",
    ]


def build(
    checkout,
    output,
    jobs,
    ui=None,
    metal=False,
    metal_experts=False,
    metal_hybrid=False,
    metal_chat=False,
    metal_chat_low=False,
):
    metal_chat = metal_chat or metal_chat_low
    metal_hybrid = metal_hybrid or metal_chat
    if jobs < 1:
        raise ValueError("Expected a positive build parallelism")
    backend = _backend(metal, metal_experts or metal_hybrid)
    source, hashes = prepare(
        checkout, output, metal_experts=metal_experts, metal_hybrid=metal_hybrid
    )
    if metal_chat:
        chat = INTEGRATION / "rotquant-qwen4-chat-metal.patch"
        _apply(source, chat)
        hashes[chat.name] = digest(chat)
    if metal_chat_low:
        low = INTEGRATION / "rotquant-qwen4-low-server.patch"
        _apply(source, low)
        hashes[low.name] = digest(low)
    if ui is not None:
        if not (ui / "index.html").is_file() or any(f.is_symlink() for f in ui.rglob("*")):
            raise ValueError("Expected a local llama.cpp UI build with regular files")
        shutil.copytree(ui, source / "tools/ui/dist")
        hashes["ui.index.html"] = digest(ui / "index.html")
    folder = output / "build"
    folder.mkdir()
    options = [
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DROTQUANT_ROOT={ROOT}",
        *backend,
        "-DGGML_CUDA=OFF",
        "-DLLAMA_CURL=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=ON",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DGGML_NATIVE=OFF",
    ]
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        options.extend(["-DGGML_ACCELERATE=ON", "-DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16"])
    subprocess.run(["cmake", "-S", source, "-B", folder, *options], check=True)
    subprocess.run(
        ["cmake", "--build", folder, "--target", "llama-server", "--parallel", str(jobs)],
        check=True,
    )
    server = folder / "bin/llama-server"
    subprocess.run([server, "--version"], check=True)
    if metal_hybrid:
        scorer = ROOT / "scripts/qwen4_recovery_score.cpp"
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O3",
                "-I" + str(source / "include"),
                "-I" + str(source / "ggml/include"),
                scorer,
                "-L" + str(server.parent),
                "-Wl,-rpath," + str(server.parent.resolve()),
                "-lllama",
                "-lggml",
                "-lggml-base",
                "-o",
                server.parent / "score",
            ],
            check=True,
        )
        hashes[scorer.name] = digest(scorer)
    with (output / "build.json").open("x") as out:
        json.dump(
            {
                "revision": REVISION,
                "inputs": hashes,
                "options": options,
                "server_sha256": digest(server),
            },
            out,
            indent=2,
        )
    print(server)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=ROOT / "third_party/llama.cpp")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=min(7, os.cpu_count() or 1))
    parser.add_argument("--ui", type=Path, help="Optional pinned llama.cpp tools/ui/dist directory")
    parser.add_argument("--metal", action="store_true", help="Enable the dense Metal backend")
    parser.add_argument(
        "--metal-hybrid",
        action="store_true",
        help="Build the optimised Qwen4 hybrid Metal server and matching score bridge",
    )
    parser.add_argument(
        "--metal-chat",
        action="store_true",
        help="Include --metal-hybrid with streaming Metal scheduling and parallel PLE row reads",
    )
    parser.add_argument(
        "--metal-chat-low",
        action="store_true",
        help="Include --metal-chat with per-request overrides for the Low reasoning default",
    )
    parser.add_argument(
        "--metal-experts",
        action="store_true",
        help="Include the optional Metal expert kernels and dense Metal backend",
    )
    build(**vars(parser.parse_args()))
