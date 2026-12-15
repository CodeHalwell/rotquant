"""Bundle the pinned Qwen4 score bridge for Linux CUDA without sending model data.

Run python -m scripts.qwen4_cuda_bundle --output DIR from a local checkout.
Verify the printed tarball hash, extract in a new Linux directory and run
"bash build.sh 75 2" there for sm75 and two build workers. Keep build.json
and its SHA-256 for scripts/qwen4_cuda_replay.py.
"""

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

from scripts.build_qwen4_server import REVISION, ROOT, prepare
from scripts.native_hashing import digest

BUILD = r"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
arch=${1:-75}
jobs=${2:-2}
export PATH="/usr/local/cuda/bin:$PATH"
nvcc --version
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DROTQUANT_ROOT="$PWD" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch-real" \
  -DGGML_CUDA_NCCL=OFF -DGGML_NATIVE=OFF -DGGML_BLAS=OFF -DGGML_METAL=OFF \
  -DGGML_BACKEND_DL=OFF -DGGML_CUDA_GRAPHS=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF
cmake --build build --target llama --parallel "$jobs"
bin="$PWD/build/bin"
c++ -std=c++17 -O3 -Isrc/include -Isrc/ggml/include scripts/qwen4_recovery_score.cpp \
  -L"$bin" -Wl,-rpath,"$bin" -lllama -lggml -lggml-base -o "$bin/score"
LD_LIBRARY_PATH="$bin:${LD_LIBRARY_PATH:-}" ldd "$bin/score"
python3 - "$arch" <<'CHECK'
import hashlib, json, subprocess, sys
from pathlib import Path
root=Path("build/bin")
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
libs=["llama","ggml","ggml-base","ggml-cpu","ggml-cuda","rotquant_native"]
record=dict(json.loads(Path("source.json").read_text()), architecture=sys.argv[1],
            nvcc=subprocess.check_output(["nvcc","--version"],text=True),
            bridge_sha256=sha(root/"score"),
            libraries={name:sha(root/("lib"+name+".so")) for name in libs})
dest=Path("build.json")
dest.write_text(json.dumps(record,indent=2)+"\n")
print("build.json",sha(dest))
CHECK
"""


def bundle(checkout, output):
    output.mkdir(parents=True, exist_ok=True)
    target = output / "cuda.tar.gz"
    with tempfile.TemporaryDirectory(dir=output) as work:
        folder = Path(work)
        src, hashes = prepare(checkout, folder)
        (folder / "build.sh").write_text(BUILD)
        hashes["build.sh"] = digest(folder / "build.sh")
        hashes["qwen4_recovery_score.cpp"] = digest(ROOT / "scripts/qwen4_recovery_score.cpp")
        (folder / "source.json").write_text(
            json.dumps({"revision": REVISION, "inputs": hashes}, indent=2)
        )
        with tarfile.open(target, "x:gz", compresslevel=5) as tar:
            for name in ("CMakeLists.txt", "LICENSE", "cmake", "include", "src", "ggml", "vendor"):
                tar.add(src / name, "src/" + name)
            for name in (
                "native/CMakeLists.txt",
                "native/cmake",
                "native/include",
                "native/src",
                "integrations/llama.cpp/rq3",
                "scripts/qwen4_recovery_score.cpp",
            ):
                tar.add(ROOT / name, name)
            for name in ("build.sh", "source.json"):
                tar.add(folder / name, name)
    print(target, target.stat().st_size, digest(target))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkout", type=Path, default=ROOT / "third_party/llama.cpp")
    cli.add_argument("--output", type=Path, required=True)
    bundle(**vars(cli.parse_args()))
