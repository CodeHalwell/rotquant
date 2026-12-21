"""Score a frozen Qwen4 text package on a pinned Linux CUDA build.

Standalone, with torch and safetensors in the environment. Run once per split.
The score bridge writes 127 complete logits rows per 128-token window. Compute
FP32 cross entropy immediately so even 512 documents need one logits buffer.

python qwen4_cuda_replay.py --runtime /content/rqcuda --build-sha256 BUILD_PIN \
  --model MODEL --digest MANIFEST_PIN --tokens tokens.bin --ids ids.i64 \
  --ids-sha256 IDS_PIN --output NEW_DIR
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

REVISION = "17252c769a63c1cb650ce98ae309cf4de0da7778"
TOKEN_MAP = "b7f4906b5bf6a845baf3f41fdcdcd70f0f2f234eb702aabb830ce1536604e5d6"
LIBS = {"llama", "ggml", "ggml-cpu", "ggml-base", "ggml-cuda", "rotquant_native"}
LAYOUT = "rotquant-qwen4-trellis-v1"
WIDTH, VOCAB = 128, 248320
ROWS, PARTS = 1_250_028, 128
LIMIT, BACKBONE = 12_000_000_000, 9_265_292_384
NEUTRAL_MANIFEST = "b381d2bb79144eebb22fb6683861124eb54c6de2c2e587f528612e59fabf58a3"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(path, pin, size=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    n = path.stat().st_size
    if size is not None and (type(size) is not int or size != n):
        raise ValueError(f"Size mismatch for {path}")
    if sha(path) != pin:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return n


def package(model, digest):
    """Verify the same manifest and every referenced file before opening the runtime."""
    if model.is_symlink() or {p.name for p in model.iterdir()} != {
        "manifest.json",
        "ngram",
        "backbone.gguf",
    }:
        raise ValueError("Unexpected checkpoint contents")
    top = model / "manifest.json"
    total = _check(top, digest)
    meta = json.loads(top.read_bytes())
    if meta["format"] != "rotquant-qwen4-twelve-v1" or meta["budget"] != LIMIT:
        raise ValueError("Expected a 12 GB text package")
    info = meta["backbone"]
    if info["bytes"] not in (BACKBONE, BACKBONE + 4 * VOCAB, BACKBONE + 32 * VOCAB):
        raise ValueError("Unexpected Qwen4 backbone size")
    profile = meta.get("profile")
    if profile == "router85-neutral-v1" and digest != NEUTRAL_MANIFEST:
        raise ValueError("Unexpected neutral Qwen4 package")
    if (info["bytes"] == BACKBONE + 32 * VOCAB) != (
        profile in ("router85-en-confidence-v1", "router85-neutral-v1")
    ):
        raise ValueError("Confidence calibration size mismatch")
    table = model / "ngram"
    if table.is_symlink() or not table.is_dir():
        raise ValueError("Expected ordinary ngram directory")
    pin = meta["table"]["manifest_sha256"]
    index = table / "manifest.json"
    nbytes = _check(index, pin)
    spec = json.loads(index.read_bytes())
    layout = spec["config"]["layout"]
    bits = layout.get("state_bits")
    if (
        type(bits) is not int
        or bits not in (8, 10, 12)
        or layout
        != {
            "format": LAYOUT,
            "row_bytes": 17,
            "rows_per_part": ROWS,
            "state_bits": bits,
            "width": 128,
        }
        or len(spec["parts"]) != PARTS
    ):
        raise ValueError("Unexpected trellis geometry")
    names = {index.name}
    for i, part in enumerate(spec["parts"]):
        code = part["sha256"]
        if (
            set(part) != {"part", "bytes", "sha256"}
            or type(part["part"]) is not int
            or part["part"] != i
            or not re.fullmatch("[0-9a-f]{64}", code)
        ):
            raise ValueError(f"Invalid trellis part {i}")
        name = f"{i:03d}-{code}.safetensors"
        names.add(name)
        nbytes += _check(table / name, code, part["bytes"])
    if {p.name for p in table.iterdir()} != names or meta["table"]["artifact_bytes"] != nbytes:
        raise ValueError("Unexpected ngram table contents")
    total += nbytes + _check(model / "backbone.gguf", info["sha256"], info["bytes"])
    if total > LIMIT:
        raise ValueError("Checkpoint exceeds 12 decimal GB")
    # The bridge independently checks the embedded binding and token strings,
    # and Bundle checks all safetensors shapes, dtypes, offsets and finite books.
    env = {
        "RQ4_NGRAM_DIR": str(table.resolve()),
        "RQ4_NGRAM_SHA256": pin,
        "RQ4_DENSE17": f"trellis{bits}",
    }
    if info["bytes"] > BACKBONE:
        env["RQ4_OUTPUT_BIAS"] = "1"
    if info["bytes"] == BACKBONE + 32 * VOCAB:
        env["RQ4_CONFIDENCE"] = "1"
    return meta, total, env


def runtime(directory, pin, settings):
    build = directory / "build.json"
    _check(build, pin)
    record = json.loads(build.read_bytes())
    if record["revision"] != REVISION or set(record["libraries"]) != LIBS:
        raise ValueError("Wrong llama.cpp revision or CUDA library inventory")
    folder = (directory / "build/bin").resolve()
    exe = folder / "score"
    _check(exe, record["bridge_sha256"])
    for lib, digest in record["libraries"].items():
        path = (folder / f"lib{lib}.so").resolve(strict=True)
        if path.parent != folder:
            raise ValueError("Runtime library escapes the build")
        _check(path, digest)
    image = (folder / "libllama.so").read_bytes()
    if LAYOUT.encode() not in image or (
        "RQ4_OUTPUT_BIAS" in settings and b"rq4_output_bias" not in image
    ):
        raise ValueError("Build lacks required trellis or output bias support")
    if "RQ4_CONFIDENCE" in settings and b"rq4_output_confidence_v1" not in image:
        raise ValueError("Build lacks confidence calibration support")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("RQ4_", "LLAMA_ARG_", "GGML_", "ROTQUANT_", "LD_PRELOAD"))
    }
    # The CPU performs PLE lookups. The GPU holds all 40 decoder layers.
    # Turing has no native BF16 tensor cores for the PLE key/value weights.
    env.update(settings, GGML_CUDA_CUBLAS_COMPUTE_TYPE="f32")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(folder), env.get("LD_LIBRARY_PATH")))
    )
    linked = subprocess.check_output(["ldd", exe], text=True, env=env)
    if "not found" in linked:
        raise ValueError("Unresolved CUDA runtime dependencies")
    for lib in LIBS:
        found = re.search(rf"\blib{re.escape(lib)}\.so[.\d]*\s+=> (.+?) \(", linked)
        if not found or Path(found[1]).resolve() != (folder / f"lib{lib}.so").resolve():
            raise ValueError(f"Incorrect runtime linkage for {lib}")
    return exe, record, env


def _ids(path, pin):
    size = _check(path, pin)
    if not size or size % (WIDTH * 8):
        raise ValueError("Expected complete little-endian int64 windows")
    ids = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.int64).view(-1, WIDTH)
    if ids.min() < 0 or ids.max() >= VOCAB:
        raise ValueError("Invalid token ID")
    return ids


def _offload(log, pin):
    text = log.read_text(errors="replace")
    selected = re.search(r"using device (CUDA\d+) \(([^)]+)\)", text)
    if not selected or "offloaded 41/41 layers to GPU" not in text:
        raise ValueError("Missing CUDA placement or incomplete offload")
    buf = re.search(rf"\b{selected[1]}(?:_Mapped)? model buffer size =\s*([\d.]+) MiB", text)
    if not buf or float(buf[1]) < 8000:
        raise ValueError("Missing CUDA weight allocation")
    if f"128 mapped PLE shards, manifest {pin}" not in text or "Qwen4 map verified" not in text:
        raise ValueError("Missing native table binding or token-map check")
    return {"device": selected[2], "backend": selected[1], "model_mib": float(buf[1])}


@torch.inference_mode()
def _losses(stream, ids):
    logits = torch.empty((WIDTH - 1, VOCAB), dtype=torch.float32)
    buf = memoryview(logits.numpy()).cast("B")
    scores = torch.empty((len(ids), WIDTH - 1), dtype=torch.float32)
    for i, row in enumerate(ids):
        if stream.readinto(buf) != len(buf):
            raise RuntimeError(f"Truncated logits at document {i}. See native.log")
        losses = torch.nn.functional.cross_entropy(logits, row[1:], reduction="none")
        if not losses.isfinite().all() or (losses < 0).any():
            raise ValueError("Invalid token losses")
        scores[i] = losses
        if i == 0 or (i + 1) % 16 == 0 or i + 1 == len(ids):
            print(f"Scored {i + 1}/{len(ids)}", flush=True)
    if stream.read(1):
        raise ValueError("Trailing logits")
    return scores


def replay(args):
    if sys.byteorder != "little" or args.threads < 1:
        raise ValueError("Expected a little-endian host and positive thread count")
    torch.set_num_threads(args.threads)
    _check(args.tokens, TOKEN_MAP)
    ids = _ids(args.ids, args.ids_sha256)
    print("Verifying checkpoint and runtime", flush=True)
    meta, total, settings = package(args.model, args.digest)
    exe, build, env = runtime(args.runtime, args.build_sha256, settings)
    if args.output.resolve().is_relative_to(args.model.resolve()):
        raise ValueError("Keep replay outputs outside the checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    log = args.output / "native.log"
    cmd = [
        exe,
        args.model / "backbone.gguf",
        args.ids,
        args.tokens,
        "99",
        str(args.threads),
        str(len(ids)),
    ]
    start = time.monotonic()
    with (
        log.open("xb") as err,
        subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=err) as proc,
    ):
        try:
            nll = _losses(proc.stdout, ids)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
        if proc.wait():
            raise RuntimeError("Native runtime failed. See native.log")
    placement = _offload(log, settings["RQ4_NGRAM_SHA256"])
    dest = args.output / "scores.safetensors"
    save_file({"input_ids": ids, "nll": nll}, dest)
    report = {
        "format": "rotquant-qwen4-cuda-replay-v1",
        **placement,
        "manifest_sha256": args.digest,
        "artifact_bytes": total,
        "profile": meta.get("profile"),
        "body_sha256": meta["backbone"]["sha256"],
        "table_sha256": settings["RQ4_NGRAM_SHA256"],
        "build_sha256": args.build_sha256,
        "bridge_sha256": build["bridge_sha256"],
        "libraries": build["libraries"],
        "revision": REVISION,
        "architecture": build["architecture"],
        "token_map_sha256": TOKEN_MAP,
        "ids_sha256": args.ids_sha256,
        "scorer_sha256": sha(Path(__file__)),
        "torch": str(torch.__version__),
        "threads": args.threads,
        "gpu_layers": 99,
        "cublas_compute_type": "f32",
        "documents": len(ids),
        "targets": nll.numel(),
        "ppl": math.exp(nll.double().mean().item()),
        "scores_sha256": sha(dest),
        "native_log_sha256": sha(log),
        "elapsed_seconds": time.monotonic() - start,
    }
    receipt = args.output / "manifest.json"
    receipt.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    digest = sha(receipt)
    (args.output / "manifest.sha256").write_text(digest + "\n")
    print("CUDA replay", digest, report["ppl"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "model", "tokens", "ids", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("build-sha256", "digest", "ids-sha256"):
        cli.add_argument("--" + name, required=True)
    cli.add_argument("--threads", type=int, default=2)
    replay(cli.parse_args())
