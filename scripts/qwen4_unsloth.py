"""Score the two pinned Unsloth Qwen4 GGUFs on the frozen RotQuant C4 teacher rows.

Run with python -m scripts.qwen4_unsloth. The native helper uses the installed
llama.cpp extended batch API (tested against 1.1.1, commit 1579b0254). For a
standard unified install, set both prefixes to the same install directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_full_metrics import _paired
from scripts.qwen4_router_inputs import TOKENIZER

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
FIRST = {
    "UD-IQ1_S": (9752076384, "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee"),
    "UD-Q2_K_XL": (16161538144, "f24fad17c2c44302e95b501338790ab60b71da283e91460c4222a420cf01d406"),
}
SECOND = (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
LOCK = "01f5eb617c906fe824b70df337a467c1373e5aacf6df153d15193999c85099a9"
TEACHER = "05146b7598eadafebe30460c65d582e028254a9691f4de44614067d2af5b9cba"
EXTRA = "815e153fc692a476986631e95abd32e255e7163846f9487fde133321fdf1b466"
VOCAB_MAP = "b7f4906b5bf6a845baf3f41fdcdcd70f0f2f234eb702aabb830ce1536604e5d6"
DOCS, WIDTH, VOCAB = 8, 128, 248320


def _reference(path):
    lockfile, teacher = path / "lock.json", path / "teacher.safetensors"
    if sha(lockfile) != LOCK or sha(teacher) != TEACHER:
        raise ValueError("Expected the pinned full-model teacher and lock")
    lock = json.loads(lockfile.read_text())
    rows = [row for row in lock["records"] if row["split"] == "test"]
    data = load_file(teacher)
    ids, nll = data["input_ids"], data["nll"]
    if (
        ids.shape != (DOCS, WIDTH)
        or ids.dtype != torch.long
        or not torch.equal(ids, torch.tensor([row["ids"] for row in rows]))
        or ids.min() < 0
        or ids.max() >= VOCAB
        or nll.dtype != torch.float32
        or nll.shape != (DOCS, WIDTH - 1)
        or lock["teacher"]["sha256"] != TEACHER
        or lock["teacher"]["targets"] != nll.numel()
        or not math.isclose(math.exp(nll.double().mean().item()), lock["teacher"]["ppl"])
    ):
        raise ValueError("Teacher token IDs, target count or NLL do not match the lock")
    return ids, nll, [row["row"] for row in rows]


def _extra(path, reference):
    """Check the second, prospectively frozen set before opening any GGUF."""
    records = json.loads(path.read_bytes())
    canonical = json.dumps(records, separators=(",", ":"), sort_keys=True).encode()
    if hashlib.sha256(canonical).hexdigest() != EXTRA or len(records) != 2 * DOCS:
        raise ValueError("Unexpected extra C4 records")
    previous = json.loads((reference / "lock.json").read_bytes())["records"]
    combined = [*previous, *records]
    if (
        any(r["split"] != "test" for r in records)
        or len({r["row"] for r in combined}) != len(combined)
        or len({tuple(r["ids"]) for r in combined}) != len(combined)
        or any(len(r["ids"]) != WIDTH for r in records)
        or any(type(i) is not int or not 0 <= i < VOCAB for r in records for i in r["ids"])
    ):
        raise ValueError("Extra C4 windows must be valid and disjoint")
    return torch.tensor([r["ids"] for r in records]), [r["row"] for r in records]


def _token_map(tokenizer, target):
    """Reconstruct the official token ID map plus the unused GGUF padding rows."""
    if sha(tokenizer) != TOKENIZER:
        raise ValueError("Unexpected Qwen4 tokenizer")
    tok = json.loads(tokenizer.read_bytes())
    table = {i: text for text, i in tok["model"]["vocab"].items()}
    table.update({item["id"]: item["content"] for item in tok["added_tokens"]})
    with target.open("xb") as stream:
        for i in range(VOCAB):
            token = (table[i] if i < len(table) else f"[PAD{i}]").encode()
            stream.write(len(token).to_bytes(8, "little"))
            stream.write(token)
    if sha(target) != VOCAB_MAP:
        raise ValueError("Token map changed")
    return len(table)


def _name(variant, part):
    return f"{variant}/Qwen4-35B-A3B-{variant}-{part:05d}-of-00002.gguf"


def _reuse_table(root, path, size):
    for other in FIRST:
        source = root / _name(other, 2)
        if source.is_file() and not source.is_symlink() and source.stat().st_size == size:
            os.link(source, path)
            return


def _shards(root, variant, download=False):
    records = []
    for part, (size, digest) in enumerate((FIRST[variant], SECOND), start=1):
        name = _name(variant, part)
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if part == 2 and not path.exists():
            _reuse_table(root, path, size)
        if download and not path.exists():
            if shutil.disk_usage(root).free < size:
                raise ValueError(f"Insufficient disk for {name}")
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--retry",
                    "3",
                    "-o",
                    str(path),
                    f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}",
                ],
                check=True,
            )
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != size
            or sha(path) != digest
        ):
            raise ValueError(f"Missing or unauthenticated GGUF shard {name}")
        records.append({"name": name, "bytes": size, "sha256": digest})
    return records


def _build(output, llama, ggml):
    cpp = Path(__file__).with_suffix(".cpp")
    tool = output / "score"
    libs = [llama / "lib", ggml / "lib"]
    cmd = ["c++", "-std=c++17", "-O3", f"-I{llama}/include", f"-I{ggml}/include", str(cpp)]
    for path in libs:
        cmd.extend([f"-L{path}", f"-Wl,-rpath,{path}"])
    cmd.extend(["-lllama", "-lggml", "-lggml-base", "-o", str(tool)])
    subprocess.run(cmd, check=True)
    suffix = "dylib" if sys.platform == "darwin" else "so"
    libraries = {
        name: sha(root / "lib" / f"lib{name}.{suffix}")
        for name, root in (("llama", llama), ("ggml", ggml), ("ggml-base", ggml))
    }
    return tool, {
        "build": cmd,
        "library_sha256": libraries,
        "source_sha256": sha(cpp),
        "executable_sha256": sha(tool),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
    }


class NoNativeLogits(RuntimeError):
    """The bridge closed its output before returning any logits."""


def _losses(stream, ids, *, observe=None):
    """Read only a single document of raw logits at a time, then score in FP32."""
    logits = torch.empty((WIDTH - 1, VOCAB), dtype=torch.float32)
    buf = memoryview(logits.numpy()).cast("B")
    losses = []
    for i, row in enumerate(ids):
        received = stream.readinto(buf)
        if i == 0 and received == 0:
            raise NoNativeLogits("Missing native logits for document 0. See native.log")
        if received != len(buf):
            raise RuntimeError(f"Missing native logits for document {i}. See native.log")
        nll = F.cross_entropy(logits, row[1:], reduction="none")
        if not torch.isfinite(nll).all():
            raise RuntimeError("Non-finite candidate NLL")
        losses.append(nll)
        if observe is not None:
            observe(logits)
        print(f"Document {i + 1}/{len(ids)} NLL {nll.mean().item():.6f}", flush=True)
    if stream.read(1):
        raise RuntimeError("Extra native logits")
    return torch.stack(losses)


def run(args):
    if sys.byteorder != "little":
        raise RuntimeError("The native logits bridge requires a little-endian host")
    ids, teacher, rows = _reference(args.reference)
    if args.extra:
        ids, rows = _extra(args.extra, args.reference)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    tokens = output / "tokens.bin"
    assigned = _token_map(args.tokenizer, tokens)
    inputs = output / "ids.i64"
    inputs.write_bytes(ids.numpy().tobytes())
    tool, runtime = _build(output, args.llama_prefix, args.ggml_prefix)
    shards = _shards(args.shards, args.variant, args.download)
    # Keep the exact same eight-row bridge and context settings on the additional set.
    parts = ids.split(DOCS)
    commands = []
    for i, part in enumerate(parts):
        path = inputs if len(parts) == 1 else output / f"ids-{i}.i64"
        if path != inputs:
            path.write_bytes(part.numpy().tobytes())
        commands.append(
            [
                str(tool),
                str(args.shards / shards[0]["name"]),
                str(path),
                str(tokens),
                str(args.gpu_layers),
                str(args.threads),
            ]
        )
    runtime.update(gpu_layers_requested=args.gpu_layers, threads=args.threads)
    runtime.update({"commands": commands} if args.extra else {"command": commands[0]})
    report = {
        "protocol": "qwen4-gguf-c4-extra-v1" if args.extra else "qwen4-gguf-c4-paired-v1",
        "repo": REPO,
        "revision": REVISION,
        "variant": args.variant,
        "shards": shards,
        "artifact_bytes": sum(shard["bytes"] for shard in shards),
        "reference": {
            "lock_sha256": LOCK,
            **({"extra_canonical_sha256": EXTRA} if args.extra else {"teacher_sha256": TEACHER}),
        },
        "input_ids_i64_sha256": sha(inputs),
        "test_rows": rows,
        "held_out_tokens": ids.numel(),
        "scoring": "Independent C4 windows, 128 raw token IDs each. Fresh context "
        "per document, FP32 cross entropy over 127 next-token targets, no BOS or EOS added.",
        "tokenizer_sha256": TOKENIZER,
        "assigned_tokens": assigned,
        "vocab_size": VOCAB,
        "token_map_sha256": VOCAB_MAP,
        "runtime": runtime,
    }
    write(output / "inputs.json", report)
    start = time.perf_counter()
    chunks = []
    with (output / "native.log").open("xb") as log:
        for cmd, part in zip(commands, parts, strict=True):
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log) as proc:
                chunks.append(_losses(proc.stdout, part))
                if proc.wait() != 0:
                    raise RuntimeError(f"Native GGUF failed. See {log.name}")
    losses = torch.cat(chunks)
    runtime["load_and_score_seconds"] = time.perf_counter() - start
    runtime["native_log_sha256"] = sha(output / "native.log")
    path = output / "scores.safetensors"
    data = {"input_ids": ids, "nll": losses}
    if args.extra:
        nll = losses.double().mean().item()
        quality = {
            "documents": len(ids),
            "targets": losses.numel(),
            "nll": nll,
            "ppl": math.exp(nll),
        }
    else:
        data["teacher_nll"] = teacher
        quality = _paired(teacher, losses)
    save_file(data, path)
    report.update(scores_sha256=sha(path), quality=quality)
    write(output / "report.json", report)
    print(json.dumps(report["quality"]), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=FIRST, required=True)
    p.add_argument("--extra", type=Path, help="Score only the frozen extra 16 windows, no pairing")
    for key in ("reference", "tokenizer", "shards", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--llama-prefix", type=Path, default=Path("/opt/homebrew/opt/llama.cpp"))
    p.add_argument("--ggml-prefix", type=Path, default=Path("/opt/homebrew/opt/ggml"))
    p.add_argument("--gpu-layers", type=int, default=99)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--download", action="store_true", help="Download absent public shards")
    run(p.parse_args())


if __name__ == "__main__":
    main()
