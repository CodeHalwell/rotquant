"""Verify a split RotQuant Qwen4 model and its derived GGUF, then serve on loopback."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import optimise_qwen4_small as small
from scripts.qwen4_small_compare import SOURCE

_ROUTE = "route_residual.safetensors"
_GGUF = "rotquant.qwen4."


def _file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected an ordinary file at {path}")
    return path.stat().st_size


def _verify(path, digest, size=None):
    actual = _file(path)
    if (size is not None and actual != size) or small.sha(path) != digest:
        raise ValueError(f"Wrong size or checksum for {path}")
    return actual


def _contents(root, expected):
    if root.is_symlink() or not root.is_dir() or {p.name for p in root.iterdir()} != expected:
        raise ValueError(f"Unexpected directory or contents at {root}")
    if any(
        p.is_symlink() or not p.is_file() for p in root.iterdir() if p.name not in ("body", "ngram")
    ):
        raise ValueError(f"Expected ordinary checkpoint files in {root}")


def _body(root, receipt):
    _contents(root, {"manifest.json", small.body.PAYLOAD})
    path = root / "manifest.json"
    size = _verify(path, receipt["manifest_sha256"])
    meta = json.loads(path.read_bytes())
    if (
        meta["format"] != small.body.FORMAT
        or meta["revision"] != small.REVISION
        or meta["source_sha256"] != SOURCE
        or receipt["source_sha256"] != SOURCE
        or receipt["bits"] != 6
        or receipt["vocab_bits"] != 6
    ):
        raise ValueError("Unexpected W6 body")
    small.body._layout(meta["entries"])
    digest = meta["payload_sha256"]
    _verify(root / small.body.PAYLOAD, digest, receipt["artifact_bytes"] - size)
    return digest


def _table(root, receipt):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected an ordinary n-gram directory")
    size = _file(root / "manifest.json")
    config, parts = small.table._manifest(root, receipt["manifest_sha256"])
    bits = config["layout"]["bits"]
    if bits != receipt["bits"] or not set(bits) <= {1, 2}:
        raise ValueError("Unexpected n-gram precisions")
    _contents(
        root, {"manifest.json"} | {f"{p['part']:03d}-{p['sha256']}.safetensors" for p in parts}
    )
    for part, width in zip(parts, bits, strict=True):
        path = small.table._verified_path(root, config, part)
        small.table._mapped(path, width)
        size += part["bytes"]
    if receipt["artifact_bytes"] != size:
        raise ValueError("Wrong n-gram table size")


def _residual(path, spec):
    if spec["rank"] != 9 or spec["strength"] not in (0.5, 1.0):
        raise ValueError("Expected rank-nine routed correction")
    size = _verify(path, spec["sha256"], spec["bytes"])
    shapes = {"basis": (40, 9, 2048), "coefficients": (40, 256, 9)}
    with safe_open(path, framework="pt", device="cpu") as f:
        if set(f.keys()) != shapes.keys():
            raise ValueError("Unexpected route correction keys")
        for name, shape in shapes.items():
            t = f.get_tensor(name)
            if t.shape != shape or t.dtype != torch.float16 or not t.isfinite().all():
                raise ValueError("Unexpected route correction factors")
    return size


def _protected(root, layers):
    # Match qwen4_gguf_body._protected before transforms. Release each mmap
    # immediately, retaining neither the experts nor any of the protected data.
    digest = hashlib.sha256()
    for record in layers:
        path = root / record["name"]
        _verify(path, record["sha256"], record["bytes"])
        with safe_open(path, framework="pt", device="cpu") as f:
            for name, shape in (("router", (256, 2048)), ("shared", (3147776,))):
                t = f.get_tensor(name)
                if t.dtype != torch.bfloat16 or t.shape != shape:
                    raise ValueError(f"Invalid protected {name} in {path}")
                digest.update(t.view(torch.uint8).numpy())
                del t
    return digest.hexdigest()


def verify_model(model, digest):
    """Check the entire pack, including nested manifests and byte totals."""
    names = {f"layer{i:02}.safetensors" for i in range(40)}
    _contents(model, names | {"manifest.json", "tokenizer.json", _ROUTE, "body", "ngram"})
    meta = small._check_model(model, digest)
    if (
        meta["format"] != small.RESIDUAL_FORMAT
        or meta["source_sha256"] != SOURCE
        or meta["tokenizer_sha256"] != small.prep.TOKENIZER
        or meta["config"]["num_hidden_layers"] != 40
        or "expert_gains" in meta
    ):
        raise ValueError("Expected a split Qwen4 checkpoint with rank-nine correction")
    size = _file(model / "manifest.json") + _file(model / "tokenizer.json")
    size += _residual(model / _ROUTE, meta["route_residual"])
    size += sum(item["bytes"] for item in meta["layers"])
    size += meta["body"]["artifact_bytes"] + meta["table"]["artifact_bytes"]
    target = meta["spec"]["target"]
    if target not in (15_000_000_000, 18_000_000_000) or size > target:
        raise ValueError("Unexpected Qwen4 checkpoint size")
    body = _body(model / "body", meta["body"])
    _table(model / "ngram", meta["table"])
    protected = _protected(model, meta["layers"])
    return {"body": body, "protected": protected, "bytes": size}


# GGUF v3 metadata is length-prefixed. Skip the 248k-token arrays without
# allocating a Python object per token or reading the tensor directory.
_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _number(stream, length):
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("Truncated GGUF metadata")
    return int.from_bytes(raw, "little")


def _string(stream):
    length = _number(stream, 8)
    if length > 65535:
        raise ValueError("Invalid GGUF field")
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("Truncated GGUF string")
    return raw.decode()


def _skip(stream, kind):
    count = 1
    if kind == 9:  # array
        kind, count = _number(stream, 4), _number(stream, 8)
    if kind == 8:
        for _ in range(count):
            stream.seek(_number(stream, 8), 1)
    elif kind in _WIDTH:
        stream.seek(count * _WIDTH[kind], 1)
    else:
        raise ValueError("Unsupported GGUF metadata type")


def _cache(path, digest, verified):
    _verify(path, digest)
    expected = {
        "general.architecture": "qwen4exp",
        _GGUF + "format": "split-v1",
        _GGUF + "body": verified["body"],
        _GGUF + "protected": verified["protected"],
    }
    found = set()
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data.read(4) != b"GGUF" or _number(data, 4) != 3 or not _number(data, 8):
            raise ValueError("Expected Qwen4 body GGUF v3")
        for _ in range(_number(data, 8)):
            name, kind = _string(data), _number(data, 4)
            if name in expected:
                if name in found or kind != 8 or _string(data) != expected[name]:
                    raise ValueError(f"Wrong GGUF binding for {name}")
                found.add(name)
            else:
                _skip(data, kind)
    if found != expected.keys():
        raise ValueError("Missing Qwen4 GGUF binding")


def launch(
    *,
    model,
    digest,
    body,
    body_sha256,
    server,
    port,
    threads,
    alias,
    metal=False,
    metal_experts=False,
    metal_graph=False,
    trace_placement=False,
):
    if not 0 < port < 65536 or not 0 < threads <= 1024 or not alias.strip():
        raise ValueError("Expected a valid port, thread count and model alias")
    _file(server)
    if not os.access(server, os.X_OK):
        raise ValueError("Expected an executable custom llama-server")
    verified = verify_model(model, digest)
    _cache(body, body_sha256, verified)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "RQ4_"))}
    env.update(
        RQ4_MODEL_DIR=str(model.resolve()),
        RQ4_MANIFEST_SHA256=digest,
        RQ4_BODY_SHA256=verified["body"],
        RQ4_PROTECTED_SHA256=verified["protected"],
    )
    if metal_graph:
        metal_experts = True
        env["RQ4_METAL_GRAPH"] = "1"
    if metal_experts:
        env["RQ4_METAL_EXPERTS"] = "1"
    if trace_placement:
        env["GGML_SCHED_DEBUG"] = "2"
    exe = str(server.resolve())
    args = [
        exe,
        "--model",
        str(body.resolve()),
        "--host",
        "127.0.0.1",
        "--cors-origins",
        "localhost",
        "--port",
        str(port),
        "--alias",
        alias,
        "--parallel",
        "1",
        "--ctx-size",
        "2048",
        "--batch-size",
        "128",
        "--ubatch-size",
        "128",
        "--no-warmup",
        "--no-context-shift",
        "--threads",
        str(threads),
        "-ngl",
        "99" if metal or metal_experts else "0",
    ]
    if metal or metal_experts:
        # Explicitly choose the Apple GPU so an unavailable backend fails
        # startup instead of silently producing CPU benchmark samples.
        args.extend(["--device", "MTL0"])
    if trace_placement:
        args.append("--verbose")
    print(
        f"Verified {verified['bytes']} checkpoint bytes. Starting {alias} on 127.0.0.1:{port}",
        flush=True,
    )
    os.execve(exe, args, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "body", "server"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--digest", required=True, help="SHA-256 of model/manifest.json")
    parser.add_argument("--body-sha256", required=True, help="SHA-256 of the derived GGUF file")
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--alias", default="rotquant-qwen4")
    parser.add_argument("--metal", action="store_true", help="Offload the dense GGUF to Metal")
    parser.add_argument(
        "--metal-experts",
        action="store_true",
        help="Run dense weights and routed projections on Metal",
    )
    parser.add_argument(
        "--metal-graph",
        action="store_true",
        help="Encode routed experts directly in the ggml Metal graph (implies --metal-experts)",
    )
    parser.add_argument(
        "--trace-placement",
        action="store_true",
        help="Print each scheduled operator and backend (diagnostic only)",
    )
    launch(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
