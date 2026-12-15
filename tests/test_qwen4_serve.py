"""Offline split-checkpoint and CPU/Metal llama-server launch guards."""

import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import save_file

from scripts import build_qwen4_server as builder
from scripts import qwen4_serve as serve

VERIFIED = {"body": "a" * 64, "protected": "b" * 64, "bytes": 1234}


def _string(data):
    return struct.pack("<Q", len(data)) + data.encode()


def _cache(path, *, omit="", duplicate=False):
    strings = {
        "general.architecture": "qwen4exp",
        "rotquant.qwen4.format": "split-v1",
        "rotquant.qwen4.protected": VERIFIED["protected"],
        "rotquant.qwen4.body": VERIFIED["body"],
    }
    fields = [
        _string("tokenizer.ggml.tokens")
        + struct.pack("<IIQ", 9, 8, 2)
        + _string("a")
        + _string("end"),
        _string("qwen4exp.layers") + struct.pack("<IIQii", 9, 5, 2, 3, 4),
        _string("qwen4exp.block_count") + struct.pack("<II", 4, 40),
    ]
    for key, value in strings.items():
        if key != omit:
            fields.append(_string(key) + struct.pack("<I", 8) + _string(value))
    if duplicate:
        fields.append(fields[-1])
    path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, len(fields)) + b"".join(fields))
    return serve.small.sha(path)


def test_bindings_and_integrity(tmp_path):
    path = tmp_path / "body.gguf"
    pin = _cache(path)
    serve._cache(path, pin, VERIFIED)
    for key in ("body", "protected"):
        with pytest.raises(ValueError, match="binding"):
            serve._cache(path, pin, {**VERIFIED, key: "0" * 64})
    with pytest.raises(ValueError, match="binding"):
        serve._cache(path, _cache(path, omit="rotquant.qwen4.format"), VERIFIED)
    with pytest.raises(ValueError, match="binding"):
        serve._cache(path, _cache(path, duplicate=True), VERIFIED)
    _cache(path)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        serve._cache(path, pin, VERIFIED)
    with pytest.raises(ValueError, match="Truncated"):
        serve._cache(path, serve.small.sha(path), VERIFIED)


def test_ordinary_paths_and_sealed_tree(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    manifest = root / "manifest.json"
    manifest.write_bytes(b"abc")
    serve._contents(root, {"manifest.json"})
    with pytest.raises(ValueError, match="size"):
        serve._verify(manifest, serve.small.sha(manifest), size=99)
    (root / "extra").symlink_to(manifest)
    with pytest.raises(ValueError, match="contents"):
        serve._contents(root, {"manifest.json"})
    with pytest.raises(ValueError, match="ordinary"):
        serve._contents(root, {"manifest.json", "extra"})
    alias = tmp_path / "linked"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="directory"):
        serve.verify_model(alias, "0" * 64)


def test_protected_hash_is_ordered_bf16_bytes(tmp_path):
    router = torch.full((256, 2048), 1, dtype=torch.bfloat16)
    shared = torch.full((3147776,), -2, dtype=torch.bfloat16)
    path = tmp_path / "layer00.safetensors"
    save_file({"shared": shared, "router": router}, path)
    layer = {"name": path.name, "bytes": path.stat().st_size, "sha256": serve.small.sha(path)}
    expected = hashlib.sha256()
    for t in (router, shared, router, shared):
        expected.update(t.view(torch.uint8).numpy())
    assert serve._protected(tmp_path, [layer, layer]) == expected.hexdigest()
    with pytest.raises(ValueError, match="checksum"):
        serve._protected(tmp_path, [{**layer, "sha256": "f" * 64}])


def test_table_verifies_each_part_and_combined_size(tmp_path, monkeypatch):
    table = serve.small.table
    monkeypatch.setattr(table.base, "PARTS", 1)
    monkeypatch.setattr(table.base, "ROWS", 2)
    config = {"centroids": {}, "layout": table._layout([1]), "sources": ["0" * 64]}
    tensors = {
        "signs": torch.ones(128, dtype=torch.int8),
        "rows": torch.zeros(2, 28, dtype=torch.uint8),
    }
    part = table.base._commit(tmp_path, 0, table._plan(config, 0), tensors, [1, 2, 1, 0])
    receipt = table._finish(tmp_path, config, [part])
    serve._table(tmp_path, receipt)
    with pytest.raises(ValueError, match="size"):
        serve._table(tmp_path, {**receipt, "artifact_bytes": 1})
    next(tmp_path.glob("*.safetensors")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        serve._table(tmp_path, receipt)


def test_body_verifies_nested_digest(tmp_path, monkeypatch):
    body = serve.small.body
    monkeypatch.setattr(body, "COUNT", 2)
    monkeypatch.setattr(body, "SOURCE_BYTES", 512)
    payload = tmp_path / body.PAYLOAD
    payload.write_bytes(b"original")
    meta = {
        "format": body.FORMAT,
        "source_sha256": serve.SOURCE,
        "revision": serve.small.REVISION,
        "entries": {key: {"bits": 6, "shape": [1, 128], "dtype": "BF16"} for key in body.VOCAB},
        "payload_sha256": serve.small.sha(payload),
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(meta))
    receipt = {
        "source_sha256": serve.SOURCE,
        "manifest_sha256": serve.small.sha(path),
        "bits": 6,
        "vocab_bits": 6,
        "artifact_bytes": path.stat().st_size + payload.stat().st_size,
    }
    assert serve._body(tmp_path, receipt) == meta["payload_sha256"]
    payload.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        serve._body(tmp_path, receipt)


def test_route_shape_and_strength(tmp_path):
    path = tmp_path / serve._ROUTE
    save_file(
        {
            "basis": torch.zeros(40, 9, 2048, dtype=torch.float16),
            "coefficients": torch.zeros(40, 256, 9, dtype=torch.float16),
        },
        path,
    )
    spec = {
        "bytes": path.stat().st_size,
        "sha256": serve.small.sha(path),
        "rank": 9,
        "strength": 0.5,
    }
    assert serve._residual(path, spec) == spec["bytes"]
    for changed in ({"rank": 8}, {"strength": 0.75}):
        with pytest.raises(ValueError, match="rank-nine"):
            serve._residual(path, {**spec, **changed})


def test_launch_fixed_loopback_and_pins(tmp_path, monkeypatch):
    executable = tmp_path / "fake server"
    executable.touch(mode=0o700)
    cache = tmp_path / "body.gguf"
    pin = _cache(cache)
    model = tmp_path / "model"
    monkeypatch.setattr(serve, "verify_model", lambda path, digest: VERIFIED)
    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    monkeypatch.setenv("RQ4_BODY_SHA256", "wrong")
    calls = []
    monkeypatch.setattr(serve.os, "execve", lambda *args: calls.append(args))
    options = {
        "model": model,
        "digest": "c" * 64,
        "body": cache,
        "body_sha256": pin,
        "server": executable,
        "port": 8094,
        "threads": 8,
        "alias": "test-qwen4",
    }
    with pytest.raises(ValueError, match="port"):
        serve.launch(**{**options, "port": 0})
    with pytest.raises(ValueError, match="checksum"):
        serve.launch(**{**options, "body_sha256": "d" * 64})
    assert not calls
    serve.launch(**options)
    ((exe, args, env),) = calls
    assert Path(exe) == executable.resolve()
    assert args == [
        exe,
        "--model",
        str(cache.resolve()),
        "--host",
        "127.0.0.1",
        "--cors-origins",
        "localhost",
        "--port",
        "8094",
        "--alias",
        "test-qwen4",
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
        "8",
        "-ngl",
        "0",
    ]
    assert "LLAMA_ARG_HOST" not in env
    assert env["RQ4_MODEL_DIR"] == str(model.resolve())
    assert env["RQ4_MANIFEST_SHA256"] == options["digest"]
    assert env["RQ4_BODY_SHA256"] == VERIFIED["body"]
    assert env["RQ4_PROTECTED_SHA256"] == VERIFIED["protected"]


def test_build_metal_is_explicit_and_keeps_cpu_build(monkeypatch):
    monkeypatch.setattr(builder.platform, "system", lambda: "Linux")
    assert builder._backend(False, False) == ["-DGGML_METAL=OFF"]
    with pytest.raises(ValueError, match="Apple Silicon"):
        builder._backend(True, False)
    monkeypatch.setattr(builder.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(builder.platform, "machine", lambda: "arm64")
    dense = builder._backend(True, False)
    assert "-DGGML_METAL=ON" in dense
    assert "-DGGML_METAL_EMBED_LIBRARY=ON" in dense
    assert "-DRQ4_METAL_EXPERTS=OFF" in dense
    assert "-DRQ4_METAL_EXPERTS=ON" in builder._backend(False, True)


@pytest.mark.parametrize("mode", ["dense", "experts", "graph"])
def test_metal_requires_apple_gpu_and_preserves_loopback(tmp_path, monkeypatch, mode):
    experts = mode != "dense"
    server = tmp_path / "server"
    server.touch(mode=0o700)
    body = tmp_path / "body.gguf"
    monkeypatch.setattr(serve, "verify_model", lambda path, digest: VERIFIED)
    monkeypatch.setenv("RQ4_METAL_EXPERTS", "1")
    monkeypatch.setenv("RQ4_METAL_GRAPH", "1")
    monkeypatch.setenv("LLAMA_ARG_DEVICE", "none")
    calls = []
    monkeypatch.setattr(serve.os, "execve", lambda *args: calls.append(args))
    serve.launch(
        server=server,
        body=body,
        body_sha256=_cache(body),
        model=tmp_path,
        digest="d" * 64,
        port=8096,
        threads=8,
        alias="test",
        metal=not experts,
        metal_experts=mode == "experts",
        metal_graph=mode == "graph",
        trace_placement=experts,
    )
    ((_, args, env),) = calls
    assert args[args.index("-ngl") + 1] == "99"
    assert args[args.index("--device") + 1] == "MTL0"
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert "LLAMA_ARG_DEVICE" not in env
    assert env.get("RQ4_METAL_EXPERTS") == ("1" if experts else None)
    assert env.get("RQ4_METAL_GRAPH") == ("1" if mode == "graph" else None)
    assert ("--verbose" in args) == experts
    if experts:
        assert env["GGML_SCHED_DEBUG"] == "2"
