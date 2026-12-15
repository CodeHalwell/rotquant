"""Linux CUDA score replay protocol checks with tiny deterministic CPU fixtures."""

import io
import json

import pytest
import torch

pytest.importorskip("safetensors")

from scripts import qwen4_cuda_replay as replay


def test_512_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "WIDTH", 4)
    monkeypatch.setattr(replay, "VOCAB", 6)
    ids = torch.arange(512 * 4).reshape(512, 4) % 6
    path = tmp_path / "ids.i64"
    path.write_bytes(ids.numpy().tobytes())
    pin = replay.sha(path)
    assert torch.equal(replay._ids(path, pin), ids)
    logits = torch.arange(512 * 3 * 6).reshape(512, 3, 6).float() % 7
    raw = logits.numpy().tobytes()
    scored = replay._losses(io.BytesIO(raw), ids)
    expected = torch.nn.functional.cross_entropy(
        logits.view(-1, 6), ids[:, 1:].reshape(-1), reduction="none"
    )
    assert scored.shape == (512, 3) and scored.dtype == torch.float32
    assert torch.equal(scored.reshape(-1), expected)
    with pytest.raises(ValueError, match="Trailing"):
        replay._losses(io.BytesIO(raw + b"x"), ids)
    with pytest.raises(RuntimeError, match="Truncated"):
        replay._losses(io.BytesIO(raw[:-1]), ids)
    logits[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="losses"):
        replay._losses(io.BytesIO(logits.numpy().tobytes()), ids)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="SHA-256"):
        replay._ids(path, pin)
    with pytest.raises(ValueError, match="int64"):
        replay._ids(path, replay.sha(path))


def test_checkpoint_binding(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "BACKBONE", 4)
    monkeypatch.setattr(replay, "PARTS", 1)
    body = tmp_path / "backbone.gguf"
    body.write_bytes(b"GGUF")
    table = tmp_path / "ngram"
    table.mkdir()
    part = table / "fixture"
    part.write_bytes(b"sample")
    part_id = replay.sha(part)
    part = part.rename(table / f"000-{part_id}.safetensors")
    layout = {
        "format": replay.LAYOUT,
        "width": 128,
        "rows_per_part": replay.ROWS,
        "row_bytes": 17,
        "state_bits": 10,
    }
    index = table / "manifest.json"
    manifest = tmp_path / "manifest.json"

    def seal():
        index.write_text(
            json.dumps(
                {
                    "config": {"layout": layout},
                    "parts": [{"part": 0, "bytes": 6, "sha256": part_id}],
                }
            )
        )
        manifest.write_text(
            json.dumps(
                {
                    "format": "rotquant-qwen4-twelve-v1",
                    "budget": replay.LIMIT,
                    "backbone": {"bytes": 4, "sha256": replay.sha(body)},
                    "table": {
                        "artifact_bytes": index.stat().st_size + 6,
                        "manifest_sha256": replay.sha(index),
                    },
                }
            )
        )
        return replay.sha(manifest)

    pin = seal()
    _, size, env = replay.package(tmp_path, pin)
    assert size == sum(f.stat().st_size for f in (manifest, index, body, part))
    assert env["RQ4_DENSE17"] == "trellis10"
    assert env["RQ4_NGRAM_SHA256"] == replay.sha(index)
    layout["state_bits"] = 10.0
    with pytest.raises(ValueError, match="geometry"):
        replay.package(tmp_path, seal())
    layout["state_bits"] = 10
    pin = seal()
    part.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        replay.package(tmp_path, pin)


def test_runtime_linkage(tmp_path, monkeypatch):
    folder = tmp_path / "build/bin"
    folder.mkdir(parents=True)
    exe = folder / "score"
    exe.write_bytes(b"bridge")
    libs = {}
    deps = []
    for name in replay.LIBS:
        lib = folder / f"lib{name}.so.0"
        lib.write_bytes(replay.LAYOUT.encode() + b" rq4_output_bias " + name.encode())
        (folder / f"lib{name}.so").symlink_to(lib.name)
        libs[name] = replay.sha(lib)
        deps.append(f"{lib.name} => {lib} (0xabc)")
    build = tmp_path / "build.json"
    build.write_text(
        json.dumps(
            {"revision": replay.REVISION, "libraries": libs, "bridge_sha256": replay.sha(exe)}
        )
    )
    pin = replay.sha(build)
    monkeypatch.setenv("RQ4_HOT_FILE", "override")
    monkeypatch.setattr(replay.subprocess, "check_output", lambda *_a, **_kw: "\n".join(deps))
    actual, _, env = replay.runtime(tmp_path, pin, {"RQ4_OUTPUT_BIAS": "1"})
    assert "RQ4_HOT_FILE" not in env
    assert actual == exe
    assert env["GGML_CUDA_CUBLAS_COMPUTE_TYPE"] == "f32"
    with pytest.raises(ValueError, match="confidence"):
        replay.runtime(tmp_path, pin, {"RQ4_CONFIDENCE": "1", "RQ4_OUTPUT_BIAS": "1"})
    deps.pop()
    with pytest.raises(ValueError, match="linkage"):
        replay.runtime(tmp_path, pin, {})
    (folder / "libggml-cuda.so.0").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        replay.runtime(tmp_path, pin, {})


def test_cuda_offload_proof(tmp_path):
    target = tmp_path / "native.log"
    lines = [
        "llama_prepare_model_devices: using device CUDA0 (Tesla T4) (unknown id) - 14687 MiB free",
        "RotQuant Qwen4: GGUF experts, 128 mapped PLE shards, manifest 123",
        "load_tensors: offloaded 41/41 layers to GPU",
        "load_tensors:         CUDA0 model buffer size =  8800.12 MiB",
        "Qwen4 map verified, model bytes 9255270912, CUDA : ARCHS = 750",
    ]
    target.write_text("\n".join(lines))
    assert replay._offload(target, "123")["device"] == "Tesla T4"
    for i in range(len(lines)):
        target.write_text("\n".join(lines[:i] + lines[i + 1 :]))
        with pytest.raises(ValueError):
            replay._offload(target, "123")
