"""Verify the closed Qwen4 hybrid artifact and loopback server arguments."""

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")

from scripts import qwen4_hybrid as hybrid


def _table(folder, seed):
    table = hybrid.table
    folder.mkdir()
    config = {"centroids": {}, "layout": table._layout([1]), "sources": ["a" * 64]}
    tensors = {
        "signs": torch.ones(128, dtype=torch.int8),
        "rows": torch.full((2, 28), seed, dtype=torch.uint8),
    }
    part = table.base._commit(folder, 0, table._plan(config, 0), tensors, [1, 2, 1, 0])
    return table._finish(folder, config, [part])["manifest_sha256"]


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(hybrid.table.base, "PARTS", 1)
    monkeypatch.setattr(hybrid.table.base, "ROWS", 2)
    table = tmp_path / "source"
    model = tmp_path / "hybrid"
    model.mkdir()
    path = model / hybrid.GGUF
    binding = _table(table, 1)
    gguf = hybrid.backbone_io
    raw = (
        b"GGUF"
        + gguf._metadata_string("rotquant.qwen4.format", gguf.MODE)
        + gguf._metadata_string(gguf.PIN, binding)
        + b"weights"
    )
    path.write_bytes(raw)
    digest = hybrid._sha(raw)
    monkeypatch.setattr(hybrid, "BASE_TABLE", binding)
    monkeypatch.setattr(hybrid, "BASE_BACKBONE", digest)
    monkeypatch.setattr(hybrid, "BACKBONE_BYTES", len(raw))
    return {
        "model": model,
        "table": table,
        "table_digest": binding,
        "backbone": path,
        "backbone_digest": digest,
    }


def test_seal_and_verify_closed_set_of_hardlinked_shards(inputs):
    model = inputs["model"]
    lock = hybrid.seal(**inputs)
    assert lock == json.loads((model.parent / "hybrid.lock.json").read_bytes())
    assert lock["artifact_bytes"] == sum(p.stat().st_size for p in model.rglob("*") if p.is_file())
    for path in inputs["table"].iterdir():
        assert path.samefile(model / "ngram" / path.name)
    digest = lock["manifest_sha256"]
    assert hybrid.verify(model, digest) == {
        "RQ4_NGRAM_DIR": str((model / "ngram").resolve()),
        "RQ4_NGRAM_SHA256": inputs["table_digest"],
    }
    with pytest.raises(FileExistsError):
        hybrid.seal(**inputs)
    with pytest.raises(ValueError, match="manifest checksum"):
        hybrid.verify(model, "0" * 64)
    (model / "extra").touch()
    with pytest.raises(ValueError, match="contents"):
        hybrid.verify(model, digest)


def test_new_variant_retargets_only_table_and_rejects_forged_backbone(inputs):
    original = inputs["model"]
    base = hybrid.seal(**inputs)
    alternate = original.parent / "other"
    folder = original.parent / "small"
    binding = _table(folder, 2)
    new = hybrid.seal(**{**inputs, "model": alternate, "table": folder, "table_digest": binding})
    assert hybrid.verify(alternate, new["manifest_sha256"])["RQ4_NGRAM_SHA256"] == binding
    assert (
        hybrid.verify(original, base["manifest_sha256"])["RQ4_NGRAM_SHA256"]
        == inputs["table_digest"]
    )
    file = alternate / hybrid.GGUF
    assert not file.samefile(original / hybrid.GGUF)
    raw = file.read_bytes()
    with pytest.raises(ValueError, match="binding"):
        hybrid._backbone(file, hybrid._sha(raw), inputs["table_digest"])
    file.write_bytes(raw[:-1] + b"!")
    with pytest.raises(ValueError, match="checksum"):
        hybrid._backbone(file, hybrid._sha(file.read_bytes()), binding)


@pytest.mark.parametrize("damage", ["extra", "symlink", "corrupt"])
def test_table_rejects_unaccounted_or_damaged_files(inputs, damage):
    source = inputs["table"]
    first = next(source.glob("*.safetensors"))
    if damage == "extra":
        (source / "ignored").touch()
    if damage == "symlink":
        p = source / "manifest.json"
        p.rename(source.parent / "other.json")
        p.symlink_to(source.parent / "other.json")
    if damage == "corrupt":
        first.write_bytes(b"broken")
    with pytest.raises(ValueError):
        hybrid.seal(**inputs)
    assert list(inputs["model"].iterdir()) == [inputs["backbone"]]


def test_budget_includes_manifest_and_protects_existing_gguf(inputs, monkeypatch):
    model = inputs["model"]
    table_size = sum(p.stat().st_size for p in inputs["table"].iterdir())
    monkeypatch.setattr(hybrid, "LIMIT", hybrid.BACKBONE_BYTES + table_size)
    with pytest.raises(ValueError, match="budget"):
        hybrid.seal(**inputs)
    assert list(model.iterdir()) == [inputs["backbone"]]
    assert not (model.parent / "hybrid.lock.json").exists()


def test_serve_verifies_before_exec_and_clears_conflicting_environment(inputs, monkeypatch):
    model = inputs["model"]
    lock = hybrid.seal(**inputs)
    executable = model.parent / "server"
    executable.touch(mode=0o700)
    calls = []
    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    monkeypatch.setenv("RQ4_MODEL_DIR", "stale")
    monkeypatch.setattr(hybrid.os, "execve", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="checksum"):
        hybrid.serve(model, "0" * 64, executable, 8091, "hybrid")
    assert not calls
    hybrid.serve(model, lock["manifest_sha256"], executable, 8091, "hybrid")
    ((exe, args, env),) = calls
    assert Path(exe) == executable.resolve()
    assert "LLAMA_ARG_HOST" not in env and "RQ4_MODEL_DIR" not in env
    assert env["RQ4_NGRAM_DIR"] == str((model / "ngram").resolve())
    assert env["RQ4_NGRAM_SHA256"] == inputs["table_digest"]
    assert args == [
        exe,
        "--model",
        str(inputs["backbone"].resolve()),
        "--host",
        "127.0.0.1",
        "--cors-origins",
        "localhost",
        "--port",
        "8091",
        "--alias",
        "hybrid",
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
        "--reasoning-budget",
        "512",
        "--threads",
        "8",
        "-ngl",
        "99",
        "--device",
        "MTL0",
    ]
    hybrid.serve(model, lock["manifest_sha256"], executable, 8091, "hybrid", decode_threads=1)
    _, tuned, _ = calls[-1]
    assert tuned[tuned.index("--threads") + 1] == "1"
    assert tuned[tuned.index("--threads-batch") + 1] == "8"
    with pytest.raises(ValueError, match="decode threads"):
        hybrid.serve(model, lock["manifest_sha256"], executable, 8091, "hybrid", decode_threads=0)


def test_studio_enables_buffer_reports_only_on_request(inputs, tmp_path, monkeypatch):
    digest = hybrid.seal(**inputs)["manifest_sha256"]
    server = tmp_path / "server"
    server.touch(mode=0o700)
    calls = []
    monkeypatch.setattr(hybrid.os, "execve", lambda *args: calls.append(args))
    args = (inputs["model"], digest, server, 8125, "local")
    monkeypatch.delenv("ROTQUANT_STUDIO_MEMORY_LOG", raising=False)
    hybrid.serve(*args)
    assert "--verbosity" not in calls[0][1]
    monkeypatch.setenv("ROTQUANT_STUDIO_MEMORY_LOG", "1")
    hybrid.serve(*args)
    argv = calls[1][1]
    assert argv[argv.index("--verbosity") + 1] == "4"


def test_context_override_keeps_reasoning_budget(inputs, tmp_path, monkeypatch):
    digest = hybrid.seal(**inputs)["manifest_sha256"]
    server = tmp_path / "server"
    server.touch(mode=0o700)
    calls = []
    monkeypatch.setattr(hybrid.os, "execve", lambda *args: calls.append(args))
    args = (inputs["model"], digest, server, 8125, "long-chat")
    hybrid.serve(*args, ctx_size=8192)
    cmd = calls[0][1]
    assert cmd[cmd.index("--ctx-size") + 1] == "8192"
    assert cmd[cmd.index("--reasoning-budget") + 1] == "512"
    for invalid in (0, -1, True, 2**31):
        with pytest.raises(ValueError, match="context size"):
            hybrid.serve(*args, ctx_size=invalid)
    assert len(calls) == 1


def test_reasoning_budget_override(inputs, tmp_path, monkeypatch):
    digest = hybrid.seal(**inputs)["manifest_sha256"]
    server = tmp_path / "server"
    server.touch(mode=0o700)
    calls = []
    monkeypatch.setattr(hybrid.os, "execve", lambda *args: calls.append(args))
    args = (inputs["model"], digest, server, 8091, "hybrid")
    for budget in (-1, 0, 2048):
        hybrid.serve(*args, reasoning_budget=budget)
        cmd = calls[-1][1]
        assert cmd[cmd.index("--reasoning-budget") + 1] == str(budget)
    for budget in (-2, 2**31):
        with pytest.raises(ValueError, match="reasoning budget"):
            hybrid.serve(*args, reasoning_budget=budget)
    assert len(calls) == 3


def test_chat_ui_is_opt_in_and_only_mounts_a_built_directory(inputs, tmp_path, monkeypatch):
    digest = hybrid.seal(**inputs)["manifest_sha256"]
    server = tmp_path / "server"
    server.touch(mode=0o700)
    calls = []
    monkeypatch.setattr(hybrid.os, "execve", lambda *args: calls.append(args))
    args = (inputs["model"], digest, server, 8091, "hybrid")
    ui = tmp_path / "dist"
    ui.mkdir()
    (ui / "index.html").write_text("<html></html>")
    with pytest.raises(ValueError, match="llama-ui"):
        hybrid.serve(*args, chat_ui=ui)
    (ui / "_app" / "immutable").mkdir(parents=True)
    hybrid.serve(*args, decode_threads=2, chat_ui=ui)
    assert calls[0][1][-4:] == ["--threads-batch", "8", "--path", str(ui.resolve())]
    (ui / "outside").symlink_to(server)
    with pytest.raises(ValueError, match="symlinks"):
        hybrid.serve(*args, chat_ui=ui)
    assert len(calls) == 1


def test_hot_rows_bound_to_payload_runtime_and_total_size(inputs, tmp_path, monkeypatch):
    import struct

    hot = tmp_path / "rows.bin"
    blob = struct.pack("<8sII", b"RQ4HOT01", 1, 0) + bytes(256)
    hot.write_bytes(blob)
    model = tmp_path / "with_rows"
    opts = {**inputs, "model": model, "hot": hot, "hot_digest": hybrid._sha(blob)}
    lock = hybrid.seal(**opts)
    size = sum(p.stat().st_size for p in model.rglob("*") if p.is_file())
    assert size == lock["artifact_bytes"]
    env = hybrid.verify(model, lock["manifest_sha256"])
    assert env["RQ4_HOT_FILE"] == str((model / "hot.bin").resolve())
    lib = tmp_path / "libllama.dylib"
    lib.write_bytes(b"old")
    with pytest.raises(ValueError, match="lacks"):
        hybrid.check_runtime(tmp_path / "server", env)
    lib.write_bytes(b"RQ4_HOT_FILE")
    hybrid.check_runtime(tmp_path / "server", env)
    with monkeypatch.context() as local:
        # The decimal limit is itself encoded in the manifest. Account for
        # the shorter value in this tiny fixture when testing a one-byte miss.
        local.setattr(hybrid, "LIMIT", size - 1 - (len(str(hybrid.LIMIT)) - len(str(size))))
        with pytest.raises(ValueError, match="budget"):
            hybrid.seal(**{**opts, "model": tmp_path / "too_big"})
    hot.write_bytes(blob[:-1] + b"1")
    with pytest.raises(ValueError, match="checksum"):
        hybrid.verify(model, lock["manifest_sha256"])
