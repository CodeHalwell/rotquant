"""Seal, verify or serve the Qwen4 UD-IQ1_S backbone and a RotQuant PLE table.

Pass --digest as the SHA-256 of the sealed model's manifest.json. The adjacent
<model>.lock.json records this pin and counts logical bytes, including any
hard-linked shards and every byte of the GGUF. No external body cache is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from scripts import qwen4_hybrid_backbone as backbone_io
from scripts import qwen4_serve as serving
from scripts import qwen4_small_table as table

LIMIT = 15_000_000_000
FORMAT = "rotquant-qwen4-hybrid-v1"
GGUF = "backbone.gguf"
MANIFEST = "manifest.json"
HOT = "hot.bin"
# Changing only the 64-byte n-gram binding must reproduce this exact file
# when the original UD-IQ1_S hybrid's binding is substituted.
BASE_TABLE = "87bf52f4633a2a2c1887b4ceea29d7d174673bb95fb563f7e74fae7d38f31c97"
BASE_BACKBONE = "d0e23193d1517f99b71e000153898df0e047a2b4834497f303f06bd51f9ae5e3"
# Same binding, with only the Q4_K output scales calibrated on the 64 training windows.
FITTED_BACKBONE = "ac231e10a1184d39f05a86eb0607b2bc074a400bd6c031c90bce45029d1c3679"
BACKBONE_BYTES = 9_265_292_384


def _encode(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _backbone(path, digest, binding, *, profile=None):
    allowed = {BASE_BACKBONE, FITTED_BACKBONE}
    length = BACKBONE_BYTES
    if profile is not None:
        from scripts import qwen4_trellis_recover as recovery

        length += recovery.extra_bytes(profile)
        allowed = {recovery.PROFILES[profile]}
    if serving._file(path) != length:
        raise ValueError("Wrong hybrid GGUF size")
    with path.open("rb") as src:
        header = src.read(12 << 20)
        pos = backbone_io._pin_offset(header)
        if header[pos : pos + 64] != binding.encode():
            raise ValueError("GGUF n-gram binding does not match the table")
        actual = hashlib.sha256(header)
        original = actual
        if binding != BASE_TABLE:
            original = hashlib.sha256(header[:pos] + BASE_TABLE.encode() + header[pos + 64 :])
        for block in iter(lambda: src.read(8 << 20), b""):
            actual.update(block)
            if original is not actual:
                original.update(block)
    if actual.hexdigest() != digest or original.hexdigest() not in allowed:
        raise ValueError("Wrong GGUF checksum or unexpected hybrid backbone")


def _inventory(folder, digest):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected an ordinary n-gram directory")
    serving._file(folder / MANIFEST)
    config, parts = table._manifest(folder, digest)
    expected = {MANIFEST} | {f"{p['part']:03d}-{p['sha256']}.safetensors" for p in parts}
    serving._contents(folder, expected)
    return config, parts


def _table(folder, digest):
    config, parts = _inventory(folder, digest)
    layout = config["layout"]
    size = serving._file(folder / MANIFEST)
    for record, bits in zip(parts, layout["bits"], strict=True):
        path = table._verified_path(folder, config, record)
        table._mapped(path, bits)
        size += record["bytes"]
    return size


def _manifest(backbone_digest, table_digest, table_bytes, hot=None):
    meta = {
        "format": FORMAT,
        "backbone": {"sha256": backbone_digest, "bytes": BACKBONE_BYTES},
        "table": {"manifest_sha256": table_digest, "artifact_bytes": table_bytes},
        "budget": LIMIT,
    }
    if hot is not None:
        meta["hot"] = hot
    return _encode(meta)


def _hot(path, digest):
    from scripts.qwen4_recovery_hot import verify as verify_hot

    serving._file(path)
    return verify_hot(path, digest)


def check_runtime(exe, env):
    if "RQ4_DENSE17" in env:
        from scripts.qwen4_dense17 import LAYOUT as dense_layout
        from scripts.qwen4_dense17 import MIXED, TRELLIS

        library = exe.resolve().parent / "libllama.dylib"
        expected = MIXED if env["RQ4_DENSE17"] == "mixed" else dense_layout
        if env["RQ4_DENSE17"].startswith("trellis"):
            if env["RQ4_DENSE17"] not in {"trellis8", "trellis10", "trellis12"} or (
                "RQ4_HOT_FILE" in env or "RQ4_SPARSE_PLE" in env
            ):
                raise ValueError("Invalid trellis runtime settings")
            expected = TRELLIS
        binary = library.read_bytes()
        if expected.encode() not in binary:
            raise ValueError("Rebuild the Qwen4 runtime for dense vector PLE support")
        if "RQ4_OUTPUT_BIAS" in env and b"rq4_output_bias" not in binary:
            raise ValueError("Rebuild the Qwen4 runtime for output bias support")
        if "RQ4_CONFIDENCE" in env and b"rq4_output_confidence_v1" not in binary:
            raise ValueError("Rebuild the Qwen4 runtime for confidence calibration")
    if "RQ4_SPARSE_PLE" in env:
        from scripts.qwen4_sparse_ple import LAYOUT, LAYOUT_V2

        library = exe.resolve().parent / "libllama.dylib"
        layout = LAYOUT_V2 if env["RQ4_SPARSE_PLE"] == "2" else LAYOUT
        if layout.encode() not in library.read_bytes():
            raise ValueError("Rebuild the Qwen4 runtime for sparse PLE support")
    if "RQ4_HOT_FILE" in env:
        library = exe.resolve().parent / "libllama.dylib"
        if b"RQ4_HOT_FILE" not in library.read_bytes():
            raise ValueError("This llama.cpp build lacks BF16 hot row support")


def _size(raw, table_bytes):
    total = len(raw) + BACKBONE_BYTES + table_bytes
    if total > LIMIT:
        raise ValueError(f"Hybrid model exceeds the {LIMIT} byte budget")
    return total


def verify(model: Path, digest: str) -> dict[str, str]:
    """Verify the complete sealed file set, then return the runtime bindings."""
    model = Path(model)
    serving._file(model / MANIFEST)
    raw = (model / MANIFEST).read_bytes()
    if _sha(raw) != digest:
        raise ValueError("Wrong hybrid model manifest checksum")
    meta = json.loads(raw)
    if meta.get("format") != FORMAT:
        from scripts import qwen4_dense17, qwen4_sparse_ple

        if meta.get("format") == qwen4_dense17.FORMAT:
            return qwen4_dense17.verify(model, raw)

        if meta.get("format") == qwen4_sparse_ple.FORMAT:
            return qwen4_sparse_ple.verify(model, raw)
        raise ValueError("Unknown hybrid format")
    expected = {MANIFEST, GGUF, "ngram"}
    if "hot" in meta:
        expected.add(HOT)
    serving._contents(model, expected)
    gguf = backbone_io._valid(meta["backbone"]["sha256"])
    binding = backbone_io._valid(meta["table"]["manifest_sha256"])
    folder = model / "ngram"
    size = _table(folder, binding)
    hot = _hot(model / HOT, meta["hot"]["sha256"]) if "hot" in meta else None
    if raw != _manifest(gguf, binding, size, hot):
        raise ValueError("Hybrid manifest does not match the complete artifact")
    _size(raw, size + (hot["bytes"] if hot else 0))
    _backbone(model / GGUF, gguf, binding)
    env = {"RQ4_NGRAM_DIR": str(folder.resolve()), "RQ4_NGRAM_SHA256": binding}
    if hot:
        env["RQ4_HOT_FILE"] = str((model / HOT).resolve())
    return env


def _stage(stage, backbone, backbone_digest, source, table_digest, hot, hot_digest):
    """Build in a private directory. Read source hard links without modifying them."""
    serving._file(backbone)
    _inventory(source, table_digest)
    folder = stage / "ngram"
    folder.mkdir()
    for src in source.iterdir():
        os.link(src, folder / src.name)
    table_bytes = sum(serving._file(p) for p in folder.iterdir())
    _size(_manifest(backbone_digest, table_digest, table_bytes), table_bytes)
    with backbone.open("rb") as stream:
        header = stream.read(12 << 20)
    pos = backbone_io._pin_offset(header)
    if header[pos : pos + 64] == table_digest.encode():
        os.link(backbone, stage / GGUF)
    else:
        result = backbone_io.retarget(backbone, stage / GGUF, table_digest, backbone_digest)
        backbone_digest = result["sha256"]
    extra = None
    if hot is not None:
        extra = _hot(hot, hot_digest)
        os.link(hot, stage / HOT)
    raw = _manifest(backbone_digest, table_digest, table_bytes, extra)
    (stage / MANIFEST).write_bytes(raw)
    digest = _sha(raw)
    verify(stage, digest)
    total = _size(raw, table_bytes + (extra["bytes"] if extra else 0))
    return {"manifest_sha256": digest, "artifact_bytes": total}


def seal(
    model: Path,
    table: Path,
    table_digest: str,
    backbone: Path,
    backbone_digest: str,
    hot: Path | None = None,
    hot_digest: str | None = None,
):
    """Seal a fresh variant, or add the table beside a single pre-extracted GGUF."""
    model, source, backbone = map(Path, (model, table, backbone))
    lock = model.with_name(model.name + ".lock.json")
    backbone_io._fresh(lock)
    for pin in (table_digest, backbone_digest):
        backbone_io._valid(pin)
    existing = model.exists()
    if (hot is None) != (hot_digest is None) or (existing and hot is not None):
        raise ValueError("Hot rows require a payload, its SHA-256 and a fresh model directory")
    if model.is_symlink() or model.resolve().is_relative_to(source.resolve()):
        raise ValueError("Expected an independent hybrid model directory")
    if existing:
        serving._contents(model, {GGUF})
        if not backbone.samefile(model / GGUF):
            raise ValueError("Existing backbone differs from source")
    with tempfile.TemporaryDirectory(dir=model.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        receipt = _stage(stage, backbone, backbone_digest, source, table_digest, hot, hot_digest)
        if existing:
            if not (stage / GGUF).samefile(model / GGUF):
                raise ValueError("Use a fresh output directory to retarget an existing backbone")
            serving._contents(model, {GGUF})
            (stage / "ngram").rename(model / "ngram")
            os.link(stage / MANIFEST, model / MANIFEST)
        else:
            backbone_io._fresh(model)
            stage.rename(model)
        with lock.open("xb") as out:
            out.write(_encode(receipt))
    return receipt


def serve(
    model: Path,
    digest: str,
    server: Path,
    port: int,
    alias: str,
    decode_threads: int = 8,
    chat_ui: Path | None = None,
    reasoning_budget: int = 512,
    ctx_size: int = 2048,
):
    """Replace this process with the custom localhost-only Metal server."""
    if not 0 < port < 65536 or not alias.strip():
        raise ValueError("Expected a valid port and alias")
    if not 1 <= decode_threads <= 8:
        raise ValueError("Expected one to eight decode threads")
    if type(ctx_size) is not int or not 1 <= ctx_size <= 2**31 - 1:
        raise ValueError("Expected a positive int32 context size")
    if not -1 <= reasoning_budget <= 2**31 - 1:
        raise ValueError("Expected a reasoning budget of -1 or a non-negative int32")
    # --path exposes the whole directory. Accept a built UI only, never the
    # project, model directory, or links out of the static asset tree.
    if chat_ui is not None and (
        chat_ui.is_symlink()
        or not (chat_ui / "index.html").is_file()
        or not (chat_ui / "_app" / "immutable").is_dir()
        or any(path.is_symlink() for path in chat_ui.rglob("*"))
    ):
        raise ValueError("Expected a llama-ui dist directory without symlinks")
    serving._file(server)
    if not os.access(server, os.X_OK):
        raise ValueError("Expected an executable custom llama-server")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "RQ4_"))}
    env.update(verify(model, digest))
    check_runtime(server, env)
    exe = str(server.resolve())
    args = [
        exe,
        "--model",
        str((model / GGUF).resolve()),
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
        str(ctx_size),
        "--batch-size",
        "128",
        "--ubatch-size",
        "128",
        "--no-warmup",
        "--no-context-shift",
        "--reasoning-budget",
        str(reasoning_budget),
        "--threads",
        str(decode_threads),
        "-ngl",
        "99",
        "--device",
        "MTL0",
    ]
    if env.get("ROTQUANT_STUDIO_MEMORY_LOG") == "1":
        args.extend(["--verbosity", "4"])
    if decode_threads != 8:
        args.extend(["--threads-batch", "8"])
    if chat_ui is not None:
        args.extend(["--path", str(chat_ui.resolve())])
    print(f"Verified hybrid model. Starting {alias} on 127.0.0.1:{port}", flush=True)
    os.execve(exe, args, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("seal")
    build.add_argument("--hot", type=Path)
    build.add_argument("--hot-digest")
    for name in ("table", "backbone"):
        build.add_argument("--" + name, type=Path, required=True)
        build.add_argument("--" + name + "-digest", required=True)
    check, start = commands.add_parser("verify"), commands.add_parser("serve")
    for command in (build, check, start):
        command.add_argument("--model", required=True, type=Path)
    for command in (check, start):
        command.add_argument("--digest", required=True)
    start.add_argument("--server", required=True, type=Path)
    start.add_argument("--port", required=True, type=int)
    start.add_argument("--alias", required=True)
    start.add_argument(
        "--ctx-size",
        type=int,
        default=2048,
        help="Total tokens for chat history, reasoning and reply (default 2048)",
    )
    start.add_argument(
        "--reasoning-budget",
        type=int,
        default=512,
        help="Default thinking tokens per response (Low is 512, Max is -1)",
    )
    start.add_argument(
        "--chat-ui", type=Path, help="Serve a local llama-ui dist directory on loopback"
    )
    start.add_argument(
        "--decode-threads", type=int, default=8, help="Keep prompt processing at eight threads"
    )
    args = vars(parser.parse_args())
    action = {"serve": serve, "seal": seal, "verify": verify}[args.pop("command")]
    print(json.dumps(action(**args)))


if __name__ == "__main__":
    main()
