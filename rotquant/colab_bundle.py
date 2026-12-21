"""Narrow input and result archives for an isolated dense Colab worker."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path

from . import sdk

_PACKAGE = Path(__file__).resolve().parent
_TOKENIZERS = {
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "vocab.txt",
}
_SUPPORT = _TOKENIZERS | {
    "generation_config.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "merges.txt",
    "processor_config.json",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
}
_OUTPUTS = {"ledger.sqlite3", "status.json", "result.json", "run.log"}


def check_volume_model(name, *, model=None, upload_model=False):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", name):
        raise ValueError("Enter a single model folder name under models/ on the mounted volume")
    if model is not None or upload_model:
        raise ValueError("Choose only one model source for a Colab study")


def _plain(path: Path, *, directory=False):
    if path.is_symlink() or not (path.is_dir() if directory else path.is_file()):
        raise ValueError(
            f"Expected a local {'directory' if directory else 'file'} without links: {path}"
        )
    return path


def _model_files(root: Path, plan: bool):
    _plain(root, directory=True)
    yield _plain(root / "config.json")
    index = root / "model.safetensors.index.json"
    if plan:
        if index.exists():
            yield _plain(index)
        return
    support = {name for name in _SUPPORT if (root / name).exists()}
    if not support.intersection(_TOKENIZERS):
        raise ValueError("Local model is missing its tokenizer")
    for name in sorted(support):
        yield _plain(root / name)
    if (root / "model.safetensors").exists():
        yield _plain(root / "model.safetensors")
        return
    if not index.exists():
        raise ValueError("Local inference requires safetensors")
    yield _plain(index)
    metadata = json.loads(index.read_bytes(), object_pairs_hook=sdk._object)
    mapping = metadata.get("weight_map") if isinstance(metadata, dict) else None
    if (
        not isinstance(mapping, dict)
        or not mapping
        or any(
            not isinstance(n, str) or not re.fullmatch(r"[\w-][\w.-]*\.safetensors", n)
            for n in mapping.values()
        )
    ):
        raise ValueError("Invalid safetensors shard index")
    for name in sorted(set(mapping.values())):
        yield _plain(root / name)


def _corpus(path, scratch, name, *, confirmation=False):
    _plain(path)
    if path.suffix.lower() not in {".txt", ".jsonl"} or path.name.startswith("."):
        raise ValueError("Expected a .txt or .jsonl corpus")
    target = scratch / (name + path.suffix.lower())
    count = 0
    with path.open(encoding="utf-8-sig") as src, target.open("x", encoding="utf-8") as out:
        for line in src:
            if path.suffix.lower() == ".txt":
                out.write(line)
                count += bool(line.strip())
                continue
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=sdk._object)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise TypeError("Expected JSONL text rows")
            split = row.get("split")
            if split in ("test", "long_test") and not confirmation:
                continue
            allowed = ("test", "long_test") if confirmation else ("calibration", "selection")
            if "split" in row and split not in allowed:
                raise ValueError("Unexpected corpus split")
            public = {k: row[k] for k in ("text", "split", "id", "source_row") if k in row}
            print(json.dumps(public, ensure_ascii=False, allow_nan=False), file=out)
            count += 1
    if not count:
        raise ValueError("No eligible documents in corpus")
    return target


def build_bundle(
    path: Path,
    recipe: Path,
    *,
    model=None,
    volume_model=None,
    data=None,
    holdout_data=None,
    confirm=False,
    offline=False,
    plan_only=False,
    upload_model=False,
) -> dict:
    """Build a fresh input ZIP. The caller transfers the ledger separately."""
    path, recipe = Path(path), Path(recipe)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if any(type(v) is not bool for v in (confirm, offline, plan_only, upload_model)):
        raise ValueError("Expected boolean bundle flags")
    if confirm and (plan_only or holdout_data is None):
        raise ValueError("Confirmation requires explicit holdout_data and a study")
    raw = json.loads(_plain(recipe).read_bytes(), object_pairs_hook=sdk._object)
    if not isinstance(raw, dict) or raw.get("format") != sdk.FORMAT:
        raise ValueError("Expected a dense RotQuant recipe")
    if raw.keys() - sdk._FLAGS - sdk._PATHS - {"format", "model", "revision", "settings"}:
        raise ValueError("Unknown recipe fields")
    if any(type(raw.get(k, False)) is not bool for k in sdk._FLAGS):
        raise ValueError("Invalid recipe flags")
    if not plan_only and any(raw.get(k) for k in ("plan_only", "regression_only", "smoke")):
        raise ValueError("A study needs a searchable recipe")
    settings = raw.get("settings", {})
    if not isinstance(settings, dict) or any(
        settings.get(k) is not None for k in ("prior_checkpoint", "reuse_text")
    ):
        raise ValueError("Expected standalone settings without external checkpoint paths")
    settings = {**settings, "target_device": "cuda"}
    sdk._settings(settings.copy(), recipe.parent)
    if volume_model is not None:
        check_volume_model(volume_model, model=model, upload_model=upload_model)
        source = "./model"
    else:
        source = str(model) if model is not None else raw.get("model")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Missing model")
    files = {}
    for folder in (_PACKAGE, _PACKAGE / "eval"):
        _plain(folder, directory=True)
        for entry in sorted(folder.iterdir()):
            if entry.suffix in {".py", ".cu", ".cpp"} and not entry.name.startswith("."):
                files[entry.relative_to(_PACKAGE.parent).as_posix()] = _plain(entry)
    revision = None
    if volume_model is not None:
        offline = True
    elif upload_model:
        local = Path(source).expanduser()
        if model is None:
            local = recipe.parent / local
        for entry in _model_files(local, plan_only):
            files["model/" + entry.name] = entry
        source = "./model"
        offline = offline or raw.get("offline", False)
    else:
        from huggingface_hub.utils import validate_repo_id

        if (
            not re.fullmatch(r"[\w.-]+/[\w.-]+", source)
            or source.startswith(".")
            or Path(source).is_dir()
        ):
            raise ValueError("Local models require upload_model=True or supply a Hub owner/name")
        validate_repo_id(source)
        if source == raw.get("model"):
            revision = raw.get("revision")
            if revision is not None and (not isinstance(revision, str) or not revision.strip()):
                raise ValueError("Invalid model revision")
    config = {
        "format": sdk.FORMAT,
        "model": source,
        "offline": offline,
        "settings": settings,
        "cache_dir": "./cache",
        "output_root": "./results",
        "holdout_ledger": "./ledger.sqlite3",
        "plan_only": plan_only,
        "keep_rejected": raw.get("keep_rejected", False),
    }
    if revision is not None:
        config["revision"] = revision
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        scratch = Path(tmp)
        if volume_model is not None:
            # Bind the exact input selection to the upload digest. The worker
            # inventories the actual model bytes after staging from the mount.
            selection = scratch / "volume-model.json"
            selection.write_text(json.dumps({"name": volume_model, "plan_only": plan_only}))
            files[selection.name] = selection
        if not plan_only:
            if (
                data is None
                and raw.get("data")
                and (model is None or upload_model)
                and volume_model is None
            ):
                data = recipe.parent / Path(raw["data"]).expanduser()
            if data is not None:
                dev = _corpus(Path(data).expanduser(), scratch, "development")
                files["data/" + dev.name] = dev
                config["data"] = "./data/" + dev.name
            elif offline:
                raise ValueError("An offline study requires local development data")
            if confirm:
                target = Path(holdout_data).expanduser()
                folder = target.is_dir()
                if folder:
                    _plain(target, directory=True)
                    batches = sorted(
                        x
                        for x in target.iterdir()
                        if x.suffix.lower() in {".jsonl", ".txt"} and not x.name.startswith(".")
                    )
                    if not batches:
                        raise ValueError("Empty holdout directory")
                else:
                    batches = [target]
                for number, batch in enumerate(batches):
                    batch_file = _corpus(batch, scratch, f"{number:06}", confirmation=True)
                    files["data/confirmation/" + batch_file.name] = batch_file
                config["holdout_data"] = "./data/confirmation" + (
                    "" if folder else "/" + batch_file.name
                )
        payload = json.dumps(config, sort_keys=True, indent=2, allow_nan=False) + "\n"
        archive = scratch / "input.zip"
        # Fixed timestamps let the transfer client identify an exact retry.
        with zipfile.ZipFile(archive, "x") as bundle:
            bundle.writestr(zipfile.ZipInfo("recipe.json"), payload)
            for name, item in files.items():
                entry = zipfile.ZipInfo(name)
                entry.file_size = item.stat().st_size
                if not name.endswith(".safetensors"):
                    entry.compress_type = zipfile.ZIP_DEFLATED
                with item.open("rb") as src, bundle.open(entry, "w") as target:
                    shutil.copyfileobj(src, target, length=1024**2)
        archive.chmod(0o600)
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        model_bytes = sum(p.stat().st_size for n, p in files.items() if n.startswith("model/"))
        os.link(archive, path)
    return {
        "path": str(path),
        "sha256": digest.hexdigest(),
        "bytes": path.stat().st_size,
        "model": source,
        "revision": revision,
        "offline": offline,
        "plan_only": plan_only,
        "confirm": confirm,
        "upload_model": upload_model,
        "model_bytes": model_bytes,
        "files": len(files) + 1,
        "data": config.get("data"),
        "holdout_data": config.get("holdout_data"),
    }


def restore_bundle(path: Path, dest: Path):
    """Restore regular result files into a fresh directory. Treat SQLite as opaque bytes."""
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(_plain(Path(path))) as archive,
        tempfile.TemporaryDirectory(dir=dest.parent) as tmp,
    ):
        stage = Path(tmp) / "output"
        stage.mkdir(mode=0o700)
        seen = set()
        for member in archive.infolist():
            name = member.filename.removesuffix("/")
            parts = name.split("/")
            mode = stat.S_IFMT(member.external_attr >> 16)
            if (
                member.orig_filename != member.filename
                or any(x in {"", ".", ".."} for x in parts)
                or "\\" in name
                or ":" in name
                or not name.isprintable()
                or name.casefold() in seen
                or mode not in (0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG)
                or not (
                    parts[0] == "results"
                    and (len(parts) > 1 or member.is_dir())
                    or name in _OUTPUTS
                    and not member.is_dir()
                )
            ):
                raise ValueError(f"Unsafe result entry: {name!r}")
            seen.add(name.casefold())
            out = stage.joinpath(*parts)
            if member.is_dir():
                out.mkdir(parents=True, exist_ok=True)
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, out.open("xb") as target:
                    shutil.copyfileobj(src, target, length=1024**2)
        if not seen:
            raise ValueError("Empty result archive")
        stage.rename(dest)
    return dest
