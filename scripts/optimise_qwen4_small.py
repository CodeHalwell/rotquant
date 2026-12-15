"""Package and measure a complete low-bit Qwen4 text checkpoint, with disk-backed PLE."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_small_body as body
from scripts import qwen4_small_table as table
from scripts.audit_qwen4_moe import MODEL, REVISION
from scripts.optimise_qwen4_full import _Adapter
from scripts.optimise_qwen4_prefix import Source, sha, write
from scripts.qwen4_full_context import build
from scripts.qwen4_full_metrics import evaluate
from scripts.qwen4_small_fit import FORMAT
from scripts.qwen4_small_runtime import SplitMoE, set_book_gains

JOINT_FORMAT = "qwen4-split-lloyd-route9-ple7-v1"
PLE_FORMAT = "qwen4-split-lloyd-ple-v1"
RESIDUAL_FORMAT = "qwen4-split-lloyd-route9-v1"
LOCK = "01f5eb617c906fe824b70df337a467c1373e5aacf6df153d15193999c85099a9"


def _read(path):
    return json.loads(path.read_bytes())


def _link_tree(src, dst):
    if src.is_symlink():
        raise ValueError("Unexpected link")
    dst.mkdir()
    for p in sorted(src.iterdir()):
        if not p.is_file() or p.is_symlink():
            raise ValueError("Expected flat weight directory")
        os.link(p, dst / p.name)


def _bind(cache, trial, baseline):
    if sha(baseline / "lock.json") != LOCK:
        raise ValueError("Wrong teacher lock")
    reference = _read(baseline / "lock.json")
    source = Source(cache)
    recipe = _read(trial / "recipe.json")
    if (
        not source.digest
        == reference["source_sha256"]
        == recipe["source_sha256"]
        == recipe["body"]["source_sha256"]
    ):
        raise ValueError("Source changed from the reference run")
    if recipe["format"] != FORMAT or len(recipe["layers"]) != 40:
        raise ValueError("Incomplete calibration")
    if source.records != reference["records"] or sha(cache / "tokenizer.json") != prep.TOKENIZER:
        raise ValueError("Wrong scoring windows or tokenizer")
    if sha(baseline / "teacher.safetensors") != reference["teacher"]["sha256"]:
        raise ValueError("Wrong reference scores")
    return recipe, source


def _layer_manifest(trial, out, layers):
    info = []
    for i, record in enumerate(layers):
        name = f"layer{i:02}.safetensors"
        path = trial / name
        if (name, path.stat().st_size) != (record["name"], record["bytes"]) or path.is_symlink():
            raise ValueError("Layer file mismatch")
        os.link(path, out / name)
        info.append({k: record[k] for k in ("name", "bytes", "sha256")})
    return info


def _materialize(source, trial, root, recipe):
    aux = trial.parent / "aux"
    spec = recipe["spec"]
    _link_tree(aux / spec["body"], root / "body")
    _link_tree(aux / spec["table"], root / "ngram")
    table.verify_sources(source.root, root / "ngram", recipe["table"]["manifest_sha256"])
    os.link(source.root / "tokenizer.json", root / "tokenizer.json")
    meta = {
        "format": FORMAT,
        "model": MODEL,
        "revision": REVISION,
        "config": source.config,
        "source_sha256": source.digest,
        "layers": _layer_manifest(trial, root, recipe["layers"]),
        **{key: recipe[key] for key in ("spec", "counts", "body", "table")},
        "tokenizer_sha256": prep.TOKENIZER,
    }
    digest = write(root / "manifest.json", meta)
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if size > spec["target"]:
        raise ValueError("Complete checkpoint exceeds budget")
    return {
        "manifest_sha256": digest,
        "artifact_bytes": size,
        "recipe_sha256": sha(trial / "recipe.json"),
        "teacher_lock": LOCK,
    }


def seal(cache, trial, baseline):
    recipe, source = _bind(cache, trial, baseline)
    if (trial / "model").exists():
        raise FileExistsError(trial / "model")
    with tempfile.TemporaryDirectory(dir=trial) as stage:
        path = Path(stage) / "model"
        path.mkdir()
        lock = _materialize(source, trial, path, recipe)
        path.rename(trial / "model")
    digest = write(trial / "lock.json", lock)
    print("sealed", digest, lock["artifact_bytes"], flush=True)
    return digest


def _check_model(root, digest):
    if sha(root / "manifest.json") != digest:
        raise ValueError("Unexpected manifest checksum")
    meta = _read(root / "manifest.json")
    if (meta["model"], meta["revision"]) != (MODEL, REVISION) or meta["format"] not in (
        FORMAT,
        RESIDUAL_FORMAT,
        PLE_FORMAT,
        JOINT_FORMAT,
    ):
        raise ValueError("Wrong model or format")
    if ("route_residual" in meta) != (meta["format"] in (RESIDUAL_FORMAT, JOINT_FORMAT)):
        raise ValueError("Inconsistent routed correction format")
    if ("ple_recovery" in meta) != (meta["format"] in (PLE_FORMAT, JOINT_FORMAT)):
        raise ValueError("Inconsistent n-gram correction format")
    names = [r["name"] for r in meta["layers"]]
    if (
        names != [f"layer{i:02}.safetensors" for i in range(40)]
        or sha(root / "tokenizer.json") != prep.TOKENIZER
    ):
        raise ValueError("Incomplete text model")
    return meta


def _load_layer(root, record, device, offload):
    path = root / record["name"]
    if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
        raise ValueError("Layer checksum mismatch")
    return SplitMoE(load_file(path), device, offload=offload)


def placement(layers, free_bytes):
    """Reserve room for the FP32 body, protected branches, logits and staging."""
    available = max(0, free_bytes - 12_400_000_000)
    for i, layer in enumerate(layers):
        available -= layer["bytes"]
        if available < 0:
            return i
    return len(layers)


@torch.inference_mode()
def load_model(root, manifest_sha256, device="cuda", cache_rows=65536):
    """Standalone reload. No teacher, calibration data, or original weights needed."""
    root = Path(root)
    meta = _check_model(root, manifest_sha256)
    state = body.load_body(root / "body", meta["body"]["manifest_sha256"], device)
    print("unpacked body", flush=True)
    lookup = table.load_table(root / "ngram", meta["table"]["manifest_sha256"], device, cache_rows)
    if "ple_recovery" in meta:
        from scripts.qwen4_ple_screen import install as recover_table

        lookup = recover_table(root, lookup, meta["ple_recovery"])
    print("mapped", lookup.host_nbytes, flush=True)
    torch.cuda.empty_cache()
    count = placement(meta["layers"], torch.cuda.mem_get_info(device)[0])
    print("resident branches", count, flush=True)
    branches = []
    for i, record in enumerate(meta["layers"]):
        branches.append(_load_layer(root, record, device, i >= count))
        if i % 10 == 9:
            print("loaded", i + 1, flush=True)
    if "expert_gains" in meta:
        set_book_gains(branches, meta["expert_gains"])
    if "route_residual" in meta:
        from scripts.qwen4_route_patch import install

        install(root, branches, meta["route_residual"])
    model = build(meta["config"], state, [_Adapter(b) for b in branches], lookup, device=device)
    return model, branches, lookup


def _inputs(trial, baseline, digest):
    if sha(trial / "lock.json") != digest or sha(baseline / "lock.json") != LOCK:
        raise ValueError("Expected a frozen selection and teacher")
    lock = _read(trial / "lock.json")
    ref = _read(baseline / "lock.json")
    teacher = baseline / "teacher.safetensors"
    if sha(teacher) != ref["teacher"]["sha256"] or lock["teacher_lock"] != LOCK:
        raise ValueError("Wrong teacher")
    docs = [torch.tensor(r["ids"], device="cuda") for r in ref["records"]]
    return lock, docs, load_file(teacher)


@torch.inference_mode()
def measure(trial, baseline, output, digest, confirm=None):
    lock, docs, reference = _inputs(trial, baseline, digest)
    before = torch.cuda.memory_allocated()
    model, branches, lookup = load_model(trial / "model", lock["manifest_sha256"])
    resident = torch.cuda.memory_allocated() - before
    print("resident", resident, flush=True)
    report = evaluate(model, docs[8:], reference, branches, output, docs[0])
    receipt = {
        "lock_sha256": digest,
        "report_sha256": sha(output / "report.json"),
        "resident_bytes": resident,
        "offloaded_layers": sum(bool(getattr(b, "host_nbytes", 0)) for b in branches),
        "offloaded_expert_bytes": sum(getattr(b, "host_nbytes", 0) for b in branches),
        "expert_and_shared_gpu_bytes": sum(b.nbytes for b in branches),
        "table_mapped_bytes": lookup.host_nbytes,
        "table_device_bytes": lookup.nbytes,
        "cache": lookup.counters,
    }
    print(
        "measured",
        report["quality"]["ppl"],
        report["timing"]["median_decode_tokens_per_second"],
        flush=True,
    )
    if confirm:
        from scripts.qwen4_confirm import score

        result = score(model, branches, confirm, output / "confirm")
        meta = _read(trial / "model/manifest.json")
        if result["source_sha256"] != meta["source_sha256"]:
            raise ValueError("Confirmation used a different teacher")
        receipt["confirm_sha256"] = sha(output / "confirm" / "quality.json")
    print("receipt", write(output / "receipt.json", receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--confirm", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cache", type=Path)
    mode.add_argument("--lock-sha256")
    args = parser.parse_args()
    digest = args.lock_sha256 or seal(args.cache, args.trial, args.baseline)
    measure(args.trial, args.baseline, args.output, digest, args.confirm)
