"""Fresh paired Qwen4 evaluation. See docs/qwen4_fidelity.md for the three stages."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from rotquant.eval.holdouts import claim_holdout, require_reservation
from scripts import qwen4_fidelity as fidelity
from scripts import qwen4_fidelity_controls as controls
from scripts import qwen4_hybrid_teacher as replay
from scripts import qwen4_recovery_blind as blind
from scripts import qwen4_recovery_eval as ev
from scripts import qwen4_unseen as unseen
from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_confirm import _digest

_FORMAT = "qwen4-fresh-fidelity-v1"
_DOCS = blind.DOCUMENTS["final"]
_SOURCE = ev.ref.speed.SOURCE


def _windows(args):
    """Rebuild the earlier blind split using full, pre-truncation spans as exclusions."""
    shard = re.fullmatch(r"c4-train\.(\d{5})-of-01024.json.gz", args.prefix.name)
    if not shard or not 517 <= int(shard[1]) < 1024:
        raise ValueError("Expected a new English C4 shard after 00516")
    if args.prefix.stat().st_size != 8 << 20 or sha(args.prefix) != args.prefix_sha256:
        raise ValueError("Wrong C4 prefix length or digest")
    state = blind._history(args.inputs, args.tokenizer, args.previous, args.held, None)
    _, train_urls, train_spans = blind._training(args.held, state[1])
    data = blind._data()
    for split in blind.DOCUMENTS:
        rows, _ = blind._select(
            split, data._prefix(args.held, split), state, train_urls, train_spans
        )
        data._validate(rows, split)
    prior = [_digest(ids[: data.WIDTH]) for ids in state[2].values()]
    text = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(args.prefix.read_bytes())
    lines = text.split(b"\n")[:-1]
    rows, rejected = blind._select("final", lines, state, train_urls, train_spans, first=0)
    return rows, {
        "dataset": "allenai/c4",
        "revision": data.base.fresh.C4_REVISION,
        "shard": "en/" + args.prefix.name,
        "prefix_sha256": args.prefix_sha256,
        "previous_blind_sha256": blind.RECORDS,
        "frequency_training": blind.TRAIN,
        "rejected": rejected,
        "prior_windows": prior,
        "document_keys": [_digest(json.loads(lines[r["row"]])["url"]) for r in rows],
    }


def _deployment(args, digest):
    if args.bridge is not None:
        if sys.byteorder != "little":
            raise RuntimeError("Native bridge needs a little-endian host")
        return ev._identity(args.model, digest, args.bridge, "hybrid")
    env = replay.hybrid.verify(args.model, digest)
    return (
        {
            "kind": "hybrid-teacher",
            "table_encoding": replay.table_encoding(env),
            "manifest_sha256": digest,
            "artifact_bytes": sum(p.stat().st_size for p in args.model.rglob("*") if p.is_file()),
            "ggml_sha256": sha(args.ggml),
            "torch": str(torch.__version__),
        },
        None,
        None,
    )


def prepare(args):
    # Pin the candidate, budget and scoring engine before obtaining the test rows.
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    # Fail before reading multi-GB model files if the worker bundle is incomplete.
    unseen.prior_source_rows()
    identity, _, _ = _deployment(args, args.digest)
    if not 0 < identity["artifact_bytes"] <= args.limit_bytes <= ev.LIMIT:
        raise ValueError("Candidate exceeds budget or invalid limit")
    stock = controls.pins(getattr(args, "stock_shards", None))
    rows, history = _windows(args)
    lock = {
        "format": _FORMAT,
        "identity": identity,
        "control_inputs": stock,
        "limit_bytes": args.limit_bytes,
        "strict_limit_percent": 2.0,
        "source_sha256": _SOURCE,
        "top_k": fidelity.K,
        "history": history,
        "records_sha256": _digest(rows),
        "records": rows,
    }
    args.output.mkdir(parents=True)
    # Reserve source documents before any teacher work. At scoring time also
    # claim actual token windows to catch mirrors and replays of a copied lock.
    lock["reservation"] = claim_holdout(
        args.ledger, development=(), confirmation=history["document_keys"], run_id=_digest(lock)
    )
    if not lock["reservation"]["fresh"]:
        raise ValueError("Spent Qwen4 source documents. Freeze a new shard")
    return write(args.output / "lock.json", lock)


def _read(path, digest):
    if path.is_symlink() or sha(path) != digest:
        raise ValueError(f"Wrong pinned receipt: {path.name}")
    return json.loads(path.read_bytes())


def _locked(args):
    lock = _read(args.lock, args.pin)
    rows = lock["records"]
    reservation = lock["reservation"]
    if (
        lock["format"] != _FORMAT
        or lock["source_sha256"] != _SOURCE
        or lock["top_k"] != fidelity.K
        or lock["strict_limit_percent"] != 2.0
        or not 0 < lock["identity"]["artifact_bytes"] <= lock["limit_bytes"] <= ev.LIMIT
        or lock["history"]["previous_blind_sha256"] != blind.RECORDS
        or reservation["fresh"] is not True
        or reservation["documents"] != _DOCS
        or reservation["run_id"] != _digest({k: v for k, v in lock.items() if k != "reservation"})
        or _digest(rows) != lock["records_sha256"]
        or len(rows) != _DOCS
        or not all(blind.original.base.fresh._valid(r) and r["split"] == "test" for r in rows)
        or [r["row"] for r in rows] != sorted({r["row"] for r in rows})
        or len({tuple(r["ids"]) for r in rows}) != _DOCS
    ):
        raise ValueError("Wrong Qwen4 lock, protocol or ordered holdout")
    return lock, ev.ref._inputs(rows)


def _stream(source, ids):
    if source.digest != _SOURCE or source.layers != 40:
        raise ValueError("Wrong Qwen4 source or layer count")
    docs, hidden = source.inputs("test")
    if not torch.equal(ids, torch.stack(docs).cpu()):
        raise ValueError("Source and frozen input IDs differ")
    for layer in range(source.layers):
        hidden = ev.ref._advance(source, layer, docs, hidden)
        print("layer", layer + 1, flush=True)
    return docs, hidden


def _contract(pin):
    return {
        "lock_sha256": pin,
        "source_sha256": _SOURCE,
        "role": "BF16 streamed FP32 teacher",
        "targets": _DOCS * (ev.stock.WIDTH - 1),
    }


@contextmanager
def _timed(ids, *, streamed):
    """Include loading, teacher-forced replay and per-document logit metrics."""
    gpu = streamed and torch.cuda.is_initialized()
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    record = {}
    start = time.perf_counter()
    yield record
    if gpu:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    targets = ids.size(0) * (ids.size(1) - 1)
    record.update(
        elapsed_seconds=elapsed,
        targets=targets,
        scored_targets_per_second=targets / elapsed,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else None,
    )


@torch.inference_mode()
def teacher(args):
    lock, ids = _locked(args)
    args.output.mkdir(parents=True)
    rows = lock["records"]
    device = torch.cuda.get_device_name()
    with _timed(ids, streamed=True) as timing:
        source = ev.ref.teacher.expanded_source(args.cache, rows)
        docs, hidden = _stream(source, ids)
        ref = fidelity.Reference()
        nll, _ = ev.ref.teacher._losses(source, hidden, docs, rows, observe=ref.observe)
    path = args.output / "teacher.safetensors"
    save_file(ref.finish(ids, nll), path)
    return write(
        args.output / "manifest.json",
        {
            **_contract(args.pin),
            "scores_sha256": sha(path),
            "torch": str(torch.__version__),
            "device": device,
            "timing": timing,
        },
    )


def _comparisons(args, lock, ids, paired, body, env):
    pins = lock.get("control_inputs")
    absent = {"status": "absent", "reason": "No original UD-IQ1_S projection supplied"}
    results = {"inputs": pins, "uncalibrated": absent, "stock": absent}
    with _timed(ids, streamed=args.bridge is None) as timing:
        if args.bridge is not None:
            tokens = args.output / "tokens.bin"
            nll = ev._native(
                args.bridge, body, ids, tokens, args.output, env, observe=paired.observe
            )
        else:
            digest = lock["identity"]["manifest_sha256"]
            source = replay.HybridSource(args.cache, args.model, digest, args.ggml, lock["records"])
            docs, hidden = _stream(source, ids)
            nll = replay.losses(source, hidden, docs, observe=paired.observe)
    if not pins:
        return nll, results, timing

    def record(name, control, scores, **extra):
        results[name] = {
            "status": "scored",
            "quality": control.finish(scores),
            "candidate_vs_control": ev.metrics._paired(scores, nll),
            **extra,
        }

    paths = [args.stock_shards / item["name"] for item in pins["shards"]]
    first = controls.bb._reader(paths[0])
    raw = fidelity.Comparison(paired.teacher, ids)
    if args.bridge is not None:
        folder = args.output / "uncalibrated"
        folder.mkdir()
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            path = Path(scratch) / "body.gguf"
            controls.native_body(body, first, path)
            scores = ev._native(args.bridge, path, ids, tokens, folder, env, observe=raw.observe)
            record("uncalibrated", raw, scores, body_sha256=sha(path))
    else:
        uncalibrated = controls.without_calibration(source, first)
        scores = replay.losses(uncalibrated, hidden, docs, observe=raw.observe)
        record("uncalibrated", raw, scores)
        del hidden, docs, uncalibrated
    if len(paths) == 1:
        results["stock"] = {"status": "absent", "reason": "No original IQ4_NL table supplied"}
        return nll, results, timing

    stock = fidelity.Comparison(paired.teacher, ids)
    if args.bridge is not None:
        folder = args.output / "stock"
        folder.mkdir()
        try:
            scores = ev._native(
                args.bridge, paths[0], ids, tokens, folder, {}, observe=stock.observe
            )
        except ev.stock.NoNativeLogits:
            # Some older native builds cannot load fused stock tensors. Never
            # silently change runtimes or accept a truncated comparison.
            results["stock"] = {
                "status": "absent",
                "reason": "Native bridge failed on first stock document. See stock/native.log",
            }
            return nll, results, timing
    else:
        stock_source = controls.stock_source(source, first, paths[1])
        del source
        docs, hidden = _stream(stock_source, ids)
        scores = replay.losses(stock_source, hidden, docs, observe=stock.observe)
    record("stock", stock, scores)
    return nll, results, timing


@torch.inference_mode()
def score(args):
    lock, ids = _locked(args)
    require_reservation(
        args.ledger,
        confirmation=lock["history"]["document_keys"],
        run_id=lock["reservation"]["run_id"],
    )
    reference = _read(args.teacher / "manifest.json", args.teacher_sha256)
    path = args.teacher / "teacher.safetensors"
    if any(reference[k] != v for k, v in _contract(args.pin).items()) or (
        path.is_symlink() or sha(path) != reference["scores_sha256"]
    ):
        raise ValueError("Mismatched teacher scores, lock or provenance")
    paired = fidelity.Comparison(load_file(path), ids)
    digest = lock["identity"]["manifest_sha256"]
    identity, env, body = _deployment(args, digest)
    if identity != lock["identity"]:
        raise ValueError("Model or runtime changed after locking")
    if controls.pins(getattr(args, "stock_shards", None)) != lock.get("control_inputs"):
        raise ValueError("Control shards changed after locking")
    if args.bridge is None and (
        args.cache is None
        or reference["device"] != torch.cuda.get_device_name()
        or reference["torch"] != str(torch.__version__)
    ):
        raise ValueError("Streamed replay needs the teacher cache metadata and same runtime")
    args.output.mkdir(parents=True)
    if args.bridge is not None:
        ev.stock._token_map(args.tokenizer, args.output / "tokens.bin")
    holdout = claim_holdout(
        args.ledger,
        development=lock["history"]["prior_windows"],
        confirmation=[_digest(r["ids"]) for r in lock["records"]],
        run_id=args.pin,
    )
    if not holdout["fresh"]:
        raise ValueError("Spent Qwen4 confirmation documents. Freeze a new shard")
    nll, comparisons, timing = _comparisons(args, lock, ids, paired, body, env)
    return write(
        args.output / "report.json",
        {
            "lock_sha256": args.pin,
            "records_sha256": lock["records_sha256"],
            "original": {**reference, "manifest_sha256": args.teacher_sha256},
            "candidate": identity,
            "candidate_timing": timing,
            "reservation": lock["reservation"],
            "holdout": holdout,
            "quality": paired.finish(nll),
            "controls": comparisons,
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for command, required in (
        ("prepare", ("inputs", "tokenizer", "previous", "held", "prefix", "model", "ledger")),
        ("teacher", ("cache", "lock")),
        ("score", ("teacher", "lock", "model", "ledger")),
    ):
        p = sub.add_parser(command)
        for name in (*required, "output"):
            p.add_argument("--" + name, type=Path, required=True)
        if command != "teacher":
            p.add_argument("--stock-shards", type=Path, help="Local pinned Unsloth shard root")
            mode = p.add_mutually_exclusive_group(required=True)
            mode.add_argument("--ggml", type=Path, help="Trellis FP32 replay")
            mode.add_argument("--bridge", type=Path, help="Native Metal score bridge")
        if command == "prepare":
            p.add_argument("--digest", required=True, help="Frozen model manifest SHA-256")
            p.add_argument("--prefix-sha256", required=True)
            p.add_argument("--limit-bytes", type=int, default=ev.LIMIT)
        else:
            p.add_argument("--pin", required=True, help="SHA-256 of lock.json")
        if command == "score":
            p.add_argument("--teacher-sha256", required=True)
            p.add_argument("--cache", type=Path)
            p.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    if args.action == "score" and args.bridge and not args.tokenizer:
        cli.error("native scoring requires --tokenizer")
    action = {"prepare": prepare, "teacher": teacher, "score": score}[args.action]
    print(args.action, action(args), flush=True)


if __name__ == "__main__":
    main()
