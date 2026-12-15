"""Score a pinned native Qwen4 build on fixed independent C4 windows.

Select the checkpoint on development data. Before using the final split, freeze
the chosen model, engine, token map and development receipt with 'lock'.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_full_metrics as metrics
from scripts import qwen4_recovery_data as data
from scripts import qwen4_serve as server
from scripts import qwen4_unsloth as stock
from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_recovery_teacher import ref, save_scores

LIMIT = 15_000_000_000
LIBRARIES = ("llama", "ggml", "ggml-base", "ggml-metal", "ggml-cpu", "ggml-blas", "rotquant_native")
IDENTITY = (
    "role",
    "kind",
    "artifact_bytes",
    "manifest_sha256",
    "body_sha256",
    "bridge_sha256",
    "libraries",
    "tokenizer_sha256",
    "token_map_sha256",
    "gpu_layers",
    "threads",
    "metal_graph",
)


def _inputs(records, split):
    return torch.tensor([r["ids"] for r in data.load(records / split / "records.json", split)])


def _identity(model, digest, bridge, kind, body=None, body_digest=None, metal_graph=False):
    if kind == "hybrid":
        from scripts import qwen4_hybrid

        if body is not None or body_digest is not None or metal_graph:
            raise ValueError("The hybrid package contains the dense body")
        env = qwen4_hybrid.verify(model, digest)
        qwen4_hybrid.check_runtime(bridge, env)
        body = model / "backbone.gguf"
        body_digest = sha(body)
    elif kind == "rotquant":
        if body is None or not body_digest:
            raise ValueError("Expected the verified body cache and its digest")
        spec = server.verify_model(model, digest)
        server._cache(body, body_digest, spec)
        env = {
            "RQ4_MODEL_DIR": str(model.resolve()),
            "RQ4_MANIFEST_SHA256": digest,
            "RQ4_BODY_SHA256": spec["body"],
            "RQ4_PROTECTED_SHA256": spec["protected"],
            "RQ4_METAL_EXPERTS": "1",
        }
        if metal_graph:
            env["RQ4_METAL_GRAPH"] = "1"
    else:
        raise ValueError("Unknown model")
    size = sum(f.stat().st_size for f in model.rglob("*") if f.is_file())
    if not 0 < size <= LIMIT:
        raise ValueError("Exceeds the 15 GB cap")
    libs = {}
    for lib in LIBRARIES:
        binary = bridge.parent / f"lib{lib}.dylib"
        if binary.exists():
            libs[lib] = sha(binary)
    if set(LIBRARIES) != libs.keys():
        raise ValueError("Place the score bridge beside the pinned llama.cpp libraries")
    details = {
        "role": "candidate",
        "kind": kind,
        "artifact_bytes": size,
        "manifest_sha256": digest,
        "body_sha256": body_digest,
        "bridge_sha256": sha(bridge),
        "libraries": libs,
        "tokenizer_sha256": stock.TOKENIZER,
        "token_map_sha256": stock.VOCAB_MAP,
        "metal_graph": metal_graph,
        "gpu_layers": 99,
        "threads": 8,
    }
    return details, env, body


def _read_scores(root, split, role, ids, digest):
    """Verify the complete ordered score matrix before checking runtime identity."""
    path = root / "manifest.json"
    if not digest or sha(path) != digest:
        raise ValueError("Receipt mismatch")
    receipt = json.loads(path.read_bytes())
    scores = root / "scores.safetensors"
    if (
        receipt["role"] != role
        or receipt["split"] != split
        or receipt["records_sha256"] != data.RECORDS[split]
        or receipt["documents"] != data.DOCUMENTS[split]
        or receipt["targets"] != len(ids) * (data.WIDTH - 1)
        or sha(scores) != receipt["scores_sha256"]
    ):
        raise ValueError("Wrong scores, split or target count")
    tensors = load_file(scores)
    if set(tensors) != {"input_ids", "nll"} or tensors["input_ids"].dtype != torch.int64:
        raise ValueError("Expected exactly the token IDs and losses")
    nll = tensors["nll"]
    if not torch.equal(tensors["input_ids"], ids) or (
        nll.dtype != torch.float32
        or nll.shape != (len(ids), data.WIDTH - 1)
        or not nll.isfinite().all()
        or (nll < 0).any()
        or not math.isclose(nll.double().mean().item(), math.log(receipt["ppl"]), abs_tol=1e-10)
    ):
        raise ValueError("Wrong token IDs, loss values or PPL")
    return nll, {**receipt, "receipt_sha256": digest}


def _read(root, split, role, ids, digest):
    nll, receipt = _read_scores(root, split, role, ids, digest)
    if role == "original" and receipt["source_sha256"] != ref.speed.SOURCE:
        raise ValueError("Wrong original")
    if role == "candidate":
        if not 0 < receipt["artifact_bytes"] <= LIMIT:
            raise ValueError("Unexpected model size")
        if (
            not set(IDENTITY) <= receipt.keys()
            or receipt["tokenizer_sha256"] != stock.TOKENIZER
            or receipt["token_map_sha256"] != stock.VOCAB_MAP
            or receipt["libraries"].keys() != set(LIBRARIES)
            or receipt["kind"] not in {"hybrid", "rotquant"}
            or (split != "final" and receipt["selection_sha256"] is not None)
        ):
            raise ValueError("Incomplete or unexpected model identity")
    return nll, receipt


def _decision(split, path, digest, identity):
    if split != "final":
        if path or digest:
            raise ValueError("Use the lock only for the final split")
        return None
    if path is None or digest is None or sha(path) != digest:
        raise ValueError("Final scoring requires the frozen selection hash")
    selection = json.loads(path.read_bytes())
    if (
        selection["identity"] != identity
        or selection["records_sha256"] != data.RECORDS["final"]
        or selection["documents"] != data.DOCUMENTS["final"]
        or type(selection["limit_bytes"]) is not int
        or not 0 < identity["artifact_bytes"] <= selection["limit_bytes"] <= LIMIT
        or selection["strict_limit_percent"] != 2.0
        or len(selection["development_receipt"]) != 64
    ):
        raise ValueError("Model or scoring runtime changed after selection")
    return digest


def _native(bridge, body, ids, tokens, output, extra, *, observe=None):
    inputs = output / "ids.i64"
    inputs.write_bytes(ids.numpy().tobytes())
    cmd = [bridge, body, inputs, tokens, "99", "8", str(len(ids))]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RQ4_", "LLAMA_ARG_"))}
    with (
        (output / "native.log").open("xb") as log,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, env={**env, **extra}) as proc,
    ):
        try:
            losses = stock._losses(proc.stdout, ids, observe=observe)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
        if proc.wait():
            raise RuntimeError("Native bridge failed. See native.log")
    return losses


def score(args):
    if sys.byteorder != "little":
        raise RuntimeError("Expected little-endian inputs")
    identity, env, body = _identity(
        args.model,
        args.digest,
        args.bridge,
        args.kind,
        args.body,
        args.body_digest,
        args.metal_graph,
    )
    pin = _decision(args.split, args.selection, args.selection_sha256, identity)
    ids = _inputs(args.records, args.split)
    args.output.mkdir(parents=True)
    tokens = args.output / "tokens.bin"
    stock._token_map(args.tokenizer, tokens)
    start = time.monotonic()
    nll = _native(args.bridge, body, ids, tokens, args.output, env)
    save_scores(
        args.output,
        args.split,
        ids,
        nll,
        {
            **identity,
            "selection_sha256": pin,
            "token_map_sha256": sha(tokens),
            "elapsed_seconds": time.monotonic() - start,
        },
    )


def lock(records, candidate, candidate_sha256, output, limit_bytes=LIMIT):
    ids = _inputs(records, "dev")
    _, dev = _read(candidate, "dev", "candidate", ids, candidate_sha256)
    if type(limit_bytes) is not int or not dev["artifact_bytes"] <= limit_bytes <= LIMIT:
        raise ValueError("Selected model exceeds the requested budget or invalid limit")
    choice = {
        "identity": {k: dev[k] for k in IDENTITY},
        "development_receipt": candidate_sha256,
        "records_sha256": data.RECORDS["final"],
        "documents": data.DOCUMENTS["final"],
        "limit_bytes": limit_bytes,
        "strict_limit_percent": 2.0,
    }
    if output.exists():
        raise FileExistsError(output)
    return write(output, choice)


def compare(args):
    ids = _inputs(args.records, args.split)
    a, teacher = _read(args.original, args.split, "original", ids, args.original_sha256)
    b, student = _read(args.candidate, args.split, "candidate", ids, args.candidate_sha256)
    identity = {k: student[k] for k in IDENTITY}
    pin = _decision(args.split, args.selection, args.selection_sha256, identity)
    if pin != student["selection_sha256"]:
        raise ValueError("Unsealed candidate")
    report = metrics._paired(a, b)
    upper = report["paired_bootstrap"]["ppl_change_percent_ci95"][1]
    report.update(
        point_below_2_percent=report["ppl_change_percent"] < 2,
        upper_95_below_2_percent=upper < 2,
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    return write(args.output, {"original": teacher, "candidate": student, "quality": report})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    run, fix, paired = (actions.add_parser(a) for a in ("score", "lock", "compare"))
    fix.add_argument("--limit-bytes", type=int, default=LIMIT)
    for parser in (run, fix, paired):
        parser.add_argument("--records", required=True, type=Path)
        parser.add_argument("--output", required=True, type=Path)
    for parser in (run, paired):
        parser.add_argument("--split", choices=("dev", "final"), required=True)
        parser.add_argument("--selection", type=Path)
        parser.add_argument("--selection-sha256")
    for parser in (fix, paired):
        parser.add_argument("--candidate", type=Path, required=True)
        parser.add_argument("--candidate-sha256", required=True)
    paired.add_argument("--original", type=Path, required=True)
    paired.add_argument("--original-sha256", required=True)
    for name in ("model", "bridge", "tokenizer"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--digest", required=True)
    run.add_argument("--kind", required=True, choices=("hybrid", "rotquant"))
    run.add_argument("--body", type=Path)
    run.add_argument("--body-digest")
    run.add_argument("--metal-graph", action="store_true")
    args = cli.parse_args()
    if args.action == "score":
        score(args)
    elif args.action == "compare":
        print("comparison", compare(args))
    else:
        del args.action
        print("selection", lock(**vars(args)))


if __name__ == "__main__":
    main()
