"""Freeze and confirm one direct BF16-to-RotQuant Qwen4 text package.

Prepare on the ledger host, score on the GPU, then finish on the ledger host.
A coding result, size estimate or unpaired NLL can never pass this check.
"""

import argparse
import hashlib
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rotquant.eval.holdouts import claim_holdout, require_reservation
from scripts import qwen4_source_eval as ev
from scripts import qwen4_source_train as train
from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_confirm import _digest
from scripts.qwen4_fresh_windows import windows

FORMAT = "rotquant-qwen4-source-holdout-v1"
COUNT = 512

# Original URL and token-window reservations from both published 2026-12-15
# fidelity receipts, plus the subsequent 12 GB loop-recovery URL reservation.
# Verify the entire set for each run, not just the presence of a ledger file.
PRIOR = {
    "3a5d0fb349ff8bccb9d28647ddc1c0fd1e6d7e0976e292adbc2699f944c4d42d": "ba2ae497660c430fa2e9882ccdee7f002db4c4a2f51b7026fac9981b1c5cfea8",
    "b65ae2e632355df8c7bce95454124917f708d8852e408dc166f76ec1df24f617": "524e6f8912c3a991b75a3c1f5606f7a39d4bf20f79a8545898b26544e0dac835",
    "bddecd54dc50c60308dcc239e5755eb0fa594d994f29996d7979e81967882d0b": "3b1f9bd8ac14b9c69eb800b096e2d98a07e16b64d620660c2433dc305dac5929",
    "f64631d8d90292550e2ee9fd67c989e4667126e758d8ed83077ff34aae6378a1": "f89b762c23f0e16b4718ef4b73363e0aabc792f8dd83d96d01fe180897cc121f",
    "e1b6a2993c2c69f2ac32cbed7f23d3b7014c63c8167e377bc77dd80283625730": "524e6137f4ba381863f5e7e2bc0a03f0ce9ef9506f4013616c24d5442a9c2d3b",
}


def _original_ledger(path):
    uri = Path(path).expanduser().resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
            for run_id, pin in PRIOR.items():
                rows = db.execute(
                    "SELECT digest FROM seen WHERE first_run=? AND role='confirmation' "
                    "ORDER BY digest",
                    (run_id,),
                )
                keys = [r[0] for r in rows]
                if (
                    len(keys) != COUNT
                    or hashlib.sha256("\n".join(keys).encode()).hexdigest() != pin
                ):
                    raise ValueError("Missing prior reservations from original holdout ledger")
    except sqlite3.Error as exc:
        raise ValueError("Cannot read original holdout ledger") from exc


def _model(training):
    pin = training["manifest_sha256"]
    size = training["artifact_bytes"]
    budget = training["budget"]
    if (
        training.get("format") != "rotquant-qwen4-source-training-v1"
        or training["layers"] != 40
        or not re.fullmatch(r"[0-9a-f]{64}", pin)
        or training["within_budget"] is not True
        or type(size) is not int
        or type(budget) is not int
        or not 0 < size <= budget <= 11_000_000_000
    ):
        raise ValueError("Expected a complete frozen candidate within 11 GB")
    return {"manifest_sha256": pin, "artifact_bytes": size, "budget": budget}


def _keys(rows):
    if len(rows) != COUNT or any(r.get("split") != "test" for r in rows):
        raise ValueError("Expected 512 fresh documents")
    ev._tokens(rows)
    keys = [_digest(r["ids"]) for r in rows]
    if len(set(keys)) != COUNT:
        raise ValueError("Duplicate window")
    return keys


def prepare(training, history, prefix, ledger, output, *, prefix_sha256, exclude_locks=()):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    # A preselected exported package fixes the candidate before opening the shard.
    identity = _model(json.loads(training.read_bytes()))
    _original_ledger(ledger)
    if not re.fullmatch(r"[0-9a-f]{64}", prefix_sha256) or sha(prefix) != prefix_sha256:
        raise ValueError("C4 prefix differs from supplied digest")
    rows, prior = windows(
        SimpleNamespace(
            inputs=history / "inputs.zip",
            tokenizer=history / "tokenizer.json",
            previous=history / "previous",
            held=history / "recovery",
            prefix=prefix,
            prefix_sha256=prefix_sha256,
            exclude_locks=exclude_locks,
        )
    )
    aliases = _keys(rows)
    lock = {
        "format": FORMAT,
        "source": train.SOURCE,
        "model": identity,
        "training_sha256": sha(training),
        "history": prior,
        "records": rows,
        "threshold_percent": 2.0,
    }
    reservation = claim_holdout(
        ledger,
        development=prior["prior_windows"],
        confirmation=prior["document_keys"],
        windows=aliases,
        run_id=_digest(lock),
        skip_reused=True,
    )
    if not reservation["fresh"]:
        raise ValueError("Already used document or token sequence")
    return write(output, {**lock, "reservation": reservation})


def _locked(path, pin):
    if path.is_symlink() or sha(path) != pin:
        raise ValueError("Holdout receipt digest mismatch")
    lock = json.loads(path.read_bytes())
    res = lock["reservation"]
    if (
        lock["format"] != FORMAT
        or lock["source"] != train.SOURCE
        or lock["threshold_percent"] != 2.0
        or res["fresh"] is not True
        or res["documents"] != COUNT
        or res["run_id"] != _digest({k: v for k, v in lock.items() if k != "reservation"})
    ):
        raise ValueError("Invalid holdout contract")
    _keys(lock["records"])
    return lock


def _checked_loss(values):
    if (
        values.shape != (COUNT, 127)
        or values.dtype != torch.float32
        or not torch.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("Expected finite nonnegative per-token losses for all documents")
    return values


def _pins(report, pin):
    return {
        "lock_sha256": pin,
        "teacher_scores_sha256": report["teacher_scores_sha256"],
        "student_scores_sha256": report["student_scores_sha256"],
    }


def _export_losses(output, pin, records):
    # Check the original large score files on the worker. The controller can
    # then verify just the 508 KiB of losses plus the two small JSON receipts.
    report = json.loads((output / "report.json").read_bytes())
    metadata = _pins(report, pin)
    arrays = {}
    for name in ("teacher", "student"):
        path = output / f"{name}.safetensors"
        if path.is_symlink() or sha(path) != metadata[f"{name}_scores_sha256"]:
            raise ValueError("Raw score digest mismatch")
        with safe_open(path, framework="pt", device="cpu") as f:
            if name == "teacher" and not torch.equal(
                f.get_tensor("input_ids"), ev._tokens(records)
            ):
                raise ValueError("Teacher inputs differ from frozen rows")
            arrays[name] = _checked_loss(f.get_tensor("nll"))
    dest = output / "nll.safetensors"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    save_file(arrays, dest, metadata=metadata)
    return sha(dest)


def score(cache, model, lock, pin, output, batch_size=8):
    frozen = _locked(lock, pin)
    identity = frozen["model"]
    digest = identity["manifest_sha256"]
    manifest = train.verify(model, digest)
    if (
        train._bytes(model) != identity["artifact_bytes"]
        or manifest["budget"] != identity["budget"]
    ):
        raise ValueError("Package changed after freezing")
    ev.evaluate(cache, model, digest, frozen["records"], output, batch_size=batch_size)
    nll_sha256 = _export_losses(output, pin, frozen["records"])
    return write(
        output / "receipt.json",
        {
            "lock_sha256": pin,
            "model": identity,
            "report_sha256": sha(output / "report.json"),
            "nll_sha256": nll_sha256,
        },
    )


def finish(lock, pin, ledger, scored, digest, output):
    frozen = _locked(lock, pin)
    rows = frozen["records"]
    _original_ledger(ledger)
    require_reservation(
        ledger,
        confirmation=frozen["history"]["document_keys"] + _keys(rows),
        run_id=frozen["reservation"]["run_id"],
    )
    if sha(scored / "receipt.json") != digest:
        raise ValueError("Score digest mismatch")
    receipt = json.loads((scored / "receipt.json").read_bytes())
    losses = scored / "nll.safetensors"
    if losses.is_symlink() or not losses.is_file():
        raise ValueError("Missing paired score file")
    if receipt != {
        "lock_sha256": pin,
        "model": frozen["model"],
        "report_sha256": sha(scored / "report.json"),
        "nll_sha256": sha(losses),
    }:
        raise ValueError("Score/lock mismatch")
    r = json.loads((scored / "report.json").read_bytes())
    q = r["quality"]
    ids_hash = hashlib.sha256(ev._tokens(rows).numpy().astype("<i8").tobytes()).hexdigest()
    if (
        r["input_ids_sha256"] != ids_hash
        or r["source_sha256"] != train.SOURCE
        or r["manifest_sha256"] != frozen["model"]["manifest_sha256"]
        or q["documents"] != COUNT
        or q["targets"] != COUNT * 127
    ):
        raise ValueError("Invalid model or score coverage")
    with safe_open(losses, framework="pt", device="cpu") as f:
        if set(f.keys()) != {"teacher", "student"} or f.metadata() != _pins(r, pin):
            raise ValueError("Paired score provenance mismatch")
        arrays = {}
        for key, field in (("teacher", "teacher_document_nll"), ("student", "document_nll")):
            values = _checked_loss(f.get_tensor(key)).double()
            recorded = torch.tensor(q[field], dtype=torch.float64)
            # The scorer and controller may use different FP64 reduction orders.
            if recorded.shape != (COUNT,) or not torch.allclose(
                recorded, values.mean(1), rtol=1e-12, atol=1e-12
            ):
                raise ValueError("Document means disagree with paired token losses")
            arrays[key] = values
    delta = (arrays["student"] - arrays["teacher"]).mean(1)
    from rotquant.eval.statistics import bootstrap_mean_interval

    point = 100 * math.expm1(delta.mean().item())
    upper = 100 * math.expm1(bootstrap_mean_interval(delta, confidence=0.90)[1])
    passed = max(point, upper) < 2
    if (
        not math.isclose(point, q["ppl_change_percent"], abs_tol=1e-8)
        or not math.isclose(upper, q["one_sided_upper_95_percent"], abs_tol=1e-8)
        or q["numeric_rule_below_2_percent"] is not passed
    ):
        raise ValueError("Paired result disagrees with recorded decision")
    return write(
        output,
        {
            "format": FORMAT,
            "confirmed_below_2_percent": passed,
            "fresh": True,
            "shard": frozen["history"]["shard"],
            "score_sha256": digest,
            "lock_sha256": pin,
            "model": frozen["model"],
            "measurements": r,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    for func, keys in (
        (prepare, "training history prefix ledger output"),
        (score, "cache model lock pin output"),
        (finish, "lock pin ledger scored digest output"),
    ):
        sub = subs.add_parser(func.__name__)
        for key in keys.split():
            sub.add_argument(
                "--" + key, type=str if key in ("pin", "digest") else Path, required=True
            )
        if func is score:
            sub.add_argument("--batch-size", type=int, default=8)
        if func is prepare:
            sub.add_argument(
                "--exclude-lock",
                dest="exclude_locks",
                action="append",
                type=Path,
                default=[],
                help="Exclude 13-token spans from a previous frozen holdout. Repeat per lock.",
            )
            sub.add_argument(
                "--prefix-sha256",
                required=True,
                help="Independently verified SHA-256 of the C4 prefix",
            )
    args = vars(p.parse_args())
    command = args.pop("command")
    pin = globals()[command](**args)
    print(pin)
    if (
        command == "finish"
        and not json.loads(args["output"].read_bytes())["confirmed_below_2_percent"]
    ):
        raise SystemExit(2)
