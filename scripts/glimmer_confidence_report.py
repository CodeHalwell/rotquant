"""Audit the Glimmer vocabulary proposal, held-out loss records and optional local ledger."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rotquant.eval.holdouts import require_reservation
from scripts import glimmer_confidence as study
from scripts import glimmer_confirm as cf
from scripts import glimmer_study as gl
from scripts import glimmer_vocab as vocab
from scripts import glimmer_wiki as wiki
from scripts.verify_shortlist_experts import require


def read(root, name):
    return json.loads((root / (name + ".json")).read_bytes())


def replay_inputs(root, run):
    """Check the local corpus and regenerate the vocabulary decisions without inference."""
    lock = read(root, "lock")
    study.validate(lock)
    for name, digest in lock["code"].items():
        require(
            Path(name).name == name and gl.ev.digest(run / "frozen-source" / name) == digest,
            "source snapshot",
        )
    source = read(run, "wiki")
    require(
        source["revision"] == lock["revision"] and source["pins"] == lock["pins"], "corpus revision"
    )
    for name, pin in source["pins"].items():
        require(
            Path(name).name == name and gl.ev.digest(run / "wiki" / name) == pin["sha256"],
            "corpus digest",
        )
    blocks = source["blocks"]
    for name in ("calibration", "selection", "A", "B"):
        block = blocks[name]
        require(block["documents"] == lock["blocks"][name]["documents"], "changed split")
        for doc, row in zip(block["documents"], block["ids"], strict=True):
            ids = np.asarray(row)
            require(
                ids.dtype.kind in "iu"
                and ids.shape == (wiki.LENGTH,)
                and ids.min() >= 0
                and ids.max() < 202048
                and gl.sf.sha(ids.astype("<i8").tobytes()) == doc["window"],
                "changed token window",
            )
    allocation = read(root, "vocab")
    selection = blocks["selection"]["ids"]
    old = np.arange(vocab.pack.END) < 73728
    require(vocab.coverage(old, selection) == allocation["prior"], "old coverage")
    for trial in allocation["trials"]:
        mask = vocab.allocation(blocks["calibration"]["ids"], trial["cut"])
        require(vocab.coverage(mask, selection) == trial["coverage"], "new coverage")
    require(
        np.packbits(mask, bitorder="little").tobytes() == (root / "mapping.bin").read_bytes()
        and int((mask & ~old).sum()) == allocation["swaps"],
        "regenerated mask",
    )
    return {
        "source_files": len(lock["code"]),
        "shards": len(source["pins"]),
        "windows": sum(len(b["ids"]) for b in blocks.values()),
        "promoted": int((mask & ~old).sum()),
        "demoted": int((old & ~mask).sum()),
    }


def recovery(root, *, weights=None):
    lock = read(root, "lock")
    study.validate(lock)
    train = lock["blocks"]["calibration"]["documents"][:64]
    dev = lock["blocks"]["selection"]["documents"]
    run = read(root, "recovery")
    require(
        run["split"] == "development"
        and run["train"] == 64
        and run["selection"] == wiki.DEV
        and run["documents"] == train + dev
        and run["sha256"] == lock["sha256"],
        "development identity",
    )
    metrics = {}
    reference = run["results"]["base"]["documents"]["nll"][0]
    for arm in ("base", "mean", "affine"):
        scores = run["results"][arm]
        docs = scores["documents"]
        require(
            np.shape(docs["nll"]) == (2, wiki.DEV)
            and np.isfinite(docs["nll"]).all()
            and np.min(docs["nll"]) >= 0
            and docs["nll"][0] == reference
            and len(docs["matches"]) == len(docs["kl"]) == wiki.DEV
            and all(type(x) is int and 0 <= x <= wiki.LENGTH // 2 for x in docs["matches"])
            and all(math.isfinite(x) and x >= 0 for x in docs["kl"]),
            "development coverage",
        )
        metrics[arm] = cf.group(docs)
        require(metrics[arm] == scores["summary"], "changed development measurements")
        if arm != "base":
            # Compare each correction directly with the unchanged checkpoint.
            # The same development documents are present in both estimates.
            nll = [run["results"]["base"]["documents"]["nll"][1], docs["nll"][1]]
            metrics[arm]["vs_uncorrected"] = cf.group(dict(docs, nll=nll))["paired"]
            f = run["files"][arm]
            require(
                f["bytes"] == 52 * 2 * 6656 * 2 and f["bytes"] + lock["package"] <= vocab.TARGET,
                "coefficient size",
            )
            if weights is not None:
                path = weights / (arm + ".f16")
                require(
                    path.stat().st_size == f["bytes"] and gl.ev.digest(path) == f["sha256"],
                    "coefficient digest",
                )
    return metrics


def quality(root, *, checkpoint=None, ledger=False):
    lock = read(root, "lock")
    receipt = read(root, "reservation")
    result = read(root, "scores")
    model = read(root, "model")
    selection = read(root, "vocab")
    _, held = study.validate(lock)
    claims = wiki.keys(held)
    require(
        gl.ev.digest(root / "lock.json") == receipt["lock_sha256"] == result["lock_sha256"]
        and receipt["run_id"].endswith("/" + receipt["lock_sha256"])
        and receipt["digest"] == gl.sf.sha("\n".join(sorted(claims)).encode())
        and receipt["documents"] == len(held) == wiki.PANEL * 2
        and receipt["aliases"] == len(claims)
        and receipt["fresh"] is True
        and receipt["status"] == "fresh"
        and receipt["overlap_count"] == 0
        and receipt["previous_runs"] == [],
        "holdout reservation",
    )
    if ledger:
        require_reservation(gl.LEDGER, confirmation=claims, run_id=receipt["run_id"])
    require(
        lock["package"] == model["bytes"] + (root / "model.json").stat().st_size <= vocab.TARGET
        and lock["model"] == gl.ev.digest(root / "model.json")
        and lock["sha256"] == result["sha256"] == model["sha256"]
        and model["parent"] == vocab.BASE
        and lock["source"] == model["source"] == gl.hub.load(gl.KEY)["sha256"]
        and lock["allocation"] == gl.ev.digest(root / "vocab.json")
        and model["mapping"] == selection["mapping"] == gl.ev.digest(root / "mapping.bin")
        and selection["trials"][-1]["cut"] == model["cutoff"]
        and len(model["layers"]) == result["exact_gates"] == len(result["layer_errors"]) == 52
        and all(0 <= v < math.inf for v in result["layer_errors"]),
        "checkpoint identity",
    )
    if checkpoint:
        require(
            checkpoint.stat().st_size == model["bytes"]
            and gl.ev.digest(checkpoint) == model["sha256"],
            "weight digest",
        )
    require(
        (lock["threshold"], lock["seed"], lock["draws"], lock["length"]) == (2, 17, 2000, 64),
        "analysis protocol",
    )
    data = result["documents"]
    loss = np.asarray(data["nll"])
    n = len(held)
    require(
        loss.shape == (2, n)
        and np.isfinite(loss).all()
        and loss.min() >= 0
        and len(data["kl"]) == len(data["matches"]) == n
        and all(0 <= x < math.inf for x in data["kl"])
        and all(type(x) is int and 0 <= x <= wiki.LENGTH // 2 for x in data["matches"]),
        "incomplete statistics",
    )
    summary = cf.analyse(data, wiki.PANEL)
    require(summary == result["metrics"], "changed scores")
    return {"package": lock["package"], "documents": len(held), **summary}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--ledger", action="store_true")
    p.add_argument("--corrections", type=Path)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    result = quality(args.root, checkpoint=args.checkpoint, ledger=args.ledger)
    if args.corrections or (args.root / "recovery.json").exists():
        result["development"] = recovery(args.root, weights=args.corrections)
    if args.run:
        result["inputs"] = replay_inputs(args.root, args.run)
    print(json.dumps(result, indent=2))
