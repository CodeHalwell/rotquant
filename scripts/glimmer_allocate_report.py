"""Verify the 11 GB block-precision Glimmer study and its source receipts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from scripts import glimmer_allocate as alloc
from scripts import glimmer_balanced as balanced
from scripts import glimmer_blocks as blocks
from scripts import glimmer_confidence as study
from scripts import glimmer_confidence_report as previous
from scripts import glimmer_confirm as cf
from scripts import glimmer_entropy_order as schedule
from scripts import glimmer_entropy_trial as speed
from scripts import glimmer_mixed as mix
from scripts import glimmer_study as gl
from scripts import glimmer_wiki as wiki
from scripts.verify_shortlist_experts import require


def development(root, prior):
    run = balanced.read(root, "development")
    old = balanced.read(prior, "lock")
    require(
        run["teacher"] == old["source"]
        and run["lock"] == gl.ev.digest(prior / "lock.json")
        and run["calibration"] == alloc.CAL
        and run["selection"] == wiki.DEV
        and set(run["results"]) == set(alloc.ARMS),
        "development provenance",
    )
    return screen_metrics(run["results"], "old")


def screen_metrics(results, control):
    ref = results[control]["documents"]["nll"][0]
    out = {}
    for name, r in results.items():
        d = r["documents"]
        require(
            d["nll"][0] == ref
            and np.shape(d["nll"]) == (2, wiki.DEV)
            and np.isfinite(d["nll"]).all()
            and np.min(d["nll"]) >= 0
            and len(d["kl"]) == len(d["matches"]) == wiki.DEV
            and all(0 <= x < math.inf for x in d["kl"])
            and all(type(x) is int and 0 <= x <= wiki.LENGTH // 2 for x in d["matches"]),
            "development panels",
        )
        group = cf.group(d)
        require(group == r["summary"], "development metrics")

        def change(idx, d=d):
            sub = {k: np.take(v, idx, axis=-1) for k, v in d.items()}
            return cf.group(sub)["paired"]["change_percent"]

        out[name] = {
            "ppl": group["paired"]["change_percent"],
            "upper": group["paired"]["one_sided_upper_95_percent"],
            "kl": group["kl"],
            "top1": group["top1"],
            "by_language": {
                l: change(range(i, wiki.DEV, 8)) for i, l in enumerate(wiki.lang.LANGS)
            },
        }
    return out


def verify(root, prior, *, ledger=False, run=None):
    lock = balanced.read(root, "lock")
    model = balanced.read(root, "model")
    base = balanced.read(root, "block_parent")
    train, test = study.validate(lock)
    old = balanced.read(prior, "lock")
    prior_train, prior_test = study.validate(old)
    previous_keys = set(wiki.keys(prior_train + prior_test))
    require(
        set(wiki.keys(train + test)).isdisjoint(previous_keys),
        "historical overlap",
    )
    with np.load(root / "frequency.npz", allow_pickle=False) as f:
        require(
            previous_keys.isdisjoint(f["records"].ravel().astype(str).tolist()),
            "vocabulary development overlaps previous study",
        )
    prior_sources = {(s["file"], s["group"]) for s in old["pins"].values()}
    sources = {(s["file"], s["group"]) for s in lock["pins"].values()}
    require(
        len(sources) == 16 and sources.isdisjoint(prior_sources),
        "historical source groups",
    )
    named = balanced.read(root, "vocab")
    require(
        gl.ev.digest(root / "cache.json") == gl.ev.digest(prior / "cache.json")
        and named["development"] == gl.ev.digest(root / "development.json")
        and named["frequency"] == gl.ev.digest(root / "frequency.json")
        and named["blocks"] == gl.ev.digest(root / "block_parent.json")
        and base["sha256"] == model["block_parent"]
        and base["source"] == model["source"]
        and base["vocabulary_parent"] == blocks.PARENT
        and base["mapping"] == gl.ev.digest(prior / "mapping.bin")
        and named["trials"][-1]["bytes"] == model["bytes"]
        and named["trials"][-1]["slack"] == model["padding"]
        and base["layers"] == model["layers"]
        and named["precision"] == base["precision"] == model["precision"]
        and model["format"] == mix.BLOCK_MAGIC[:-1].decode()
        and model["vocabulary_parent"] == blocks.PARENT == balanced.read(prior, "model")["sha256"],
        "build provenance",
    )
    mask = balanced.validate(root, lock, model)
    freq = balanced.read(root, "frequency")
    earlier = np.unpackbits(np.fromfile(prior / "mapping.bin", "u1"), bitorder="little")
    require(
        mask.sum() == model["cutoff"] == 65536
        and int((earlier.astype(bool) & ~mask).sum()) == freq["changed"]
        and freq["overlap"] == 0,
        "vocabulary changes",
    )
    report = previous.quality(
        root, ledger=ledger, checkpoint=run / "balanced/model.rqmx" if run else None
    )
    report["development"] = development(root, prior)
    results = balanced.read(root, "development")["results"]
    report["development_blocks_vs_swap"] = gl.ev.paired(
        {"per_chunk_nll": results["swap"]["documents"]["nll"][1]},
        {"per_chunk_nll": results["blocks"]["documents"]["nll"][1]},
    )
    report["paired_blocks"] = sum(sum(layer["paired_blocks"]) for layer in model["layers"])
    report["total_blocks"] = 52 * 2 * blocks.COUNT
    if run:
        check_inputs(lock, run)
    return report


def check_inputs(lock, run):
    for name, digest in lock["code"].items():
        require(
            Path(name).name == name and gl.ev.digest(run / "frozen-source" / name) == digest,
            "source snapshot",
        )
    rows = balanced.read(run, "wiki")
    require(rows["pins"] == lock["pins"] and rows["revision"] == lock["revision"], "wrong sources")
    for name, meta in rows["pins"].items():
        require(
            Path(name).name == name and gl.ev.digest(run / "wiki" / name) == meta["sha256"],
            "corpus digest",
        )
    for name, block in rows["blocks"].items():
        require(block["documents"] == lock["blocks"][name]["documents"], "changed windows")
        for d, a in zip(block["documents"], block["ids"], strict=True):
            ids = np.asarray(a)
            require(
                ids.dtype.kind in "iu"
                and ids.shape == (wiki.LENGTH,)
                and ids.min() >= 0
                and ids.max() < 202048
                and gl.sf.sha(ids.astype("<i8").tobytes()) == d["window"],
                "window mismatch",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--prior", type=Path, default=Path("research/results/glimmer_confidence_2026_12_20")
    )
    parser.add_argument("--ledger", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--speed", action="store_true")
    args = parser.parse_args()
    result = verify(args.root, args.prior, run=args.run, ledger=args.ledger)
    if args.speed:
        result["speed"] = speed.audit(args.root, args.root / "speed")
        result["speed"]["schedule_seconds"] = schedule.audit(
            balanced.read(args.root / "speed", "schedule"), balanced.read(args.root, "model")
        )
    print(json.dumps(result, indent=2))
