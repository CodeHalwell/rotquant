"""Recompute the Glimmer three-projection study from its saved evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import glimmer_allocate_report as previous
from scripts import glimmer_budget_pack as pack
from scripts import glimmer_budget_speed as speed
from scripts import glimmer_confidence_report as quality
from scripts import glimmer_entropy_order as order
from scripts import glimmer_trade as trade
from scripts.glimmer_budget import ARMS, COUNT, LAYERS, PARENT, ROLES, alloc, gl, read
from scripts.glimmer_confidence import validate, wiki
from scripts.verify_shortlist_experts import require

BASE = Path("research/results/glimmer_allocate_2026_12_20")
EARLIER = Path("research/results/glimmer_confidence_2026_12_20")


def compare_sources(lock, prior):
    train, test = validate(lock)
    other_train, other_test = validate(prior)

    def groups(data):
        return {(p["file"], p["group"]) for p in data["pins"].values()}

    require(
        len(groups(lock)) == 16
        and groups(lock).isdisjoint(groups(prior))
        and set(wiki.keys(train + test)).isdisjoint(wiki.keys(other_train + other_test)),
        "historical overlap",
    )


def check_screen(root, prior):
    row = read(root, "screen")
    risk = read(root, "risk")
    proposals = read(root, "proposals")
    model = read(root, "model")
    previous_model = read(prior, "model")
    plan = read(root, "vocab")
    rate = read(root, "rate")
    require(
        row["source"] == model["source"] == previous_model["source"]
        and row["development"] == risk["development"] == gl.ev.digest(prior / "lock.json")
        and previous_model["sha256"]
        == PARENT
        == risk["parent"]
        == row["parent"]
        == plan["parent"]
        == rate["parent"]
        == model["previous"]
        and previous_model["mapping"] == model["mapping"] == gl.ev.digest(prior / "mapping.bin")
        and gl.ev.digest(prior / "cache.json") == gl.ev.digest(root / "cache.json")
        and previous_model["precision"] == gl.ev.digest(prior / "precision.bin")
        and plan["selection"] == gl.ev.digest(root / "screen.json")
        and plan["rate"] == gl.ev.digest(root / "rate.json")
        and row["costs"] == gl.ev.digest(root / "risk.json")
        and row["proposals"] == gl.ev.digest(root / "proposals.json")
        and risk["calibration"] == alloc.CAL
        and risk["roles"] == list(ROLES)
        and len(risk["layers"]) == LAYERS
        and set(row["results"]) == set(ARMS) == set(proposals),
        "screen provenance",
    )
    metrics = previous.screen_metrics(row["results"], "parent")
    winner = trade.choose(row["results"])
    require(
        winner == row["winner"] == model["policy"] == rate["policy"]
        and plan["precision"] == model["precision"],
        "policy",
    )
    return metrics


def check_rate(root, *, run=None, prior=BASE):
    model = read(root, "model")
    mask = pack.replay_mask(root)
    passes = read(root, "rate")["passes"]
    arm = model["policy"]
    proposal = read(root, "proposals")[arm]
    require(
        1 <= len(passes) <= 4
        and passes[0]["blocks"] == int(np.sum(proposal["blocks"]))
        and mask.sum(2).tolist() == [v["paired_blocks"] for v in model["layers"]]
        and int(mask.sum()) == passes[-1]["blocks"]
        and model["bytes"]
        == pack.TARGET - pack.META + passes[-1]["excess"]
        <= pack.TARGET - pack.META,
        "measured rate",
    )
    if run:
        selected, price, flags = pack.plan(run, prior)
        require(selected == arm, "policy changed")
    for i, p in enumerate(passes):
        require(
            len(p["sizes"]) == LAYERS
            and all(type(n) is int and n > 0 for n in p["sizes"])
            and sum(p["sizes"]) - p["excess"] == sum(passes[0]["sizes"]) - passes[0]["excess"],
            "packet sizes",
        )
        if i:
            prev = passes[i - 1]
            require(
                p["blocks"] == prev["blocks"] + round((prev["excess"] + 500_000) / 31),
                "rate adjustment",
            )
            if run:
                flags = pack.rate_adjust(price, flags, prev["excess"])
    if run:
        require(np.array_equal(flags, mask), "replayed precision")
        require(
            gl.ev.digest(root / "model.json") == gl.ev.digest(run / "model/model.json"),
            "manifest mismatch",
        )
        pack.check_packets(pack.mix.Reader(run / "model"), mask, passes[-1]["sizes"])
    return dict(zip(ROLES, mask.sum((0, 2)).tolist(), strict=True))


def panels_by_language(root, run=None):
    """Keep every article and the original order. These are descriptive splits."""
    losses = np.array(read(root, "scores")["documents"]["nll"])
    delta = (losses[1] - losses[0]).reshape(2, wiki.PANEL // 8, 8)
    result = {}
    if run:
        blocks = read(run, "wiki")["blocks"]
        keep = np.unpackbits(np.fromfile(root / "mapping.bin", "u1"), bitorder="little")
        keep = np.r_[keep, np.ones(202048 - len(keep), dtype="u1")]
    for j, key in enumerate(("A", "B")):
        row = {
            "ppl_change": dict(
                zip(wiki.lang.LANGS, (100 * np.expm1(delta[j].mean(0))).tolist(), strict=True)
            )
        }
        if run:
            ids = np.array(blocks[key]["ids"]).reshape(-1, 8, wiki.LENGTH)
            coverage = keep[ids[:, :, wiki.LENGTH // 2 :]].mean((0, 2))
            row["four_bit_target_fraction"] = dict(
                zip(wiki.lang.LANGS, coverage.tolist(), strict=True)
            )
        result[key] = row
    return result


def verify(root, *, run=None, ledger=False, timing=False):
    lock = read(root, "lock")
    for folder in (BASE, EARLIER):
        compare_sources(lock, read(folder, "lock"))
    if run:
        previous.check_inputs(lock, run)
        for name in ("risk", "proposals", "screen", "rate"):
            require(
                gl.ev.digest(run / (name + ".json")) == gl.ev.digest(root / (name + ".json")),
                "changed study file",
            )
    # For local replay check_rate uses Reader to verify every byte and digest.
    summary = quality.quality(root, ledger=ledger)
    summary["development"] = check_screen(root, BASE)
    summary["panel_languages"] = panels_by_language(root, run)
    summary["paired_blocks"] = check_rate(root, run=run)
    summary["blocks_per_projection"] = LAYERS * COUNT
    summary["exact_projection_samples"] = speed.audit_weights(
        read(root, "parity"), read(root, "model")
    )
    parent = read(BASE, "model")
    summary["timings_seconds"] = {
        name: order.audit(read(root, name), parent, modes)
        for name, modes in (("dual", order.DUAL), ("quad", order.QUAD), ("leading", order.LEADING))
    }
    if timing:
        summary["speed"] = speed.audit(root, read(root, "model"))
        summary["native"] = speed.audit_native(root, read(root, "model"))
        summary["timings_seconds"]["pairs"] = order.audit(
            read(root, "pairs"), read(root, "model"), order.PAIRS
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--ledger", action="store_true")
    parser.add_argument("--speed", action="store_true")
    a = parser.parse_args()
    print(json.dumps(verify(a.root, run=a.run, ledger=a.ledger, timing=a.speed), indent=2))
