"""Compare a development-selected recovery candidate and its matched controls."""

import argparse
import json
from pathlib import Path

from scripts import shortlist_eval as ev
from scripts import shortlist_recovery as base
from scripts.verify_shortlist_experts import verify


def assess(rows, name):
    trial = rows[name]
    delta = trial["paired"]
    return {
        "change_pct": delta["change_percent"],
        "upper95_pct": delta["one_sided_upper_95_percent"],
        "ppl_pass": max(delta["change_percent"], delta["one_sided_upper_95_percent"]) < 2,
        "agreement": trial["top1"],
        "gain_pp": 100 * (trial["top1"] - rows["target"]["top1"]),
        "gain_over_scales_pp": 100 * (trial["top1"] - rows["fit_target"]["top1"]),
        "kl": trial["kl"],
        "next_token_accuracy": trial["diagnostic"]["next_token_accuracy"],
    }


def report(folder, seen):
    verify(folder, seen, quiet=True)
    scores = json.loads((folder / "scores.json").read_bytes())
    panels = json.loads((folder / "panels.json").read_bytes())
    key = scores["key"]
    name = scores["protocol"]["winner"]
    pooled = scores["scores"]
    size = pooled[name]["bytes"]
    result = [assess(p, name) for p in panels]
    return {
        "key": key,
        "selected": name,
        "bytes": size,
        "both_pass": size <= base.LIMITS[key]
        and all(r["ppl_pass"] and r["gain_pp"] > 0 for r in result),
        "panels": result,
        "pooled": assess(pooled, name),
        "paired_vs_controls": {
            k: ev.paired(pooled[k], pooled[name])
            for k in ("target", "repair_target", "fit_target")
            if k in pooled
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    seen = set()
    results = [report(folder, seen) for folder in parser.parse_args().folders]
    print(json.dumps(results, allow_nan=False, indent=2))
