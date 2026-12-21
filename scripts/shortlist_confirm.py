"""Independent replication of a frozen teacher refit in two memory-bounded shards."""

import argparse
import json
import sqlite3
import sysconfig
from pathlib import Path

from scripts import shortlist_eval as ev
from scripts import shortlist_teacher as recipe

SPLIT = recipe.mp.ex.CAL + recipe.mp.ex.DEV


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def identity(folder):
    scores = read(folder, "scores")
    p = scores["protocol"]
    return {
        **(
            {"confirmation_minimum_bytes": [1500, 1500, 4000]} if scores["key"] == "inkling" else {}
        ),
        "lock": p["lock_sha256"],
        "selection": p["selection_sha256"],
        "winner": p["winner"],
        "shards": 2,
    }


def inkling_holdout():
    # The original CPython pool is nearly exhausted. Relax file size only,
    # keeping document proportions, token lengths and the full exclusion ledger.
    with sqlite3.connect("file:runs/holdouts.sqlite3?mode=ro", uri=True) as db:
        used = {r[0] for r in db.execute("select digest from seen")}
    groups = []
    for root, ext, n, minimum in [
        (Path(sysconfig.get_path("stdlib")), "py", recipe.PANEL, 1500),
        (Path("/opt/homebrew/share/cmake/Help"), "rst", recipe.PANEL // 2, 1500),
        (Path("/usr/share/man/man1"), "1", recipe.PANEL // 2, 4000),
    ]:
        group = []
        for p in sorted(
            root.rglob("*." + ext),
            key=lambda p: recipe.mp.ex.sf.sha(
                ("inkling/confirm1/" + str(p.relative_to(root))).encode()
            ),
        ):
            if (
                "site-packages" in p.parts
                or "encodings" in p.parts
                or not p.is_file()
                or p.stat().st_size <= minimum
            ):
                continue
            digest = ev.digest(p)
            if digest in used or (ext == "1" and len(recipe.render(p, p.read_bytes())) < 2000):
                continue
            used.add(digest)
            group.append(p)
            if len(group) == n:
                break
        if len(group) != n:
            raise ValueError("Insufficient unused documents")
        groups.append(group)
    py, cm, manual = groups
    return [p for row in zip(cm, py[::2], manual, py[1::2], strict=True) for p in row]


def paths(key, folder):
    from scripts.verify_shortlist_experts import verify

    verify(folder, set(), quiet=True)
    lock = read(folder, "lock")
    if (
        lock["model"] != key
        or lock["policy"] != json.loads(json.dumps(recipe.policy(key)))
        or "frozen" in lock
    ):
        raise ValueError("Expected a matching original teacher refit")
    prefix = lock["documents"][:SPLIT]
    found = locate(prefix)
    new = inkling_holdout() if key == "inkling" else recipe.documents(key)[SPLIT:]
    return [found[r["source"]] for r in prefix] + new, prefix


def locate(prefix):
    names = {r["name"] for r in prefix}
    found = {}
    for root in [
        Path(sysconfig.get_path("stdlib")),
        Path("/opt/homebrew/share/cmake/Help"),
        Path("/usr/share/man/man1"),
    ]:
        for path in root.rglob("*"):
            if path.name in names and path.is_file() and "site-packages" not in path.parts:
                found[ev.digest(path)] = path
    return found


def match(selection, rebuilt):
    for field in ("layouts", "banks", "adapters", "visits", "calibration_routes"):
        if selection[field] != rebuilt[field]:
            raise ValueError(f"Frozen {field} changed")


def before_scoring(folder, ledger):
    rebuilt = {
        "layouts": ledger.layouts,
        "banks": ledger.proof,
        "adapters": ledger.adapters,
        "visits": ledger.visits,
        "calibration_routes": ledger.trace,
    }
    match(read(folder, "selection"), json.loads(json.dumps(rebuilt)))


def combine(rows, name):
    a = rows[0][name]
    if len(rows) != 2 or any(
        len(r[name]["per_chunk_nll"]) != recipe.PANEL or r[name]["bytes"] != a["bytes"]
        for r in rows
    ):
        raise ValueError("Incomplete or mismatched shards")
    return {
        "per_chunk_nll": [x for r in rows for x in r[name]["per_chunk_nll"]],
        "bytes": a["bytes"],
        **{k: sum(r[name][k] for r in rows) / 2 for k in ("top1", "kl")},
    }


def confirm(parent, shards):
    from scripts.shortlist_joint_report import assess
    from scripts.verify_shortlist_experts import verify

    verify(parent, set(), quiet=True)
    ref = read(parent, "lock")
    chosen = identity(parent)
    if "frozen" in ref or len(shards) != chosen["shards"]:
        raise ValueError("Expected original and two fresh shards")
    seen = {row[k] for row in ref["documents"] for k in ("source", "window")}
    parts = []
    for path in shards:
        verify(path, set(), quiet=True)
        lock = read(path, "lock")
        if (
            lock.get("frozen") != chosen
            or lock["documents"][:SPLIT] != ref["documents"][:SPLIT]
            or lock["policy"] != ref["policy"]
            or lock["model"] != ref["model"]
        ):
            raise ValueError("Confirmation binding mismatch")
        match(read(parent, "selection"), read(path, "selection"))
        if identity(path)["winner"] != chosen["winner"]:
            raise ValueError("Selection changed")
        for doc in lock["documents"][SPLIT:]:
            for k in ("source", "window"):
                if doc[k] in seen:
                    raise ValueError("Confirmation reuse")
                seen.add(doc[k])
        parts.append(read(path, "panels"))
    result = []
    for group in zip(*parts, strict=True):
        rows = {name: combine(group, name) for name in recipe.ARMS}
        for row in rows.values():
            row["paired"] = ev.paired(rows["input"], row)
            row["diagnostic"] = {}
        name = chosen["winner"]
        rows[name]["diagnostic"]["next_token_accuracy"] = (
            sum(r[name]["diagnostic"]["next_token_accuracy"] for r in group) / 2
        )
        result.append(
            {
                **assess(rows, name),
                "control_top1": rows["target"]["top1"],
                "documents": 2 * recipe.PANEL,
            }
        )
    return {
        **chosen,
        "bytes": rows[name]["bytes"],
        "panels": result,
        "both_pass": rows[name]["bytes"] <= recipe.mp.base.LIMITS[ref["model"]]
        and all(r["ppl_pass"] and r["gain_pp"] > 0 for r in result),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("shards", nargs=2, type=Path)
    args = parser.parse_args()
    print(json.dumps(confirm(args.parent, args.shards), allow_nan=False, indent=2))
