"""Validate mixed expert byte budgets, document separation and paired scores offline."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts import shortlist_eval as ev
from scripts import shortlist_experts as ex
from scripts import shortlist_gguf as hub


def require(value, label):
    if not value:
        raise ValueError(label)


def check_rows(rows, n):
    for arm, report in rows.items():
        losses = report["per_chunk_nll"]
        require(len(losses) == n and math.isclose(math.exp(sum(losses) / n), report["ppl"]), arm)
        paired = ev.paired(rows["input"], report)
        for key, val in paired.items():
            expected = report["paired"][key]
            if isinstance(val, list):
                require(
                    len(expected) == len(val)
                    and all(
                        math.isclose(x, y, abs_tol=1.0e-9)
                        for x, y in zip(val, expected, strict=True)
                    ),
                    key,
                )
            elif isinstance(val, float):
                require(math.isclose(val, expected, abs_tol=1.0e-9), key)
            else:
                require(val == expected, key)


def verify(folder, seen, *, quiet=False):
    scores = json.loads((folder / "scores.json").read_bytes())
    lock = json.loads((folder / "lock.json").read_bytes())
    selection = json.loads((folder / "selection.json").read_bytes())
    p = scores["protocol"]
    key = scores["key"]
    index = hub.load(key)
    require(
        index["sha256"] == scores["source_sha256"] == scores["reference"]["sha256"], "reference"
    )
    recovery = scores["format"] == "rq-expert-recovery-1"
    require(
        (recovery or scores["format"] == "rq-mixed-experts-1") and lock["model"] == key,
        "wrong model",
    )
    require(ev.digest(folder / "selection.json") == p["selection_sha256"], "selection")
    require(ev.digest(folder / "lock.json") == p["lock_sha256"] == selection["reservation"], "lock")
    refit = recovery and lock["policy"]["version"] == "teacher-1"
    multi = refit or (recovery and lock["policy"]["version"] == "multipass-2")
    joint = multi or (recovery and lock["policy"]["version"] in ("joint-1", "joint-2"))
    if multi:
        if refit:
            from scripts import shortlist_teacher as mp

            require(scores["codec_sha256"] == lock["policy"]["scalar_sha256"], "teacher codec")
        else:
            from scripts import shortlist_multipass as mp

        count = 2 * mp.PANEL
    else:
        count = ex.TEST * (2 if joint else 1)
    require(p["fresh"] and not p["overlap_count"] and p["documents"] == count, "reused panel")
    docs = lock["documents"]
    require(
        len(docs) == ex.CAL + ex.DEV + count
        and lock["calibration"] == ex.CAL
        and lock["development"] == ex.DEV,
        "split",
    )
    for row in docs:
        for kind in ("source", "window"):
            require(row[kind] not in seen, "repeated document or token window")
            seen.add(row[kind])
    digest = hashlib.sha256(
        "\n".join(sorted(row["source"] for row in docs[-count:])).encode()
    ).hexdigest()
    require(p["digest"] == digest, "test documents")
    require(scores["targets"] == count * 48, "targets")
    dev = selection["dev"]
    require(set(dev) == set(selection["layouts"]) == set(selection["stats"]), "arm coverage")
    if recovery:
        scales = lock["policy"]["version"] == "expert-distill-2"
        if multi:
            rec = mp
            trace = selection["calibration_routes"]
            require(
                set(trace) == ({str(i) for i in range(6, 18)} if key == "inkling" else set()),
                "calibration layers",
            )
            for hashes in trace.values():
                require(
                    len(hashes) == 3 and all(len(bytes.fromhex(h)) == 32 for h in hashes),
                    "calibration visits",
                )
        elif lock["policy"]["version"] == "joint-2":
            from scripts import shortlist_protected as rec
        elif joint:
            from scripts import shortlist_joint as rec
        elif scales:
            from scripts import shortlist_distill as rec
        else:
            from scripts import shortlist_recovery as rec

        require(lock["policy"] == json.loads(json.dumps(rec.policy(key))), "recovery policy")
        require(
            p["holdout_arms"] == list(rec.ARMS)
            and set(scores["scores"]) == set(dev) == set(rec.ARMS),
            "recovery arms",
        )
        visits = (
            list(range(9, 40))
            if key == "lfm"
            else [4, 5] + list(range(6, 18)) * 3 + list(range(18, 24))
        )
        require(selection["visits"] == visits, "physical layer visits")
        for arm, control in rec.PAIRS.items():
            require(selection["layouts"][arm] == selection["layouts"][control], "control precision")
            for bank in selection["layouts"][arm]:
                if (scales or (joint and arm == "fit_target")) and (
                    refit or ".ffn_down_exps." in bank
                ):
                    require(
                        selection["banks"][arm + "/" + bank][0]
                        == selection["banks"][control + "/" + bank][0],
                        "fixed-size scales",
                    )
                    continue
                require(
                    selection["banks"][arm + "/" + bank]
                    == selection["banks"][control + "/" + bank],
                    "control bytes",
                )
        if joint:
            winner = rec.choose(dev, key)
            require(winner == selection["winner"] == p["winner"], "joint selection")
            require(ev.digest(folder / "panels.json") == p["panels_sha256"], "panel digest")
            panels = json.loads((folder / "panels.json").read_bytes())
            require(len(panels) == 2, "panel count")
            for rows in panels:
                require(set(rows) == set(dev), "panel arms")
                check_rows(rows, count // 2)
                for arm, row in rows.items():
                    require(row["bytes"] == dev[arm]["bytes"], "panel size")
            for arm, metrics in rec.merge(panels).items():
                require(
                    all(scores["scores"][arm][k] == v for k, v in metrics.items()), "pooled metrics"
                )
        else:
            winner = "fit_target" if scales else "repair_target"
    else:
        winner = ex.choose(dev)
        require(selection["winner"] == winner == p["winner"], "selection rule")
        require(
            set(scores["scores"]) == ({a for a in dev if not a.startswith("save")} | {winner}),
            "holdout arms",
        )
    check_rows(dev, ex.DEV)
    check_rows(scores["scores"], count)
    require(selection["banks"] == scores["bank_sha256"], "bank hashes")
    expected = set()
    for arm, layout in selection["layouts"].items():
        row = dev[arm]
        header = b""
        if layout:
            header = (
                json.dumps(
                    {
                        "format": "rq-mixed-experts-v1",
                        "source": index["sha256"],
                        "banks": sorted(layout),
                        "group": 128,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
                + b"\n"
            )
            header += b"".join(bytes(layout[k]) for k in sorted(layout))
        require(
            len(header) == row["header_bytes"]
            and hashlib.sha256(header).hexdigest() == row["header_sha256"],
            "expert tags",
        )
        size = index["bytes"] + len(header)
        for name, tags in layout.items():
            t = index["tensors"][name]
            count = t["shape"][-1]
            require(len(tags) == count and set(tags) <= {0, 2, 3}, "invalid expert map")
            stored = sum(
                t["bytes"] // count if b == 0 else math.prod(t["shape"][:-1]) // 128 * (2 + 16 * b)
                for b in tags
            )
            expected.add(arm + "/" + name)
            require(selection["banks"][arm + "/" + name][0] == stored, "wrong bank size")
            size += stored - t["bytes"]
        if recovery:
            adapters = selection["adapters"][arm]
            extra = (
                len(json.dumps(adapters, sort_keys=True, separators=(",", ":")).encode())
                if adapters
                else 0
            )
            require(len({a["visit"] for a in adapters}) == len(adapters), "duplicate adapter")
            for a in adapters:
                require(a["layer"] == visits[a["visit"]] and a["guard_ratio"] <= 0.999, "guard")
                path = folder / f"{arm}-{a['visit']}.fp16"
                require(
                    path.stat().st_size
                    == a["bytes"]
                    == 4 * a["rank"] * (2048 if key == "lfm" else 2304),
                    "adapter length",
                )
                require(ev.digest(path) == a["sha256"], "adapter bytes")
                extra += a["bytes"]
            require(extra == row.get("adapter_bytes", 0), "adapter accounting")
            size += extra
        require(row["bytes"] == size, "package byte count")
        if arm in scores["scores"]:
            require(scores["scores"][arm]["bytes"] == size, "selected package")
    require(set(selection["banks"]) == expected, "bank coverage")
    require(dev[winner]["bytes"] < ex.PRIOR[key], "no size improvement")
    if not quiet:
        print(folder, winner, dev[winner]["bytes"], scores["scores"][winner]["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directories", type=Path, nargs="+")
    used = set()
    for path in parser.parse_args().directories:
        verify(path, used)
