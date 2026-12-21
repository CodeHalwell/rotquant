"""Check recorded model identities, coverage, holdout separation and paired estimates."""

import argparse
import json
import math
import re
from pathlib import Path

from scripts import glimmer_study as gl
from scripts import shortlist_archive as base
from scripts import shortlist_eval as ev
from scripts import shortlist_gguf as hub
from scripts.verify_shortlist_experts import check_rows, require


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def check_archive(index, row):
    require(row["format"] == "RQGLQK2" and row["round_trip"] is True, "archive format")
    require(
        row["source"] == {k: index[k] for k in ("gguf", "file", "revision", "bytes", "sha256")},
        "archive pin",
    )
    require(
        row["record_count"] == sum(1 for _ in base.segments(index))
        and re.fullmatch("[a-f0-9]{64}", row["archive_sha256"]),
        "archive coverage",
    )
    require(
        0 < row["archive_bytes"] < row["original_codec_bytes"] < index["bytes"], "archive lengths"
    )


def check_lock(index, lock, protocol, ledger=False):
    docs = lock["documents"]
    policy = lock["policy"]
    require(
        lock["model"] == gl.KEY
        and policy["source"] == index["sha256"]
        and policy["version"] == "glimmer-gates-v1"
        and tuple(policy["arms"]) == gl.ARMS,
        "model or policy",
    )
    require(
        lock["calibration"] == policy["cal"] == 0
        and lock["development"] == policy["dev"] == gl.DEV
        and len(docs) == gl.DEV + 2 * gl.PANEL
        and policy["panels"] == [gl.PANEL] * 2
        and policy["length"] == gl.LENGTH,
        "split",
    )
    keys = [r[k] for r in docs for k in ("source", "window")]
    require(
        len(set(keys)) == len(keys) and all(re.fullmatch("[a-f0-9]{64}", k) for k in keys),
        "overlap",
    )
    hold = docs[gl.DEV :]
    require(
        protocol["fresh"] is True
        and protocol["overlap_count"] == 0
        and protocol["documents"] == len(hold)
        and protocol["status"] == "fresh"
        and not protocol["previous_runs"]
        and protocol["digest"] == gl.sf.sha("\n".join(sorted(d["source"] for d in hold)).encode())
        and protocol["run_id"].endswith("/" + protocol["lock_sha256"]),
        "reservation",
    )
    if ledger:
        gl.require_reservation(
            gl.LEDGER, confirmation=keys[2 * gl.DEV :], run_id=protocol["run_id"]
        )


def check_fixed(index, row):
    values = row["direct_decoded_values"]
    total = sum(t["bytes"] // 144 * 256 for t in index["tensors"].values() if t["type"] == "Q4_K")
    frames = sum(1 for _ in base.segments(index))
    require(
        row["format"] == "RQGL135"
        and row["round_trip"] is True
        and row["source"] == {k: index[k] for k in ("gguf", "file", "revision", "bytes", "sha256")}
        and re.fullmatch("[a-f0-9]{64}", row["archive_sha256"]),
        "fixed identity",
    )
    require(
        type(values) is int
        and 0 < values <= total
        and values % 256 == 0
        and row["record_count"] == frames,
        "fixed coverage",
    )
    expected = index["bytes"] - 9 * (values // 256) + base.HEADER.size + frames * base.RECORD.size
    require(row["archive_bytes"] == expected, "fixed payload")
    return {
        "fixed_bytes": expected,
        "direct_decoded_values": values,
        "literal_q4_values": total - values,
    }


def report(folder, ledger=False):
    index = hub.load(gl.KEY)
    archive = read(folder, "lossless")
    check_archive(index, archive)
    fixed = check_fixed(index, read(folder, "fixed")) if (folder / "fixed.json").exists() else {}
    scores = read(folder, "scores")
    lock = read(folder, "lock")
    selection = read(folder, "selection")
    protocol = scores["protocol"]
    require(
        ev.digest(folder / "selection.json") == scores["selection_sha256"]
        and ev.digest(folder / "lock.json") == protocol["lock_sha256"] == selection["reservation"]
        and scores["source_sha256"] == index["sha256"],
        "identity",
    )
    check_lock(index, lock, protocol, ledger)
    frames = selection["frames"]
    require(set(frames) == set(gl.ARMS) and not frames["input"], "arms")
    sizes = {arm: gl.size(index, arm, row) for arm, row in frames.items()}
    require(
        all(
            re.fullmatch("[a-f0-9]{64}", digest)
            for arm in frames.values()
            for _, digest in arm.values()
        ),
        "frame hash",
    )
    dev = selection["dev"]
    require(set(dev) == set(gl.ARMS) and len(scores["panels"]) == 2, "measurements")
    name = gl.choose(dev)
    require(name == selection["winner"] == scores["winner"], "selection")
    for i, rows in enumerate([dev, *scores["panels"]]):
        count = gl.PANEL if i else gl.DEV
        require(set(rows) == ({"input", name} if i else set(gl.ARMS)), "unexpected arm")
        check_rows(rows, count)
        require(rows["input"]["top1"] == 1 and abs(rows["input"]["kl"]) < 1e-6, "teacher")
        for a, r in rows.items():
            matches = r["top1"] * count * (gl.LENGTH // 2)
            require(
                0 <= r["top1"] <= 1
                and abs(matches - round(matches)) < 0.001
                and math.isfinite(r["kl"])
                and r["kl"] >= -1e-6
                and math.isclose(math.log(r["ppl"]), r["nll"], abs_tol=1e-8)
                and r["bytes"] == sizes[a],
                "metrics",
            )
    panels = scores["panels"]
    passed = name != "input" and all(
        max(p[name]["paired"][k] for k in ("change_percent", "one_sided_upper_95_percent")) < 2
        for p in panels
    )
    require(passed == scores["passes_ppl"], "confidence")

    def pool(arm):
        return {"per_chunk_nll": [n for p in panels for n in p[arm]["per_chunk_nll"]]}

    return {
        **fixed,
        "source_bytes": index["bytes"],
        "lossless_bytes": archive["archive_bytes"],
        "variant_bytes": sizes,
        "selected": name,
        "both_pass_ppl": passed,
        "pooled": ev.paired(pool("input"), pool(name)),
        "pooled_top1": sum(p[name]["top1"] for p in panels) / 2,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--ledger", action="store_true")
    args = p.parse_args()
    print(json.dumps(report(args.folder, args.ledger), indent=2, allow_nan=False))
