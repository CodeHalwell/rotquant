"""Verify Qwen4 score receipts and recompute matched C4 perplexity comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_confirm as confirm
from scripts import qwen4_unsloth as gg
from scripts.audit_qwen4_moe import MODEL, REVISION
from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_full_metrics import _paired

TRIALS = {"e15": "under15", "e18": "under18", "e20": "under2075"}
FOLLOW_UPS = {"r15": "adjusted", "r18": "adjusted", "r20": "adjusted", "b18": "balanced"}
# Test rows alone, extracted from the frozen teacher lock without calibration rows.
TEST = "85fb8e1901dfb41d6e2f31981c654abd0da3bf9bbf8d2cd7be4ddee00dd5a88a"
SOURCE = "5754d54108838c66e904365697f25be902e804ec4d08b5725efd4df336cfe4cc"


def _check(condition, label):
    if not condition:
        raise ValueError(f"Invalid Qwen4 comparison input: {label}")


def _json(path, digest=None):
    if digest is not None:
        _check(sha(path) == digest, f"hash of {path}")
    return json.loads(path.read_bytes())


def _tensors(path, digest):
    _check(sha(path) == digest, f"hash of {path}")
    return load_file(path, device="cpu")


def _matches(saved, actual):
    """Allow only floating point round-off across the two evaluation hosts."""
    if isinstance(actual, dict):
        return isinstance(saved, dict) and all(
            k in saved and _matches(saved[k], v) for k, v in actual.items()
        )
    if isinstance(actual, list):
        return (
            isinstance(saved, list)
            and len(saved) == len(actual)
            and all(_matches(a, b) for a, b in zip(saved, actual, strict=True))
        )
    if isinstance(actual, float):
        return isinstance(saved, (float, int)) and math.isclose(saved, actual, abs_tol=1e-10)
    return saved == actual


def _model(root, trial, digest):
    """Candidate weights may be remote. Check every available local selection receipt."""
    folder = root / trial
    evidence = {"lock_sha256": digest}
    if not folder.exists():
        return evidence
    lock = _json(folder / "lock.json", digest)
    _check(lock["teacher_lock"] == gg.LOCK and lock["artifact_bytes"] > 0, "candidate lock")
    evidence.update(lock)
    recipe = folder / "recipe.json"
    manifest = folder / "model" / "manifest.json"
    for path, key in ((recipe, "recipe_sha256"), (manifest, "manifest_sha256")):
        if not path.exists():
            continue
        item = _json(path, lock[key])
        spec = item["spec"]
        _check(
            spec["name"] == folder.name
            and item["source_sha256"] == SOURCE
            and lock["artifact_bytes"] <= spec["target"],
            f"{trial} recipe or budget",
        )
        if path == manifest:
            _check(
                (item["model"], item["revision"], item["tokenizer_sha256"])
                == (MODEL, REVISION, gg.TOKENIZER),
                f"{trial} manifest",
            )
        if "spec" in evidence:
            _check(evidence["spec"] == spec, f"{trial} selection changed")
        evidence["spec"] = spec
    return evidence


def _rot(root, name, trial):
    base = root / name
    receipt = _json(base / "receipt.json")
    report = _json(base / "report.json", receipt["report_sha256"])
    original = _json(base / "quality.json")
    _check(all(report.get(k) == v for k, v in original.items()), f"{name} report and quality")
    extra = _json(base / "confirm" / "quality.json", receipt["confirm_sha256"])
    _check(
        extra["source_sha256"] == SOURCE and extra["records_sha256"] == gg.EXTRA,
        f"{name} confirmation provenance",
    )
    evidence = _model(root, trial, receipt["lock_sha256"])
    evidence.update(
        receipt_sha256=sha(base / "receipt.json"),
        report_sha256=receipt["report_sha256"],
        confirm_sha256=receipt["confirm_sha256"],
    )
    results = []
    for folder, record in ((base, original), (base / "confirm", extra)):
        _check((record["model"], record["revision"]) == (MODEL, REVISION), f"{name} model")
        data = _tensors(folder / "routes.safetensors", record["routes_sha256"])
        results.append((data, record))
    return evidence, results


def _shards(root, variant, checked):
    """Authenticate optional local weights, hashing the hard-linked second shard once."""
    shards = []
    for i, (size, digest) in enumerate((gg.FIRST[variant], gg.SECOND), 1):
        name = gg._name(variant, i)
        shards.append({"name": name, "bytes": size, "sha256": digest})
        path = root / "shards" / name
        if path.exists():
            st = path.stat()
            _check(st.st_size == size, f"size of {path}")
            key = (st.st_dev, st.st_ino)
            if key not in checked:
                checked[key] = sha(path)
            _check(checked[key] == digest, f"hash of {path}")
    return shards


def _check_gguf_files(base, report, raw, suffix):
    for file, field in (
        ("ids.i64", "input_ids_i64_sha256"),
        ("tokens.bin", "token_map_sha256"),
        ("score", "executable_sha256"),
        ("native.log", "native_log_sha256"),
    ):
        if (base / file).exists():
            digest = report[field] if field in report else report["runtime"][field]
            _check(sha(base / file) == digest, f"hash of {base / file}")
    if suffix == "extra" and any((base / f"ids-{i}.i64").exists() for i in (0, 1)):
        _check(
            b"".join((base / f"ids-{i}.i64").read_bytes() for i in (0, 1)) == raw,
            "split GGUF inputs",
        )


def _gguf(root, variant, checked):
    shards = _shards(root, variant, checked)
    size = sum(s["bytes"] for s in shards)
    evidence = {"artifact_bytes": size, "shards": shards}
    results = []
    for suffix, protocol, expected in (
        ("metal", "paired", {"teacher_sha256": gg.TEACHER}),
        ("extra", "extra", {"extra_canonical_sha256": gg.EXTRA}),
    ):
        base = root / f"{variant}-{suffix}"
        path = base / "report.json"
        report = _json(path)
        if (base / "inputs.json").exists():
            _check(_matches(report, _json(base / "inputs.json")), f"{variant} frozen inputs")
        _check(
            report["variant"] == variant
            and report["protocol"] == f"qwen4-gguf-c4-{protocol}-v1"
            and report["repo"] == gg.REPO
            and report["revision"] == gg.REVISION
            and report["artifact_bytes"] == size
            and report["shards"] == shards
            and report["tokenizer_sha256"] == gg.TOKENIZER
            and report["token_map_sha256"] == gg.VOCAB_MAP
            and report["reference"] == {"lock_sha256": gg.LOCK, **expected},
            f"{variant} {suffix} identity",
        )
        data = _tensors(base / "scores.safetensors", report["scores_sha256"])
        raw = data["input_ids"].numpy().astype("<i8", copy=False).tobytes()
        _check(hashlib.sha256(raw).hexdigest() == report["input_ids_i64_sha256"], "GGUF ID hash")
        _check_gguf_files(base, report, raw, suffix)
        evidence[suffix + "_report_sha256"] = sha(path)
        results.append((data, report))
    return evidence, results


def _teacher(root, extra, digest, first):
    """Bind the external teacher when retained, otherwise compare all embedded copies."""
    if extra:
        path = root / "extra.safetensors"
        if path.exists():
            _check(sha(path) == digest, "confirmation teacher hash")
            teacher, _, source = confirm._read_teacher(path)
            _check(source == SOURCE, "confirmation teacher source")
            return teacher
    else:
        folder = root / "baseline"
        if (folder / "lock.json").exists():
            lock = _json(folder / "lock.json", gg.LOCK)
            _check(lock["teacher"]["sha256"] == gg.TEACHER, "teacher lock")
        if (folder / "teacher.safetensors").exists():
            return _tensors(folder / "teacher.safetensors", gg.TEACHER)
    return {
        "input_ids": first["input_ids"],
        **{k: first["teacher_" + k] for k in ("nll", "ids", "scores")},
    }


def _check_pair(name, data, report, teacher, extra, digest, rows):
    ids = teacher["input_ids"]
    x = data["input_ids"]
    _check(
        x.dtype == ids.dtype and torch.equal(x, ids) and report["held_out_tokens"] == ids.numel(),
        f"{name} token IDs",
    )
    if name not in gg.FIRST:
        if extra:
            _check(
                report["rows"] == rows and report["teacher_sha256"] == digest,
                f"{name} confirmation teacher or rows",
            )
        for key in ("ids", "scores"):
            value = data["teacher_" + key]
            _check(
                value.dtype == teacher[key].dtype and torch.equal(value, teacher[key]),
                f"{name} teacher routing {key}",
            )
    else:
        _check(report["test_rows"] == rows, f"{name} row labels")
    if name not in gg.FIRST or not extra or "teacher_nll" in data:
        y = data["teacher_nll"]
        _check(y.dtype == torch.float32 and torch.equal(y, teacher["nll"]), f"{name} teacher NLL")


def _split(root, runs, extra):
    current = {k: v[int(extra)] for k, v in runs.items()}
    first, record = current[next(iter(TRIALS))]
    digest = record["teacher_sha256"] if extra else gg.TEACHER
    teacher = _teacher(root, extra, digest, first)
    rows = current[next(iter(gg.FIRST))][1]["test_rows"]
    ids = teacher["input_ids"]
    count = gg.DOCS * (2 if extra else 1)
    _check(
        ids.shape == (count, gg.WIDTH) and ids.dtype == torch.long and len(rows) == count,
        "teacher window shape",
    )
    labels = [
        {"split": "test", "row": r, "ids": t} for r, t in zip(rows, ids.tolist(), strict=True)
    ]
    _check(confirm._digest(labels) == (gg.EXTRA if extra else TEST), "frozen C4 rows and token IDs")
    losses = {"teacher": teacher["nll"]}
    for name, (data, report) in current.items():
        _check_pair(name, data, report, teacher, extra, digest, rows)
        losses[name] = data["nll"]
    for name, loss in losses.items():
        _check(
            loss.dtype == torch.float32
            and loss.shape == (count, gg.WIDTH - 1)
            and torch.isfinite(loss).all()
            and loss.min() >= 0,
            f"{name} losses",
        )
    return rows, losses


def _compare(rows, losses):
    names = [k for k in losses if k != "teacher"]
    relative = {n: _paired(losses["teacher"], losses[n]) for n in names}
    pairs = {}
    for name in names:
        pairs[name] = {}
        for ref in names:
            if name == ref:
                continue
            pair = _paired(losses[ref], losses[name])
            pairs[name][ref] = {
                k: pair[k] for k in ("delta_nll", "ppl_change_percent", "paired_bootstrap")
            }
    return {
        "rows": rows,
        "targets": losses["teacher"].numel(),
        "vs_teacher": relative,
        "pairwise": pairs,
    }


def _follow_up(root, name, evidence):
    from scripts.qwen4_small_recover import calibration, choose

    folder = Path("variants") / name
    path = folder / FOLLOW_UPS[name]
    info, runs = _rot(root, name, path)
    meta = _json(root / path / "model/manifest.json", info["manifest_sha256"])
    recipe = _json(root / path / "recipe.json", info["recipe_sha256"])
    base = "e" + name[1:]
    trial = _json(root / TRIALS[base] / "recipe.json", evidence[base]["recipe_sha256"])
    parent = _json(root / TRIALS[base] / "model/manifest.json", evidence[base]["manifest_sha256"])
    _check(parent["layers"] == meta["layers"], "follow-up changed packed experts")
    _check(trial["layers"] == recipe["layers"], "follow-up changed expert selection")
    _check(info["spec"]["target"] == trial["spec"]["target"], "follow-up budget")
    if name == "b18":
        parents = {v: evidence[k]["lock_sha256"] for k, v in TRIALS.items()}
        _check(recipe["rebalance"]["parents"] == parents, "rebalance source locks")
        rich = _json(root / "under2075/recipe.json", evidence["e20"]["recipe_sha256"])
        _check(meta["body"] == rich["body"], "rebalance body")
        info["rebalance"] = recipe["rebalance"]
    else:
        sweep = _json(root / folder / "calibration.json")
        _check(sweep["lock_sha256"] == evidence[base]["lock_sha256"], "gain source")
        rows = [r["row"] for r in calibration(root / "baseline")]
        _check(sweep["rows"] == rows and sweep["teacher_lock"] == gg.LOCK, "gain windows")
        idx = choose(sweep["trials"])
        _check(sweep["selected"] == idx and idx > 0, "gain selection")
        _check(meta["expert_gains"] == sweep["trials"][idx]["gains"], "gain values")
        _check(all(meta[k] == trial[k] for k in ("body", "table")), "gain changed auxiliaries")
        info["calibration"] = sweep
    return info, runs


def compare(root, unsloth, follow_ups=()):
    root, unsloth = Path(root), Path(unsloth)
    evidence, runs, checked = {}, {}, {}
    for name, trial in TRIALS.items():
        evidence[name], runs[name] = _rot(root, name, trial)
    for name in follow_ups:
        _check(name in FOLLOW_UPS and name not in runs, "unknown or duplicate follow-up")
        evidence[name], runs[name] = _follow_up(root, name, evidence)
    _check(len({e["lock_sha256"] for e in evidence.values()}) == len(runs), "duplicate locks")
    for variant in gg.FIRST:
        evidence[variant], runs[variant] = _gguf(unsloth, variant, checked)
    report = {
        "protocol": "qwen4-paired-c4-v1",
        "teacher": {
            "model": MODEL,
            "revision": REVISION,
            "source_sha256": SOURCE,
            "original8": {
                "records_sha256": TEST,
                "teacher_sha256": gg.TEACHER,
                "verified_external_copy": (root / "baseline/teacher.safetensors").is_file(),
            },
            "extra16": {
                "records_sha256": gg.EXTRA,
                "teacher_sha256": runs[next(iter(TRIALS))][1][1]["teacher_sha256"],
                "verified_external_copy": (root / "extra.safetensors").is_file(),
            },
        },
        "evidence": evidence,
        "unique_gguf_files_verified": len(checked),
        "direction": "pairwise[candidate][reference] reports candidate minus reference "
        "NLL and relative perplexity change. Negative favours the candidate.",
    }
    parts = []
    for idx, label in enumerate(("original8", "extra16")):
        rows, losses = _split(root, runs, bool(idx))
        result = _compare(rows, losses)
        for name, quality in result["vs_teacher"].items():
            expected = quality
            if idx and name in gg.FIRST:
                expected = {k: quality[k] for k in ("documents", "targets", "nll", "ppl")}
            _check(_matches(runs[name][idx][1]["quality"], expected), f"{name} {label} summary")
        report[label] = result
        parts.append(losses)
    rows = report["original8"]["rows"] + report["extra16"]["rows"]
    _check(len(set(rows)) == len(rows), "overlapping test rows")
    pooled = {n: torch.cat([p[n] for p in parts]) for n in parts[0]}
    report["pooled24"] = _compare(rows, pooled)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "unsloth", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--follow-ups", choices=FOLLOW_UPS, nargs="+", default=())
    args = p.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    report = compare(args.root, args.unsloth, args.follow_ups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("comparison", write(args.output, report), flush=True)


if __name__ == "__main__":
    main()
