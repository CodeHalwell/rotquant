"""Build source-pinned verification inputs, predict without labels and score pairs."""

from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from .holdouts import claim_holdout, record_development, require_reservation
from .suite_sources import SOURCES, adapt, load_rows


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()


def _fingerprint(text):
    normal = " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())
    return _sha(normal.encode())


def _size(count, batch):
    if type(count) is not int or count < 1 or type(batch) is not int or batch < 0:
        raise ValueError("Supply a positive count and a nonnegative batch number")


def _write(path, raw):
    with path.open("xb") as handle:
        handle.write(raw)
    return _sha(raw)


def _jsonl(rows):
    return b"".join(_canonical(row) + b"\n" for row in rows)


def _finish(root, info):
    digest = _write(root / "manifest.json", _canonical(info) + b"\n")
    return {"directory": str(root), "pin": digest, "counts": info["counts"]}


def corpus(task, *, output, count, batch=0, min_chars=512):
    """Export SDK inputs. Reuse fixed development cases and advance only the holdout."""
    _size(count, batch)
    if count < 2 or type(min_chars) is not int or min_chars < 2 or SOURCES[task].metric != "corpus":
        raise ValueError("Expected a corpus, count >= 2 and min_chars >= 2")
    root = Path(output)
    root.mkdir(parents=True, mode=0o700)
    roles = ("calibration", "selection", "confirmation")
    groups = {name: [] for name in roles}
    seen = set()
    urls = set()

    def take(rows, fixed=None):
        for row in rows:
            text = row["text"].strip()
            doc = _fingerprint(text)
            url = row.get("url")
            if len(text) < min_chars or doc in seen or (url and url in urls):
                continue
            seen.add(doc)
            if url:
                urls.add(url)
            role = fixed or roles[int(doc[:8], 16) % len(roles)]
            if len(groups[role]) < count * (1 + (batch if role == "confirmation" else 0)):
                groups[role].append({"id": doc, "text": text})
            if fixed:
                if len(groups[role]) >= count * (1 + (batch if role == "confirmation" else 0)):
                    return
            elif all(
                len(groups[k]) >= count * (1 + (batch if k == "confirmation" else 0)) for k in roles
            ):
                return
        raise ValueError(f"Insufficient distinct {task} documents")

    if task == "wikitext":
        for split, role in zip(("train", "validation", "test"), roles):
            take(load_rows(task, split=split), role)
    else:
        take(load_rows(task))
    dev = [dict(item, split=role) for role in roles[:2] for item in groups[role]]
    holdout = groups["confirmation"][batch * count :]
    files = {
        "development.jsonl": _write(root / "development.jsonl", _jsonl(dev)),
        "confirmation.jsonl": _write(root / "confirmation.jsonl", _jsonl(holdout)),
    }
    return _finish(
        root,
        {
            "format": "rotquant-corpus-v1",
            "source": asdict(SOURCES[task]),
            "task": task,
            "splits": dict(zip(roles, ("train", "validation", "test")))
            if task == "wikitext"
            else dict.fromkeys(roles, SOURCES[task].split),
            "counts": dict.fromkeys(roles, count),
            "batch": batch,
            "min_chars": min_chars,
            "files": files,
        },
    )


def _image(image):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _ordered(task, role):
    source = enumerate(load_rows(task))
    if SOURCES[task].metric != "intent":
        yield from source
        return
    # Upstream intent rows can be sorted by class. Round-robin over classes
    # *after* the role partition so each has a turn even in a small run.
    groups = defaultdict(list)
    for idx, row in source:
        key = _fingerprint(row["text"])
        if (int(key[:8], 16) % 2 == 1) == (role == "confirmation"):
            groups[row["answer"]].append((key, idx, row))
    for group in groups.values():
        group.sort(reverse=True)
    classes = sorted(groups, key=_fingerprint)
    while any(groups.values()):
        for label in classes:
            if groups[label]:
                _, idx, row = groups[label].pop()
                yield idx, row


def _cases(task, role, count, batch, root, files, seen):
    """Partition by stable source identity before any stage sees ground truth."""
    remaining = batch * count
    chosen = []
    for idx, row in _ordered(task, role):
        prompt, answer, options, images, group = adapt(task, row)
        payloads = [_image(x) for x in images]
        image_ids = [_sha(x) for x in payloads]
        key = _fingerprint(prompt)
        if image_ids:
            key = _sha(_canonical([key, image_ids]))
        source = _fingerprint(group) if group is not None else (image_ids or [key])[0]
        aliases = {source, key, *image_ids}
        if not seen.isdisjoint(aliases):
            continue
        seen.update(aliases)
        if (int(source[:8], 16) % 2 == 1) != (role == "confirmation"):
            continue
        if remaining:
            remaining -= 1
            continue
        item = {
            "id": f"{task}-{key}",
            "task": task,
            "prompt": prompt,
            "answer": answer,
            "source_row": idx,
            "aliases": sorted(aliases),
        }
        if options:
            item["options"] = options
        if images:
            (root / "images").mkdir(exist_ok=True)
            item["images"] = []
            for digest, raw in zip(image_ids, payloads):
                name = f"images/{digest}.png"
                if name not in files:
                    files[name] = _write(root / name, raw)
                item["images"].append(name)
        chosen.append(item)
        if len(chosen) == count:
            return chosen
    raise ValueError(f"Insufficient distinct {task} cases for {role} batch {batch}")


def _aliases(cases):
    return [alias for case in cases for alias in case["aliases"]]


def _public(case):
    return {k: v for k, v in case.items() if k in ("id", "task", "prompt", "options", "images")}


def prepare(
    tasks, *, output, ledger, count, role, batch=0, teacher_sha256=None, candidate_sha256=None
):
    """Freeze a batch. Confirmation requires pinned model identities before scoring."""
    _size(count, batch)
    if role not in {"selection", "confirmation"}:
        raise ValueError("Expected selection or confirmation")
    if (
        not tasks
        or len(tasks) != len(set(tasks))
        or any(SOURCES[t].metric == "corpus" for t in tasks)
    ):
        raise ValueError("Expected distinct non-corpus tasks")
    pins = {"teacher": teacher_sha256, "candidate": candidate_sha256}
    if (role == "confirmation" or any(pins.values())) and not all(
        re.fullmatch("[0-9a-f]{64}", value or "") for value in pins.values()
    ):
        raise ValueError("Supply both teacher and candidate SHA-256 pins")
    root = Path(output)
    root.mkdir(parents=True, mode=0o700)
    files, seen = {}, set()
    rows = [case for task in tasks for case in _cases(task, role, count, batch, root, files, seen)]
    aliases = _aliases(rows)
    info = {
        "format": "rotquant-task-suite-v1",
        "role": role,
        "batch": batch,
        "models": pins,
        "sources": {task: asdict(SOURCES[task]) for task in tasks},
        "counts": dict.fromkeys(tasks, count),
        "files": files,
    }
    prompts = _jsonl(_public(case) for case in rows)
    cases = _jsonl(rows)
    files.update({"cases.jsonl": _sha(cases), "prompts.jsonl": _sha(prompts)})
    handle = _sha(_canonical(info))
    if role == "confirmation":
        receipt = claim_holdout(
            ledger, development=[], confirmation=aliases, run_id=handle, skip_reused=True
        )
        if not receipt["fresh"]:
            raise ValueError("Verification cases already spent. Supply another batch")
    else:
        record_development(ledger, development=aliases, run_id=handle)
    info["reservation"] = handle
    _write(root / "cases.jsonl", cases)
    _write(root / "prompts.jsonl", prompts)
    return _finish(root, info)


def _read(root, name, digest):
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Invalid suite path")
    raw = path.read_bytes()
    if _sha(raw) != digest:
        raise ValueError(f"Digest mismatch in {name}")
    return raw


def _load(suite, pin, *, labels):
    root = Path(suite)
    raw = _read(root, "manifest.json", pin)
    manifest = json.loads(raw)
    if manifest["format"] != "rotquant-task-suite-v1":
        raise ValueError("Invalid verification manifest")
    frozen = {k: v for k, v in manifest.items() if k != "reservation"}
    if _sha(_canonical(frozen)) != manifest["reservation"]:
        raise ValueError("Changed verification reservation")
    # The ledger's score marker uses the manifest file digest. Accept exactly
    # the bytes emitted by _finish so a reservation has only one possible pin.
    if raw != _canonical(manifest) + b"\n":
        raise ValueError("Expected a canonical verification manifest")
    for name, value in manifest["sources"].items():
        if asdict(SOURCES[name]) != value:
            raise ValueError(f"Changed source for {name}")
    filename = "cases.jsonl" if labels else "prompts.jsonl"
    rows = [
        json.loads(line) for line in _read(root, filename, manifest["files"][filename]).splitlines()
    ]
    if labels:
        prompts = _read(root, "prompts.jsonl", manifest["files"]["prompts.jsonl"])
        if prompts != _jsonl(_public(case) for case in rows):
            raise ValueError("Verification prompts differ from the frozen cases")
    for item in rows:
        for path in item.get("images", []):
            _read(root, path, manifest["files"][path])
    return manifest, rows


def predict(*, suite, pin, predictor, output, model_sha256=None):
    """Call a supplied adapter once per label-free prompt. Save one JSON object per ID."""
    info, rows = _load(suite, pin, labels=False)
    if model_sha256 not in info["models"].values():
        raise ValueError("Unrecognised model pin")
    with Path(output).open("xb") as stream:
        for item in rows:
            ident = item["id"]
            result = predictor(item)
            if result.get("id", ident) != ident:
                raise ValueError("Mismatched case ID")
            stream.write(_canonical({**result, "id": ident, "model_sha256": model_sha256}) + b"\n")


def score(*, suite, pin, teacher, candidate, ledger, output):
    """Strictly align all cases and consume a frozen confirmation exactly once."""
    from .suite_metrics import compare

    info, rows = _load(suite, pin, labels=True)
    target = Path(output)
    if target.exists():
        raise FileExistsError(output)
    predictions, hashes = {}, {}
    expected = {row["id"] for row in rows}
    for arm, path in (("teacher", teacher), ("candidate", candidate)):
        data = Path(path).read_bytes()
        hashes[arm] = _sha(data)
        parsed = [json.loads(line) for line in data.splitlines()]
        lookup = {r["id"]: r for r in parsed}
        if len(parsed) != len(lookup) or set(lookup) != expected:
            raise ValueError(f"Missing, extra or duplicate {arm} predictions")
        if info["models"][arm] and any(
            row.get("model_sha256") != info["models"][arm] for row in parsed
        ):
            raise ValueError(f"Wrong {arm} model identity")
        predictions[arm] = lookup
    if info["role"] == "confirmation":
        require_reservation(ledger, confirmation=_aliases(rows), run_id=info["reservation"])
        receipt = claim_holdout(
            ledger, development=[], confirmation=["score:" + pin], run_id="score:" + pin
        )
        if not receipt["fresh"]:
            raise ValueError("Confirmation already scored")
    else:
        record_development(ledger, development=_aliases(rows), run_id=info["reservation"])
    metrics = {}
    for task in info["sources"]:
        subset = [r for r in rows if r["task"] == task]
        metrics[task] = compare(task, subset, predictions["teacher"], predictions["candidate"])
    report = {
        "suite_sha256": pin,
        "predictions_sha256": hashes,
        "models": info["models"],
        "role": info["role"],
        "metrics": metrics,
    }
    _write(target, _canonical(report) + b"\n")
    return report
