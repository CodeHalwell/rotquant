"""Small synthetic receipts for frozen, per-token, paired model comparisons."""

import hashlib
import json
import math
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts import qwen4_small_compare as compare

gg, confirm = compare.gg, compare.confirm


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return compare.sha(path)


def _records(count, start):
    return [
        {"row": j, "split": "test", "ids": list(range(j, j + gg.WIDTH))}
        for j in range(start, start + count)
    ]


def _teacher(path, records, extra):
    n = len(records)
    tensors = {
        "nll": torch.linspace(0.25, 1.75, n * (gg.WIDTH - 1)).view(n, -1),
        "input_ids": torch.tensor([r["ids"] for r in records]),
        "ids": torch.arange(8).repeat(1, n * gg.WIDTH, 1),
        "scores": torch.full((1, n * gg.WIDTH, 8), 0.125),
    }
    meta = {
        "original_sha256": confirm.ORIGINAL,
        "records": json.dumps(records),
        "revision": compare.REVISION,
        "source_sha256": compare.SOURCE,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path, metadata=meta if extra else None)
    return tensors, compare.sha(path)


def _rot(root, trial, name, records, teachers, delta):
    base = root / name
    folder = root / trial
    spec = {"spec": {"name": trial, "target": 100}, "source_sha256": compare.SOURCE}
    manifest = {
        **spec,
        "model": compare.MODEL,
        "revision": compare.REVISION,
        "tokenizer_sha256": gg.TOKENIZER,
    }
    lock = {
        "teacher_lock": gg.LOCK,
        "artifact_bytes": 80,
        "recipe_sha256": _save(folder / "recipe.json", spec),
        "manifest_sha256": _save(folder / "model/manifest.json", manifest),
    }
    receipt = {"lock_sha256": _save(folder / "lock.json", lock)}
    for i, (teacher, digest) in enumerate(teachers):
        path = base / "confirm" if i else base
        path.mkdir(parents=True)
        nll = teacher["nll"] + delta * (i + 1)
        data = {
            "input_ids": teacher["input_ids"],
            "nll": nll,
            **{"teacher_" + k: teacher[k] for k in ("nll", "ids", "scores")},
        }
        save_file(data, path / "routes.safetensors")
        report = {
            "model": compare.MODEL,
            "revision": compare.REVISION,
            "held_out_tokens": data["input_ids"].numel(),
            "routes_sha256": compare.sha(path / "routes.safetensors"),
            "quality": compare._paired(teacher["nll"], nll),
        }
        if i:
            report.update(
                teacher_sha256=digest,
                source_sha256=compare.SOURCE,
                records_sha256=gg.EXTRA,
                rows=[r["row"] for r in records[i]],
            )
            receipt["confirm_sha256"] = _save(path / "quality.json", report)
        else:
            _save(path / "quality.json", report)
            receipt["report_sha256"] = _save(path / "report.json", {**report, "timing": {}})
    _save(base / "receipt.json", receipt)


def _gguf(root, name, records, teachers, delta):
    shards = compare._shards(root, name, {})
    for i, (teacher, _) in enumerate(teachers):
        path = root / f"{name}-{'extra' if i else 'metal'}"
        path.mkdir(parents=True)
        data = {"input_ids": teacher["input_ids"], "nll": teacher["nll"] + delta}
        ref = {"extra_canonical_sha256": gg.EXTRA} if i else {"teacher_sha256": gg.TEACHER}
        quality = compare._paired(teacher["nll"], data["nll"])
        if i:
            quality = {k: quality[k] for k in ("documents", "targets", "nll", "ppl")}
        else:
            data["teacher_nll"] = teacher["nll"]
        save_file(data, path / "scores.safetensors")
        raw = data["input_ids"].numpy().tobytes()
        report = {
            "repo": gg.REPO,
            "revision": gg.REVISION,
            "variant": name,
            "protocol": f"qwen4-gguf-c4-{'extra' if i else 'paired'}-v1",
            "shards": shards,
            "artifact_bytes": sum(s["bytes"] for s in shards),
            "test_rows": [r["row"] for r in records[i]],
            "quality": quality,
            "held_out_tokens": data["input_ids"].numel(),
            "reference": {"lock_sha256": gg.LOCK, **ref},
            "tokenizer_sha256": gg.TOKENIZER,
            "token_map_sha256": gg.VOCAB_MAP,
            "input_ids_i64_sha256": hashlib.sha256(raw).hexdigest(),
            "scores_sha256": compare.sha(path / "scores.safetensors"),
        }
        _save(path / "report.json", report)


@pytest.fixture
def receipts(tmp_path, monkeypatch):
    root = tmp_path / "receipts"
    ggufs = tmp_path / "unsloth"
    # Keep the production document counts with a tiny synthetic vocabulary and model.
    monkeypatch.setattr(gg, "WIDTH", 6)
    monkeypatch.setattr(confirm, "WIDTH", 6)
    monkeypatch.setattr(confirm, "LAYERS", 1)
    records = [_records(8, 0), _records(16, 8)]
    monkeypatch.setattr(compare, "TEST", confirm._digest(records[0]))
    monkeypatch.setattr(gg, "EXTRA", confirm._digest(records[1]))
    monkeypatch.setattr(confirm, "EXTRA", gg.EXTRA)
    teachers = [
        _teacher(root / "baseline/teacher.safetensors", records[0], False),
        _teacher(root / "extra.safetensors", records[1], True),
    ]
    monkeypatch.setattr(gg, "TEACHER", teachers[0][1])
    digest = _save(root / "baseline/lock.json", {"teacher": {"sha256": gg.TEACHER}})
    monkeypatch.setattr(gg, "LOCK", digest)
    for i, (name, trial) in enumerate(compare.TRIALS.items(), start=1):
        _rot(root, trial, name, records, teachers, 0.03 * i)
    for i, name in enumerate(gg.FIRST, start=1):
        _gguf(ggufs, name, records, teachers, 0.02 * i)
    return root, ggufs


def test_pool_weights_documents_and_reports_directional_percentages(receipts):
    result = compare.compare(*receipts)
    assert [result[k]["targets"] for k in ("original8", "extra16", "pooled24")] == [40, 80, 120]
    pooled = result["pooled24"]
    assert pooled["rows"] == list(range(24))
    assert pooled["vs_teacher"]["e15"]["ppl"] == pytest.approx(math.exp(1.05))
    assert sum(map(len, pooled["pairwise"].values())) == 20
    pair = pooled["pairwise"]["e15"]["UD-IQ1_S"]
    assert pair["delta_nll"] == pytest.approx(0.03, abs=1e-7)
    assert pair["ppl_change_percent"] == pytest.approx(100 * math.expm1(0.03), abs=1e-5)
    assert pair["paired_bootstrap"]["unit"] == "document"
    inverse = pooled["pairwise"]["UD-IQ1_S"]["e15"]
    assert inverse["ppl_change_percent"] == pytest.approx(100 * math.expm1(-0.03), abs=1e-5)


@pytest.mark.parametrize("field", ["input_ids", "teacher_nll", "teacher_ids", "teacher_scores"])
def test_reject_misaligned_scores_even_after_rehashing(receipts, field):
    root, ggufs = receipts
    folder = root / "e18/confirm"
    path = folder / "routes.safetensors"
    tensors = load_file(path)
    tensors[field] = tensors[field].clone()
    tensors[field].flatten()[0] += 1
    save_file(tensors, path)
    quality = json.loads((folder / "quality.json").read_bytes())
    quality["routes_sha256"] = compare.sha(path)
    receipt = json.loads((root / "e18/receipt.json").read_bytes())
    receipt["confirm_sha256"] = _save(folder / "quality.json", quality)
    _save(root / "e18/receipt.json", receipt)
    with pytest.raises(ValueError, match="e18"):
        compare.compare(root, ggufs)


@pytest.mark.parametrize(
    "file",
    [
        "e20/routes.safetensors",
        "e15/report.json",
        "extra.safetensors",
        "under18/model/manifest.json",
        "baseline/teacher.safetensors",
    ],
)
def test_receipt_and_external_file_hashes(receipts, file):
    root, ggufs = receipts
    with (root / file).open("ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError, match="hash"):
        compare.compare(root, ggufs)


def test_reject_wrong_gguf_summary_and_protect_existing_output(receipts, tmp_path, monkeypatch):
    root, ggufs = receipts
    path = ggufs / "UD-Q2_K_XL-extra/report.json"
    report = json.loads(path.read_bytes())
    report["quality"]["ppl"] += 0.25
    _save(path, report)
    with pytest.raises(ValueError, match="summary"):
        compare.compare(root, ggufs)
    out = tmp_path / "report.json"
    out.write_text("preserved")
    monkeypatch.setattr(
        sys, "argv", ["compare", "--root", str(root), "--unsloth", str(ggufs), "--output", str(out)]
    )
    with pytest.raises(FileExistsError):
        compare.main()
    assert out.read_text() == "preserved"


def test_follow_up_uses_pinned_experts_and_body(tmp_path, monkeypatch):
    layers = [{"name": "x", "sha256": "abc"}]
    model = {"body": "w6", "layers": layers}
    recipe = {"spec": {"target": 18}, "layers": layers}
    pins = {k: {"lock_sha256": k} for k in compare.TRIALS}
    pins["e18"]["recipe_sha256"] = _save(tmp_path / "under18/recipe.json", recipe)
    pins["e18"]["manifest_sha256"] = _save(
        tmp_path / "under18/model/manifest.json", {**model, "body": "w5"}
    )
    pins["e20"]["recipe_sha256"] = _save(tmp_path / "under2075/recipe.json", {"body": "w6"})
    target = tmp_path / "variants/b18/balanced"
    recipe["rebalance"] = {"parents": {v: k for k, v in compare.TRIALS.items()}}
    info = {
        "spec": recipe["spec"],
        "manifest_sha256": _save(target / "model/manifest.json", model),
        "recipe_sha256": _save(target / "recipe.json", recipe),
    }
    monkeypatch.setattr(compare, "_rot", lambda *args: (info, []))
    result, _ = compare._follow_up(tmp_path, "b18", pins)
    assert result["rebalance"] == recipe["rebalance"]
    model["layers"] = []
    info["manifest_sha256"] = _save(target / "model/manifest.json", model)
    with pytest.raises(ValueError, match="packed experts"):
        compare._follow_up(tmp_path, "b18", pins)
