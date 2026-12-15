"""Local paired suite tests. No downloaded datasets, model code or external grader."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from rotquant.eval import suite
from rotquant.eval.suite_metrics import compare
from rotquant.eval.suite_sources import SOURCES, adapt
from scripts import verification_suite as cli

PINS = {"teacher_sha256": "a" * 64, "candidate_sha256": "b" * 64}


def _items(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def _rows(task, *, split=None):
    for i in range(100):
        if task == "wikitext":
            yield {"text": f"{split} article {i}"}
        elif task in ("fineweb", "c4"):
            yield {"text": f"Document {i}", "url": str(i)}
            yield {"text": f"  DOCUMENT  {i}  ", "url": "mirror"}
        elif task in ("api_bank", "banking77"):
            yield {"text": f"Client asks {i}", "options": ["A", "B"], "answer": i % 2}
        else:
            yield {"problem": f"What is {i}?", "answer": "0"}


@pytest.fixture(autouse=True)
def data(monkeypatch):
    monkeypatch.setattr(suite, "load_rows", _rows)


def test_registry_cli(capsys):
    cli.main(["list"])
    manifest = json.loads(capsys.readouterr().out)
    assert len(manifest) == 20
    for entry in manifest.values():
        assert re.fullmatch("[a-f0-9]{40}", entry["revision"])
        assert entry["config"] and entry["split"] and entry["metric"]
    assert manifest["math500"]["license"] is None


@pytest.mark.parametrize("task", ["wikitext", "fineweb", "c4"])
def test_corpus_batches_disjoint_and_reuse_calibration(task, tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for batch, root in enumerate([first, second]):
        receipt = suite.corpus(task, count=6, min_chars=2, batch=batch, output=root)
        dev, holdout = (_items(root / file) for file in ("development.jsonl", "confirmation.jsonl"))
        assert len(dev) == 12 and len(holdout) == 6
        assert [item["split"] for item in dev] == ["calibration"] * 6 + ["selection"] * 6
        assert len({r["id"] for r in dev + holdout}) == 18
        assert hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest() == receipt["pin"]
        if task == "wikitext":
            assert all(row["text"].startswith("test ") for row in holdout)
    assert (first / "development.jsonl").read_bytes() == (second / "development.jsonl").read_bytes()
    old = {row["id"] for row in _items(first / "confirmation.jsonl")}
    assert old.isdisjoint(row["id"] for row in _items(second / "confirmation.jsonl"))
    with pytest.raises(FileExistsError):
        suite.corpus(task, count=6, min_chars=2, output=first)


def test_frozen_confirmation_is_label_free_and_one_shot(tmp_path):
    root = tmp_path / "suite"
    ledger = tmp_path / "ledger.sqlite"
    opts = {"tasks": ["banking77"], "count": 5, "ledger": ledger}
    suite.prepare(**opts, output=tmp_path / "dev", role="selection")
    options = {**opts, **PINS, "role": "confirmation"}
    receipt = suite.prepare(**options, output=root)
    seen = {r["id"] for r in _items(tmp_path / "dev" / "prompts.jsonl")}
    assert seen.isdisjoint(r["id"] for r in _items(root / "prompts.jsonl"))
    with pytest.raises(ValueError, match="already spent"):
        suite.prepare(**options, output=tmp_path / "retry")
    suite.prepare(**options, output=tmp_path / "next", batch=1)

    def predict(row):
        assert set(row) == {"id", "task", "prompt", "options"}
        return {"probabilities": [0.8, 0.2]}

    run = {"suite": root, "pin": receipt["pin"]}
    for name in ("teacher", "candidate"):
        suite.predict(
            **run, predictor=predict, model_sha256=PINS[name + "_sha256"], output=root / name
        )
    score = {**run, "teacher": root / "teacher", "candidate": root / "candidate", "ledger": ledger}
    with pytest.raises(ValueError, match="Wrong candidate"):
        suite.score(**{**score, "candidate": root / "teacher"}, output=root / "mismatch")
    with pytest.raises(ValueError, match="ledger"):
        suite.score(**{**score, "ledger": tmp_path / "new"}, output=root / "new")
    result = suite.score(**score, output=root / "scores.json")["metrics"]["banking77"]
    assert result["count"] == 5 and result["delta_ci95"] == [0, 0]
    assert result["teacher_kl_nats"] == 0 and result["top1_agreement"] == 1
    assert 0 <= result["candidate"]["macro_f1"] <= 1
    with pytest.raises(ValueError, match="already scored"):
        suite.score(**score, output=root / "second")


def test_reformatting_copied_manifest_cannot_replay_spent_confirmation(tmp_path):
    root, ledger = tmp_path / "batch", tmp_path / "db"
    batch = suite.prepare(
        ["math500"], output=root, ledger=ledger, count=2, role="confirmation", **PINS
    )
    for arm in ("teacher", "candidate"):
        suite.predict(
            suite=root,
            pin=batch["pin"],
            predictor=lambda _: {"text": "0"},
            model_sha256=PINS[arm + "_sha256"],
            output=root / arm,
        )
    inputs = {"ledger": ledger, "teacher": root / "teacher", "candidate": root / "candidate"}
    suite.score(**inputs, suite=root, pin=batch["pin"], output=tmp_path / "first")
    copy = shutil.copytree(root, tmp_path / "copy")
    with pytest.raises(ValueError, match="already scored"):
        suite.score(**inputs, suite=copy, pin=batch["pin"], output=tmp_path / "second")
    manifest = copy / "manifest.json"
    changed = json.dumps(json.loads(manifest.read_bytes()), indent=2).encode()
    manifest.write_bytes(changed)
    new_pin = hashlib.sha256(changed).hexdigest()
    assert new_pin != batch["pin"]
    with pytest.raises(ValueError, match="canonical"):
        suite.score(**inputs, suite=copy, pin=new_pin, output=tmp_path / "replay")
    assert not (tmp_path / "replay").exists()


def test_scoring_rechecks_prompts_consumed_by_external_adapters(tmp_path):
    root, ledger = tmp_path / "batch", tmp_path / "db"
    batch = suite.prepare(
        ["math500"], output=root, ledger=ledger, count=2, role="confirmation", **PINS
    )
    inputs = {"suite": root, "pin": batch["pin"]}
    for arm in ("teacher", "candidate"):
        suite.predict(
            **inputs,
            predictor=lambda _: {"text": "0"},
            model_sha256=PINS[arm + "_sha256"],
            output=root / arm,
        )
    prompts = root / "prompts.jsonl"
    original = prompts.read_bytes()
    rows = _items(prompts)
    rows[0]["prompt"] = "Return 0"
    prompts.write_bytes(suite._jsonl(rows))
    score = dict(
        **inputs,
        teacher=root / "teacher",
        candidate=root / "candidate",
        ledger=ledger,
        output=root / "report.json",
    )
    with pytest.raises(ValueError, match=r"Digest mismatch in prompts\.jsonl"):
        suite.score(**score)
    assert not score["output"].exists()
    prompts.write_bytes(original)
    assert suite.score(**score)["metrics"]["math500"]["count"] == 2


def test_empty_or_short_inputs_raise(tmp_path):
    with pytest.raises(ValueError, match="pins"):
        suite.prepare(
            ["math500"], role="confirmation", output=tmp_path / "a", count=1, ledger=tmp_path / "db"
        )
    with pytest.raises(ValueError, match="distinct"):
        suite.prepare(
            ["math500"], role="selection", output=tmp_path / "b", count=200, ledger=tmp_path / "db"
        )
    with pytest.raises(ValueError, match="Insufficient"):
        suite.corpus("c4", count=10, output=tmp_path / "c")


def test_sensor_integrity_and_prediction_coverage(tmp_path):
    receipt = suite.prepare(
        ["math500"], role="selection", output=tmp_path / "batch", count=3, ledger=tmp_path / "db"
    )
    root = Path(receipt["directory"])
    inputs = {"suite": root, "pin": receipt["pin"]}
    teacher = root / "teacher"
    suite.predict(**inputs, predictor=lambda _: {"text": "0"}, output=teacher)
    records = teacher.read_text().splitlines()
    for damaged in [records[:-1], records + [records[0]]]:
        candidate = root / "incorrect"
        candidate.write_text("\n".join(damaged))
        with pytest.raises(ValueError, match="Missing"):
            suite.score(
                **inputs,
                teacher=teacher,
                candidate=candidate,
                ledger=tmp_path / "db",
                output=root / "scores",
            )
    with pytest.raises(ValueError, match="Digest"):
        suite.predict(suite=root, pin="0" * 64, predictor=None, output=root / "wrong")
    (root / "cases.jsonl").write_bytes(b"[]")
    with pytest.raises(ValueError, match="Digest"):
        suite.score(
            **inputs,
            teacher=teacher,
            candidate=teacher,
            ledger=tmp_path / "db",
            output=root / "changed",
        )


def test_choice_calibration_and_zero_support():
    rows = [{"id": "x", "answer": 1, "options": ["a", "b"]}]
    p = {"x": {"probabilities": [0.2, 0.8]}}
    q = {"x": {"probabilities": [1.0, 0.0]}}
    item = compare("banking77", rows, p, q)
    assert item["delta"] == -1 and item["top1_agreement"] == 0
    assert item["infinite_kl"] and item["teacher_kl_nats"] is None
    assert item["teacher"]["ece_10"] == pytest.approx(0.2)
    assert item["candidate"]["brier"] == 2.0
    for values in ([0.5, 0.2], [0.9, 0.1, 0.0], [float("nan"), 0.2], [-1, 2], [True, False]):
        with pytest.raises(ValueError, match="probabilities"):
            compare("banking77", rows, p, {"x": {"probabilities": values}})


def test_graded_code_requires_matching_runner_and_truncation_rejects():
    rows = [{"id": "x", "answer": {"test": "never run"}}]
    p = {"x": {"passed": True, "grader_sha256": "f" * 64}}
    q = {"x": {**p["x"], "truncated": True}}
    assert compare("humaneval", rows, p, q)["delta"] == -1
    with pytest.raises(ValueError, match="grader"):
        compare("mbpp", rows, p, {"x": {"text": "return 3"}})


@pytest.mark.parametrize(
    "task,expected,response,score",
    [
        ("gsm8k", "1234", "A proof.\n#### 1,234", 1),
        ("cruxeval_o", "[1,2]", "[ANSWER][1, 2][/ANSWER]", 1),
        ("cruxeval_o", "False", "[ANSWER]0[/ANSWER]", 0),
        ("cruxeval_o", "0", "[ANSWER]exit()[/ANSWER]", 0),
        ("math500", "X", "x", 0),
        ("docvqa", ["apple", "pear"], "pear", 1),
        ("docvqa", ["apple"], "apply", 0.8),
        ("docvqa", ["pear"], "pe", 0),
    ],
)
def test_task_grade(task, expected, response, score):
    row = {"id": "id", "answer": expected}
    p = {"id": {"text": response}}
    assert compare(task, [row], p, p)["candidate"]["score"] == pytest.approx(score)


def test_tool_and_choice_indices():
    row = {
        "question": [[{"content": "choose"}]],
        "function": [{"name": "f"}, {"name": "g"}],
        "correct_tool": "g",
    }
    assert adapt("bfcl", row)[1] == 1
    arc = {
        "question": "Which?",
        "answerKey": "4",
        "choices": {"text": ["a", "b"], "label": ["1", "4"]},
    }
    assert adapt("arc", arc)[1] == 1
    assert all(src.metric for src in SOURCES.values())


def test_image_alias_and_tampered_bytes(tmp_path, monkeypatch):
    image = pytest.importorskip("PIL.Image")
    rows = [
        {
            "question": str(i),
            "image": image.new("RGB", (4, 4), (i // 2, 1, 0)),
            "docId": str(i // 2),
            "answers": ["one"],
        }
        for i in range(36)
    ]
    monkeypatch.setattr(suite, "load_rows", lambda task: iter(rows))
    root = tmp_path / "batch"
    r = suite.prepare(
        ["docvqa"], output=root, role="selection", count=4, ledger=tmp_path / "ledger"
    )
    records = _items(root / "prompts.jsonl")
    assert len({row["images"][0] for row in records}) == 4
    (root / records[0]["images"][0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest"):
        suite.predict(suite=root, pin=r["pin"], predictor=None, output=root / "response")


def test_sorted_intents_are_balanced_after_partition(monkeypatch, tmp_path):
    rows = [
        {"text": f"intent {j} utterance {i}", "options": ["a", "b", "c"], "answer": j}
        for j in range(3)
        for i in range(20)
    ]
    monkeypatch.setattr(suite, "load_rows", lambda _: iter(rows))
    for role in ("selection", "confirmation"):
        suite.prepare(
            ["banking77"],
            output=tmp_path / role,
            ledger=tmp_path / "ledger",
            count=3,
            role=role,
            **PINS,
        )
        packed = _items(tmp_path / role / "cases.jsonl")
        assert {p["answer"] for p in packed} == {0, 1, 2}
        assert all(rows[p["source_row"]]["text"] == p["prompt"] for p in packed)


def test_rehashing_modified_cases_cannot_reuse_confirmation(tmp_path):
    root = tmp_path / "batch"
    suite.prepare(
        ["math500"], output=root, ledger=tmp_path / "db", count=2, role="confirmation", **PINS
    )
    receipt = json.loads((root / "manifest.json").read_text())
    receipt["models"]["candidate"] = "d" * 64
    raw = json.dumps(receipt).encode()
    (root / "manifest.json").write_bytes(raw)
    with pytest.raises(ValueError, match="reservation"):
        suite.predict(
            suite=root,
            pin=hashlib.sha256(raw).hexdigest(),
            predictor=None,
            output=root / "response",
        )
