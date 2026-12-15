"""Selection-only studies, trusted planner boundaries and exact export replay."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from rotquant import adviser, auto, cli, sdk, study


def read(path):
    return json.loads(path.read_text())


def test_observation_is_selection_only_even_after_a_failed_confirmation():
    report = {
        "settings": {"bits": [4], "max_ppl_increase": 0.02},
        "selection": {"increase": 0.001, "selection": {"tokens": 127}},
        "trials": [{"increase": -0.3}],
        "export": {"artifact_bytes": 444},
        "holdout": {"batch": "secret.jsonl"},
        "held_out": {"test": {"increase": 4}},
        "paired_quality": {"increase": 1.5},
        "fidelity": {"mean_teacher_kl": 1.2},
        "status": "no_qualified_model",
    }
    view = adviser.observe(report)
    assert view == {
        "architecture": None,
        "bits": [4],
        "tolerance": 0.02,
        "bytes": 444,
        "development": {"increase": 0.001, "tokens": 127},
    }
    assert adviser.advise(view)["bits"] == [3, 4]
    del report["selection"]
    assert adviser.observe(report)["development"]["increase"] == -0.3


@pytest.mark.parametrize(
    "bits,metrics,action",
    [
        ([1], {"increase": 0.03}, "recover"),
        ([1], {"increase": 0}, "refine"),
        ([8], {"increase": 0.04}, "refine"),
        ([4], {"decision_kl": 0.08}, "recover"),
        ([4], {"decision_kl": 0.0002}, "shrink"),
        (["ternary"], {"increase": 0.5}, "inspect"),
        ([3], {}, "inspect"),
    ],
)
def test_advice_uses_the_measured_task_and_respects_width_boundaries(bits, metrics, action):
    result = adviser.advise({"bits": bits, "development": metrics})
    assert result["action"] == action
    assert all(1 <= width <= 8 for width in result.get("bits", []))


@pytest.mark.parametrize("key", ["increase", "decision_kl"])
def test_invalid_development_measurements_never_drive_advice(key):
    with pytest.raises(ValueError, match="measurement"):
        adviser.advise({"bits": [2], "development": {key: float("nan")}})


def test_pareto_uses_only_distinct_nondominated_measured_exports():
    values = [
        (20, 0.03),
        (10, 0.06),
        (20, 0.01),
        (30, 0.01),
        (30, 0.00),
        (10, 0.06),
        (None, -0.1),
        (3, None),
        (1, -1.0),
    ]
    trials = [
        {"number": n, "bytes": b, "increase": d, "status": "development_only"}
        for n, (b, d) in enumerate(values)
    ]
    trials[-1]["status"] = "budget_exhausted"
    assert study.frontier(trials) == [1, 2, 4]


@pytest.mark.parametrize(
    "settings",
    [
        {"max_bytes": None},
        {"max_bytes": 101},
        {"max_bytes": True},
        {"max_ppl_increase": 1.0},
        {"compute_budget": 999},
        {"data": "/other"},
        {"holdout_data": "peek"},
        {"seed": 1},
        {"refit": 1},
        {"rotation_trials": 17},
        {"refine_sites": 65},
        {"bits": [8]},
        {"bits": [1, 9]},
        {"bits": [1, 1]},
        {"method": "unsupported"},
    ],
)
def test_planner_cannot_change_tier_inputs_limits_or_budget(settings):
    baseline = auto.CompressionConfig(bits=(1,), max_bytes=100)
    with pytest.raises(ValueError):
        study._validate_choice(baseline, study._knobs(baseline), settings, "RQ1")


@pytest.mark.parametrize(
    "options",
    [
        {"tiers": ()},
        {"tiers": ("RQ2", "RQ2")},
        {"tiers": ("RQ7",)},
        {"rounds": True},
        {"rounds": 33},
        {"confirm": "false"},
    ],
)
def test_invalid_request_fails_before_loading_models(options):
    with pytest.raises(ValueError):
        study.run_study({}, **options)


@pytest.fixture
def development(tmp_path, monkeypatch):
    """Deterministic reports for testing orchestration without running inference."""
    data = tmp_path / "input.jsonl"
    data.touch()
    queue = tmp_path / "batches"
    queue.mkdir()
    recipe = {
        "format": sdk.FORMAT,
        "model": tmp_path,
        "offline": True,
        "data": data,
        "holdout_data": queue,
        "output_root": tmp_path / "runs",
        "settings": {"max_bytes": 100, "compute_budget": 30},
    }
    events = []

    def compress(model, *, output_dir, settings, **kw):
        assert model == str(tmp_path) and kw["local_files_only"]
        assert 0 < settings.compute_budget <= 30
        if kw.get("plan_only"):
            return {"status": "planned"}
        assert not settings.history
        if kw.get("development_only"):
            assert "holdout_data" not in kw
            number = len(events)
            events.append("develop")
            result = {
                "status": "development_only",
                "source_hash": "a" * 64,
                "dataset": {
                    "splits": {
                        "calibration": {"digest": "b" * 64},
                        "selection": {"digest": "c" * 64},
                    }
                },
                "selection": {
                    "increase": 0.01 if number % 2 == 0 else 0.001,
                    "passes_selection": True,
                },
                "selection_id": f"{number:064x}",
                "export": {"artifact_bytes": 80 + 10 * (number % 2)},
                "held_out": {"unrelated": "never send"},
            }
        else:
            assert kw["holdout_data"] == str(queue)
            frozen = read(output_dir.parent / "study.json")
            trial = frozen["trials"][frozen["finalists"][events.count("confirm")]]
            assert trial["selection_id"] == kw["expected_selection"]
            events.append("confirm")
            result = {
                "status": "passed",
                "qualified": True,
                "holdout": {"fresh": True},
                "selection_id": kw["expected_selection"],
                "export": {"artifact_bytes": trial["bytes"]},
            }
        auto._write(output_dir / "report.json", result)
        return result

    monkeypatch.setattr(auto, "compress", compress)
    return recipe, events


@pytest.mark.parametrize("objective,expected", [("smallest", [0, 2]), ("quality", [1, 3])])
def test_freeze_every_finalist_before_confirmation_and_detach_agent_state(
    development, objective, expected
):
    recipe, events = development
    recipe["settings"]["objective"] = objective

    def plan(view):
        assert "confirm" not in events
        assert view["format"] == "rotquant-agent-v1"
        assert "never send" not in json.dumps(view) and "holdout" not in json.dumps(view)
        assert len(view["trials"]) == len(events)
        view["trials"][0]["bytes"] = -1
        view["frontier"].clear()
        if not view["remaining_rounds"]:
            return {"reason": "enough", "stop": True}
        return {"reason": "more rotations", "settings": {"rotation_trials": 3}}

    result = study.run_study(recipe, tiers=["RQ1", "RQ4"], rounds=2, confirm=True, agent=plan)
    assert result["qualified"] and result["finalists"] == expected
    assert events == ["develop"] * 4 + ["confirm"] * 2
    assert result["trials"][0]["bytes"] == 80 and result["frontier"] == [0, 1]
    root = Path(result["output_dir"])
    assert read(root / "study.json") == result
    for row in result["trials"] + result["confirmations"]:
        assert (
            hashlib.sha256((root / row["report"]).read_bytes()).hexdigest() == row["report_sha256"]
        )


def test_planner_cannot_spend_beyond_the_study_deadline(development, monkeypatch):
    from types import SimpleNamespace

    recipe, events = development
    clock = [10.0]
    monkeypatch.setattr(study, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def expired(cmd, **kw):
        assert kw["timeout"] == 30 and "shell" not in kw
        clock[0] += kw["timeout"]
        raise study.subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(study.subprocess, "run", expired)
    planner = study.command_agent(__file__, timeout=60)
    result = study.run_study(recipe, tiers=["RQ4"], confirm=True, agent=planner)
    assert result["status"] == "budget_exhausted" and not result["qualified"]
    assert events == ["develop"] and result["confirmations"] == []


def test_no_confirmation_on_failed_selection_at_rounding_boundary(development, monkeypatch):
    recipe, events = development
    original = auto.compress

    def boundary(*args, **kwargs):
        report = original(*args, **kwargs)
        if kwargs.get("development_only"):
            report["selection"] = {"increase": 0.0199999999999999, "passes_selection": False}
        return report

    monkeypatch.setattr(auto, "compress", boundary)
    result = study.run_study(recipe, tiers=["RQ1"], rounds=1, confirm=True)
    assert result["status"] == "incomplete" and not result["finalists"]
    assert events == ["develop"]


def test_untrusted_response_cannot_start_second_trial_or_confirmation(development):
    recipe, events = development
    with pytest.raises(ValueError, match="invalid agent"):
        study.run_study(
            recipe,
            tiers=["RQ1"],
            confirm=True,
            agent=lambda view: {"reason": "bad", "stop": True, "settings": {"bits": [1]}},
        )
    assert events == ["develop"]
    saved = read(next(recipe["output_root"].glob("*/study.json")))
    assert saved["status"] == "failed" and not saved["qualified"]


def test_fail_closed_on_changed_selection_windows(development, monkeypatch):
    recipe, events = development
    original = auto.compress

    def changed(*args, **kwargs):
        report = original(*args, **kwargs)
        if len(events) == 2:
            report["dataset"]["splits"]["selection"]["digest"] = "d" * 64
        return report

    monkeypatch.setattr(auto, "compress", changed)
    with pytest.raises(ValueError, match="windows changed"):
        study.run_study(recipe, tiers=["RQ4"], rounds=2, confirm=True)
    assert events == ["develop", "develop"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable launcher")
def test_cli_planner_with_no_confirmation_files_and_no_shell(development, tmp_path, capsys):
    recipe, events = development
    recipe["holdout_data"] = tmp_path / "unavailable"
    config = tmp_path / "recipe.json"
    config.write_text(json.dumps(recipe, default=str))
    program = tmp_path / "planner with spaces;no-shell"
    program.write_text(
        "#!/usr/bin/env python3\nimport json,sys\nrequest=json.load(sys.stdin)\n"
        "assert request['tier']=='RQ1' and 'holdout' not in json.dumps(request)\n"
        "print(json.dumps({'reason':'test mixed bits','settings':{'bits':[1,2]}}))\n"
    )
    program.chmod(0o700)
    args = ["study", str(config), "--tiers", "RQ1", "--agent", str(program)]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert events == ["develop", "develop"]  # repeated settings stop the study
    assert result["status"] == "development_only" and not result["qualified"]
    assert result["trials"][1]["settings"]["bits"] == [1, 2]
    root = Path(result["output_dir"])
    assert read(root / "effective.json")["holdout_data"] is None
    assert read(root / "000-RQ1/proposal.json")["settings"] == {"bits": [1, 2]}
    assert cli.main([*args, "--confirm"]) == 1
    assert "missing holdout_data" in capsys.readouterr().err
    program.write_text('#!/usr/bin/env python3\nprint(\'{"reason":"a","reason":"b"}\')\n')
    assert cli.main(args) == 1
    assert "duplicate" in capsys.readouterr().err
    assert read(root / "study.json") == result


def test_tiny_study_with_real_packed_replay_and_one_use_holdout(tmp_path):
    hf = pytest.importorskip("transformers")
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers

    source = tmp_path / "model"
    config = hf.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        hf.LlamaForCausalLM(config).save_pretrained(source)
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(64)}, unk_token="0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    hf.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0").save_pretrained(source)
    dev, fresh = tmp_path / "dev.jsonl", tmp_path / "fresh.jsonl"
    for path, splits, start in (
        (dev, ["calibration", "selection"], 3),
        (fresh, ["test", "long_test"], 9),
    ):
        path.write_text(
            "".join(
                json.dumps({"split": split, "text": " ".join([str(i)] * 16)}) + "\n"
                for i, split in enumerate(splits, start)
            )
        )
    settings = auto.CompressionConfig(
        target_device="cpu",
        dtype="float32",
        bits=(6,),
        group_size=16,
        max_ppl_increase=1,
        rotation_trials=1,
        refine_sites=0,
        context_length=32,
        eval_length=16,
        calibration_tokens=16,
        teacher_top_k=8,
        kv_cache="fp16",
        history=False,
    )
    recipe = {
        "format": sdk.FORMAT,
        "model": source,
        "settings": settings,
        "data": dev,
        "offline": True,
        "cache_dir": tmp_path / "cache",
        "output_root": tmp_path / "runs",
        "holdout_data": tmp_path / "not-created",
    }
    exploratory = study.run_study(recipe, tiers=["RQ1"], rounds=2)
    assert exploratory["status"] == "development_only" and not exploratory["qualified"]
    assert exploratory["trials"][0]["widths"] == {"1": 7}
    assert len(exploratory["trials"]) == 2
    first = Path(exploratory["output_dir"]) / "000-RQ1"
    assert set(read(first / "report.json")["dataset"]["splits"]) == {"calibration", "selection"}
    assert not (first / "model").exists()

    # A forged replay must fail before even parsing the single-file holdout.
    broken = tmp_path / "broken.jsonl"
    broken.write_text("not JSON")
    with pytest.raises(ValueError, match="selected export changed"):
        auto.compress(
            source,
            settings=settings,
            data=dev,
            holdout_data=broken,
            local_files_only=True,
            cache_dir=recipe["cache_dir"],
            output_dir=tmp_path / "changed",
            expected_selection="0" * 64,
        )

    result = study.run_study(recipe, tiers=["RQ6"], rounds=1, confirm=True, holdout_data=fresh)
    root = Path(result["output_dir"])
    assert result["status"] == "passed" and result["qualified"] and result["finalists"] == [0]
    assert read(root / "study.json") == result
    trial = read(root / "000-RQ6/report.json")
    final = read(root / "confirm-RQ6/report.json")
    lock = read(root / "confirm-RQ6/selection-lock.json")
    assert trial["selection_id"] == lock["selection_id"] == final["selection_id"]
    assert trial["export"]["manifest_sha256"] != final["export"]["manifest_sha256"]
    assert trial["agent"] == final["agent"] and final["holdout"]["fresh"]
    assert final["fidelity"]["top_k"] == 8 and final["paired_quality"]["passed"]
    assert final["fidelity"]["tokens"] == 22
    path = root / "confirm-RQ6/model"
    assert auto.verify_checkpoint(path, expected_manifest_sha256=lock["manifest_sha256"])
    replay = sdk.run_recipe(recipe, holdout_data=fresh)
    assert replay["status"] == "regression_only" and not replay["qualified"]
    assert replay["agent"] == final["agent"] and replay["holdout"]["overlap_count"] == 2
    assert path.is_dir()

    # Changing a tensor and regenerating the file/manifest checksums cannot spoof replay.
    copy = tmp_path / "repacked"
    shutil.copytree(path, copy)
    manifest_file = copy / "rotquant_config.json"
    manifest = read(manifest_file)
    tensor = copy / manifest["packed_state"]
    data = bytearray(tensor.read_bytes())
    data[-1] ^= 1
    tensor.write_bytes(data)
    manifest["files_sha256"][tensor.name] = hashlib.sha256(data).hexdigest()
    manifest_file.write_text(json.dumps(manifest))
    lock["manifest_sha256"] = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    changed = auto._replay_digest(
        copy, lock, result["selection_digest"], final["export"]["artifact_bytes"], lambda: None
    )
    assert changed != trial["selection_id"]
