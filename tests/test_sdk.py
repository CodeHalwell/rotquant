"""Offline recipe validation, orchestration and packed-model round trips."""

import json
from pathlib import Path

import pytest

from rotquant import cli, sdk

EXAMPLES = Path(__file__).resolve().parents[1] / "recipes"


@pytest.mark.parametrize(
    "fields",
    [
        {"format": "newer"},
        {"model": ""},
        {"run": "unexpected"},
        {"settings": {"arbitrary_option": True}},
        {"offline": "false"},
        {"settings": {"history": 1}},
        {"settings": {"max_bytes": -1}},
        {"settings": {"max_ppl_increase": True}},
        {"settings": {"bits": "3,4"}},
        {"smoke": True, "holdout_data": "confirmation.jsonl"},
        {"offline": True},
        {"plan_only": True, "smoke": True},
    ],
)
def test_invalid_recipes_never_start_or_create_runs(fields, tmp_path, monkeypatch):
    monkeypatch.setattr(sdk.auto, "compress", lambda *a, **kw: pytest.fail("unexpected compute"))
    recipe = {"format": sdk.FORMAT, "model": "example/new", **fields}
    with pytest.raises(ValueError):
        sdk.run_recipe(recipe, output_root=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_duplicate_fields_and_cli_errors(tmp_path, capsys):
    recipe = tmp_path / "example.json"
    recipe.write_text('{"format":"rotquant-recipe-v1","model":"first","model":"second"}')
    assert cli.main(["recipe", str(recipe)]) == 1
    assert "duplicate recipe field" in capsys.readouterr().err


def test_unresolved_remote_revision_never_proceeds_to_compression(tmp_path, monkeypatch):
    def plan(model_id, **opts):
        assert opts["plan_only"]
        return {"status": "planned", "plan": {"budget_conflicts": []}}

    monkeypatch.setattr(sdk.auto, "compress", plan)
    with pytest.raises(ValueError, match="immutable"):
        sdk.run_recipe({"format": sdk.FORMAT, "model": "org/model", "output_root": tmp_path})


def test_cli_plan_stops_and_records_the_original_recipe(tmp_path, monkeypatch, capsys):
    source = EXAMPLES / "qwen35-4b.json"
    original = json.loads(source.read_bytes())

    def plan(model_id, **opts):
        assert opts["plan_only"] and opts["local_files_only"]
        assert model_id == original["model"] and opts["revision"] == original["revision"]
        assert opts["settings"].max_bytes == 2_750_000_000
        return {"status": "planned", "plan": {"budget_conflicts": ["too large"]}}

    monkeypatch.setattr(sdk.auto, "compress", plan)
    args = ["recipe", str(source), "--offline", "--output-root", str(tmp_path)]
    assert cli.main([*args, "--plan-only"]) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["status"] == "planned" and not planned["qualified"]
    assert planned["plan"]["budget_conflicts"] == planned["budget_conflicts"] == ["too large"]
    first = Path(planned["output_dir"])
    assert (first / "recipe.json").read_bytes() == source.read_bytes()
    assert json.loads((first / "summary.json").read_text()) == planned
    data = tmp_path / "data"
    data.touch()
    assert cli.main([*args, "--data", str(data)]) == 2
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["reason"] == "too large" and "model" not in rejected
    assert "plan" not in rejected
    assert rejected["output_dir"] != str(first)
    assert json.loads((first / "summary.json").read_text()) == planned


def test_offline_inspection_inlines_studio_plan_without_weights(tmp_path, capsys):
    hf = pytest.importorskip("transformers")
    source = tmp_path / "source"
    hf.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    ).save_pretrained(source)
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "format": sdk.FORMAT,
                "model": "./source",
                "offline": True,
                "settings": {"bits": [4, 6], "context_length": 128},
            }
        )
    )
    assert cli.main(["recipe", str(recipe), "--plan-only"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "planned" and result["qualified"] is False
    plan = result["plan"]
    assert plan["architecture"] == "LlamaForCausalLM"
    assert set(plan["per_bit"]) == {"4", "6"}
    assert plan["per_bit"]["4"]["tensor_bytes"] < plan["per_bit"]["6"]["tensor_bytes"]
    assert plan["minimum_serving_bytes"] == result["minimum_serving_bytes"]
    assert plan["estimate_min_disk_bytes"] > 0
    assert plan["source_bytes"] is None
    assert json.loads(Path(result["report"]).read_bytes())["plan"] == plan
    assert sdk.run_recipe(recipe, plan_only=True)["plan"] == plan


def test_pin_planned_revision_and_share_time_budget(tmp_path, monkeypatch):
    calls = []

    def compress(model_id, **opts):
        calls.append(opts)
        if opts.get("plan_only"):
            assert opts["revision"] == "main"
            return {"status": "planned", "revision": "a" * 40, "plan": {"budget_conflicts": []}}
        assert opts["revision"] == "a" * 40
        assert 0 < opts["settings"].compute_budget <= 90
        assert opts["cache_dir"] == str(tmp_path / "cache")
        assert opts["regression_only"] and not opts["smoke"]
        raise RuntimeError("offline simulation")

    monkeypatch.setattr(sdk.auto, "compress", compress)
    with pytest.raises(RuntimeError, match="offline simulation"):
        sdk.run_recipe(
            {
                "format": sdk.FORMAT,
                "model": "org/model",
                "revision": "main",
                "settings": {"compute_budget": 90},
            },
            output_root=tmp_path,
            cache_dir=tmp_path / "cache",
            regression_only=True,
        )
    assert len(calls) == 2
    report = json.loads(next(tmp_path.glob("*/summary.json")).read_text())
    assert report["status"] == "failed" and not report["qualified"]
    assert report["revision"] == "a" * 40


def test_offline_packed_recipe_and_reused_confirmation(tmp_path, monkeypatch, capsys):
    hf = pytest.importorskip("transformers")
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers

    source = tmp_path / "source"
    cfg = hf.LlamaConfig(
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
        hf.LlamaForCausalLM(cfg).save_pretrained(source)
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(64)}, unk_token="0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    hf.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0").save_pretrained(source)
    monkeypatch.chdir(source)
    # Exercise CLI overrides without a Hub call or a full smoke sweep.
    assert (
        cli.main(
            [
                "recipe",
                str(EXAMPLES / "local-smoke.json"),
                "--model",
                str(source),
                "--plan-only",
                "--output-root",
                str(tmp_path / "plans"),
            ]
        )
        == 0
    )
    planned = json.loads(capsys.readouterr().out)
    assert planned["status"] == "planned"
    assert json.loads(Path(planned["report"]).read_text())["plan"]["coverage"]["fraction"] > 0.9
    settings = sdk.auto.CompressionConfig(context_length=32, dtype="float32")
    mapping = {"format": sdk.FORMAT, "model": source, "settings": settings}
    result = sdk.run_recipe(mapping, output_root=tmp_path / "plans", plan_only=True, offline=True)
    assert result["coverage"] == planned["coverage"]
    assert mapping["settings"] is settings
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "format": sdk.FORMAT,
                "model": "./source",
                "offline": True,
                "cache_dir": "cache",
                "data": "data.jsonl",
                "holdout_data": "holdout.jsonl",
                "holdout_ledger": "seen.sqlite3",
                "settings": {
                    "target_device": "cpu",
                    "dtype": "float32",
                    "bits": [6],
                    "group_size": 16,
                    "max_ppl_increase": 1.0,
                    "rotation_trials": 1,
                    "refine_sites": 0,
                    "context_length": 32,
                    "eval_length": 16,
                    "calibration_tokens": 16,
                    "teacher_top_k": 8,
                    "kv_cache": "fp16",
                },
            }
        )
    )
    for name, splits, start in (
        ("data", ["calibration", "selection", "test", "long_test"], 3),
        ("holdout", ["test", "long_test"], 9),
    ):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(
                json.dumps({"split": split, "text": " ".join([str(idx)] * 16)}) + "\n"
                for idx, split in enumerate(splits, start=start)
            )
        )
    fresh = sdk.run_recipe(recipe)
    assert fresh["status"] == "passed" and fresh["qualified"]
    assert fresh["holdout"]["fresh"] and fresh["paired_quality"]["passed"]
    assert fresh["fidelity"]["top_k"] == 8
    assert fresh["cache_fidelity"]["passed"]
    assert Path(fresh["output_dir"]).parent == tmp_path / "runs"
    assert sdk.auto.verify_checkpoint(
        fresh["model"], expected_manifest_sha256=fresh["manifest_sha256"]
    )
    again = sdk.run_recipe(recipe)
    assert again["status"] == "regression_only" and not again["qualified"]
    assert "model" not in again and again["holdout"]["overlap_count"] == 2
    assert json.loads(Path(again["report"]).read_text())["calibration"]["sample_reused"]
    assert Path(fresh["model"]).is_dir()

    # A fixed recipe can advance through untouched batches without manual renaming.
    queue = tmp_path / "batches"
    queue.mkdir()
    used = (tmp_path / "holdout.jsonl").read_text()
    (queue / "00.jsonl").write_text(used.replace("9", "3"))  # same as calibration
    (queue / "01.jsonl").write_text(used)
    (queue / "02.jsonl").write_text(used.replace("9", "11"))  # partial overlap
    (queue / "03.jsonl").write_text(used.replace("9", "11").replace("10", "12"))
    batch = sdk.run_recipe(recipe, holdout_data=queue)
    assert batch["qualified"] and batch["holdout"]["skipped_batches"] == 3
    assert batch["holdout"]["batch"] == str((queue / "03.jsonl").resolve())
    lock = json.loads((Path(batch["report"]).parent / "selection-lock.json").read_text())
    assert lock["evaluation"]["holdout"] == batch["holdout"]
    empty = sdk.run_recipe(recipe, holdout_data=queue)
    assert not empty["qualified"] and empty["holdout"]["status"] == "exhausted"
    assert "fidelity" not in empty and "model" not in empty
    assert Path(batch["model"]).is_dir() and Path(fresh["model"]).is_dir()
    with pytest.raises(ValueError, match="specific holdout file"):
        sdk.run_recipe(recipe, holdout_data=queue, regression_only=True)
