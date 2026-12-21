"""The recipe catalogue can only export plans or repeat isolated metadata checks."""

import hashlib
import json
from collections import Counter

import pytest

from scripts import plan_recipe as cli

QWEN = "Qwen/Qwen3.8-27B"
BASE = "thinkingmachines/Inkling-2-Mini-Base"
MOE = "google/gemma-4-26B-A4B"


def test_list_and_export_every_plan(tmp_path, capsys):
    from rotquant.special_sources import SOURCES

    cli.main([])
    rows = json.loads(capsys.readouterr().out)
    assert Counter(row["stage"] for row in rows) == {
        "metadata": 6,
        "released": 1,
        "blocked": 3,
        "inspect": 1,
    }
    plans = cli.catalogue()
    assert plans[BASE]["config_sha256"] == SOURCES[BASE].config_sha
    assert plans[BASE]["recipe"]["revision"] == SOURCES[BASE].revision
    for i, row in enumerate(rows):
        output = tmp_path / str(i)
        model = row["model"]
        cli.main(["--model", model, "--output", str(output)])
        plan = json.loads(capsys.readouterr().out)
        assert plan == plans[model] == json.loads((output / "plan.json").read_bytes())
        assert plan["recipe"] == json.loads((output / "recipe.json").read_bytes())
        assert {p.name for p in output.iterdir()} == {"plan.json", "recipe.json"}


def test_preserves_existing_output(tmp_path):
    path = tmp_path / "recipe.json"
    path.write_bytes(b"old")
    with pytest.raises(SystemExit):
        cli.main(["--model", QWEN, "--output", str(tmp_path)])
    assert path.read_bytes() == b"old"
    assert not (tmp_path / "plan.json").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--verify"],
        ["--model", "unknown/model"],
        ["--model", BASE, "--verify"],
        ["--model", MOE, "--verify"],
        ["--model", QWEN, "--verify"],
        ["--model", QWEN, "--bits", "1"],
    ],
)
def test_invalid_requests_fail_before_export(args, tmp_path):
    output = tmp_path / "output"
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--output", str(output)])
    assert exc.value.code == 2 and not output.exists()


@pytest.mark.parametrize(
    ("model", "change"),
    [
        (QWEN, {"revision": "main"}),
        (QWEN, {"plan_only": False}),
        (QWEN, {"smoke": True}),
        (BASE, {"revision": "a" * 40}),
        (MOE, {"format": "rotquant-recipe-v1"}),
    ],
)
def test_rejects_changed_recipe_contract(model, change):
    row = cli.catalogue()[model]
    row["recipe"].update(change)
    with pytest.raises(ValueError):
        cli._validate(row)


def test_rejects_duplicate_entries(tmp_path, monkeypatch):
    row = cli.catalogue()[QWEN]
    (tmp_path / "model-plans.json").write_text(json.dumps([row, row]))
    monkeypatch.setattr(cli, "RECIPES", tmp_path)
    with pytest.raises(ValueError, match="duplicate model"):
        cli.catalogue()


def test_config_hash_and_isolated_replay(tmp_path, monkeypatch, capsys):
    from rotquant import sdk

    config = tmp_path / "config.json"
    config.write_bytes(b'{"architectures":["Example"]}')
    (tmp_path / "model.safetensors").touch()
    row = cli.catalogue()[QWEN]
    monkeypatch.setattr(cli, "catalogue", lambda: {QWEN: row})
    args = ["--model", QWEN, "--config", str(config), "--verify"]
    calls = []
    sizes = {key: {"tensor_bytes": n} for key, n in row["tensor_bytes"].items()}

    def replay(recipe, *, model, offline, plan_only, output_root, cache_dir):
        calls.append(model)
        assert recipe == row["recipe"] and offline and plan_only
        assert model.parent == output_root.parent == cache_dir.parent
        assert list(model.iterdir()) == [model / "config.json"]
        assert (model / "config.json").read_bytes() == config.read_bytes()
        return {
            "status": "planned",
            "plan": {
                "mode": "metadata_only",
                "architecture": "Example",
                "per_bit": sizes,
                "runtime": {"capacity_known": row["cache_known"]},
                "projection_fraction": row["coverage"],
                "projection_count": row["projections"],
            },
        }

    monkeypatch.setattr(sdk, "run_recipe", replay)
    with pytest.raises(SystemExit):
        cli.main(args)
    assert not calls and "SHA256 mismatch" in capsys.readouterr().err
    row["config_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
    cli.main(args)
    assert json.loads(capsys.readouterr().out) == row
    assert len(calls) == 1 and not calls[0].parent.exists()
    sizes["3"]["tensor_bytes"] += 1
    with pytest.raises(SystemExit):
        cli.main([*args, "--output", str(tmp_path / "mismatch")])
    assert not (tmp_path / "mismatch").exists()
    assert "tensor_bytes differs" in capsys.readouterr().err
