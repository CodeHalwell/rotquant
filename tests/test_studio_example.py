"""Exercise Studio's offline example with actual weights and both study tiers."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import studio_example


def test_offline_example_cli_and_development_study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_PROGRESS_BARS"):
        monkeypatch.setenv(key, "1")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer

    from rotquant.study import run_study

    process = subprocess.run(
        [sys.executable, "-m", "scripts.studio_example"],
        env={**os.environ, "PYTHONPATH": str(Path(studio_example.__file__).parents[1])},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    (line,) = process.stdout.splitlines()
    receipt = json.loads(line)
    assert receipt.pop("format") == "rotquant-studio-example-v1"
    assert set(receipt) == {"model", "data", "recipe"}
    model, data, recipe = (Path(receipt[name]) for name in ("model", "data", "recipe"))
    example = recipe.parent
    assert example.parent == tmp_path.resolve() / "runs/studio-examples"
    assert model.parent == data.parent == example
    assert json.loads((model / "config.json").read_text())["num_hidden_layers"] == 1
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    assert {row["split"] for row in rows} == {"calibration", "selection"}
    assert len({row["text"] for row in rows}) == len(rows) == 4
    assert all("<unk>" not in tokenizer.encode(row["text"]).tokens for row in rows)

    study = run_study(recipe, tiers=["RQ3", "RQ4"], rounds=1)
    assert study["status"] == "development_only"
    assert not study["qualified"] and not study["confirmations"]
    output = Path(study["output_dir"])
    assert output.parent == example / "results"
    effective = json.loads((output / "effective.json").read_text())
    assert effective["offline"] and effective["settings"]["target_device"] == "cpu"
    assert effective["cache_dir"] == str(example / "cache")
    small, large = study["trials"]
    assert 0 < small["bytes"] < large["bytes"]
    for bits, trial in zip(("3", "4"), (small, large), strict=True):
        assert trial["tier"] == f"RQ{bits}" and trial["widths"] == {bits: 7}
        assert trial["tokens"] > 0 and math.isfinite(trial["increase"]) and trial["increase"] != 0
        report = json.loads((output / trial["report"]).read_text())
        assert set(report["dataset"]["splits"]) == {"calibration", "selection"}
        assert (output / trial["report"]).with_name("proposal.json").is_file()

    before = (output / "study.json").read_bytes()
    other = studio_example.create_example()
    assert Path(other["recipe"]).parent != example
    assert (output / "study.json").read_bytes() == before


def test_example_rejects_redirected_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    target = tmp_path / "existing"
    target.mkdir()
    (tmp_path / "runs/studio-examples").symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="local example directory"):
        studio_example.create_example()
    assert not list(target.iterdir())
