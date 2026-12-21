"""SDK boundaries for direct Qwen4 source plans and locally fitted candidates."""

import json

import pytest

from rotquant import sdk
from rotquant.eval.holdouts import ledger_controller
from scripts import qwen4_source_budget as budgeter
from scripts import qwen4_source_holdout as confirmation
from scripts import qwen4_source_train as trainer


@pytest.fixture
def source(tmp_path, monkeypatch):
    cache = tmp_path / "bf16"
    cache.mkdir()
    audit = tmp_path / "headers"
    audit.mkdir()

    def inventory(*, audit, cache):
        assert (cache or audit).is_dir()
        return "headers"

    def plan(specs, *, budget, mode):
        assert specs == "headers"
        return {
            "budget_bytes": budget,
            "ple_mode": mode,
            "projected_bytes": budget - 1,
            "artifact_bytes": None,
            "status": "estimate",
            "quality_passed": None,
        }

    monkeypatch.setattr(budgeter, "inventory", inventory)
    monkeypatch.setattr(budgeter, "plan", plan)

    def forbidden(*a, **kw):
        pytest.fail("planning or fitting entered the confirmation workflow")

    for operation in ("prepare", "score", "finish"):
        monkeypatch.setattr(confirmation, operation, forbidden)
    token = ledger_controller.set(forbidden)
    try:
        yield cache, audit, tmp_path / "run"
    finally:
        ledger_controller.reset(token)


def test_header_only_plan_has_unmeasured_target(source, monkeypatch):
    cache, audit, _ = source
    monkeypatch.setattr(trainer, "train", lambda *a, **kw: pytest.fail("planning started training"))
    metadata = sdk.plan_qwen4_source(audit=audit)
    assert metadata == sdk.plan_qwen4_source(cache=cache)
    assert metadata["status"] == "estimate" and metadata["artifact_bytes"] is None
    assert metadata["target"] == {
        "max_artifact_bytes": 11_000_000_000,
        "ppl_relative_increase_lt": 0.02,
        "requires_fresh_holdout": True,
    }
    assert metadata["ple_mode"] == "sign"
    assert metadata["quality_passed"] is None and not metadata["promoted"]
    for args in ({}, {"cache": cache, "audit": audit}):
        with pytest.raises(ValueError, match="exactly one"):
            sdk.plan_qwen4_source(**args)


def test_completed_and_existing_destinations_are_preserved(source, monkeypatch):
    cache, _, dest = source
    monkeypatch.setattr(
        trainer, "train", lambda *a, **kw: pytest.fail("would overwrite earlier weights")
    )
    (dest / "model").mkdir(parents=True)
    manifest = dest / "model" / "manifest.json"
    manifest.write_bytes(b"prior run")
    with pytest.raises(FileExistsError):
        sdk.train_qwen4_source(cache, dest)
    with pytest.raises(ValueError, match="resume"):
        sdk.train_qwen4_source(cache, dest, resume=True)
    with pytest.raises(ValueError, match="separate"):
        sdk.train_qwen4_source(cache, cache / "run")
    assert manifest.read_bytes() == b"prior run"


def test_fixed_rotation_control_keeps_training_steps(source, monkeypatch):
    cache, _, dest = source

    def observe(*args, **kwargs):
        assert kwargs["learn_rotation"] is False and kwargs["steps"] == 16
        raise InterruptedError("control reached trainer")

    monkeypatch.setattr(trainer, "train", observe)
    with pytest.raises(ValueError, match="boolean"):
        sdk.train_qwen4_source(cache, dest, learn_rotation=0)
    with pytest.raises(InterruptedError, match="control reached"):
        sdk.train_qwen4_source(cache, dest, steps=16, learn_rotation=False)


@pytest.mark.parametrize("issue", [None, "bytes", "passed", "plan", "overshoot", "receipt"])
def test_sdk_requires_a_measured_matching_package(source, monkeypatch, issue):
    cache, _, dest = source
    limit = 10_500_000_000 if issue != "overshoot" else 10
    verified = []

    def train(original, output, **kwargs):
        assert original == cache and output == dest
        assert kwargs == {
            "budget": limit,
            "learn_rotation": True,
            "compare_rotations": False,
            "mode": "sign",
            "steps": 3,
            "batch_size": 8,
            "resume": False,
            "seed": 4,
        }
        model = output / "model"
        model.mkdir(parents=True)
        pin = trainer.write(
            model / "manifest.json",
            {
                "plan": budgeter.plan(
                    "headers", budget=limit, mode="trellis4" if issue == "plan" else "sign"
                )
            },
        )
        size = trainer._bytes(model)
        report = {
            "format": "rotquant-qwen4-source-training-v1",
            "model": "model",
            "budget": limit,
            "manifest_sha256": pin,
            "artifact_bytes": size + int(issue == "bytes"),
            "layers": 40,
            "quality_passed": True if issue == "passed" else None,
            "within_budget": size <= limit,
        }
        trainer.write(output / "training.json", report if issue != "receipt" else {})
        return report

    def verify(model, pin):
        assert trainer.sha(model / "manifest.json") == pin
        verified.append(True)
        return json.loads((model / "manifest.json").read_bytes())

    monkeypatch.setattr(trainer, "train", train)
    monkeypatch.setattr(trainer, "verify", verify)
    options = {"steps": 3, "seed": 4, "budget": limit}
    if issue in ("plan", "receipt", "bytes", "passed"):
        with pytest.raises(ValueError):
            sdk.train_qwen4_source(cache, dest, **options)
        return
    result = sdk.train_qwen4_source(cache, dest, **options)
    assert result["quality_passed"] is None and not result["promoted"]
    assert result["model_path"] == str(dest / "model")
    assert verified == ([True] if issue is None else [])
    assert result["status"] == ("candidate" if issue is None else "over_budget")
