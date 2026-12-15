"""The new cap is opt-in and preserves the frozen qualification protocol."""

import sys
from types import SimpleNamespace

import pytest

from scripts import optimise_joint_4b as runner


@pytest.mark.parametrize(
    "args,budget", [([], 2_750_000_000), (["--max-bytes", "2650000000"], 2_650_000_000)]
)
def test_budget_reaches_quality_search(monkeypatch, args, budget):
    argv = ["runner"]
    for k in ("model", "prior", "cache", "data", "output"):
        argv.extend(["--" + k, k])
    monkeypatch.setattr(sys, "argv", argv + args)
    monkeypatch.setattr(runner, "frozen_inputs", lambda *_: {})
    settings = {}
    torch = SimpleNamespace(
        manual_seed=lambda seed: None,
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace())),
    )
    monkeypatch.setattr(runner, "torch", torch)

    def capture(model, **kwargs):
        settings.update(kwargs)
        return {"status": "qualified", "qualified": True}

    monkeypatch.setattr(runner, "compress", capture)
    assert runner.main() == 0
    cfg = settings["settings"]
    assert cfg.joint and cfg.max_bytes == budget and cfg.objective == "quality"
    assert cfg.max_ppl_increase == 0.02 and cfg.vision_bits == 6
    assert cfg.prior_sha256 == runner.PRIOR and cfg.kv_cache == "fp16"
    assert settings["keep_rejected"] and settings["revision"] == runner.REVISION


def test_locked_recipe_requires_identical_fits_and_fits_budget(tmp_path):
    import json

    from rotquant.auto import _locked_text
    from rotquant.auto_bank import Variant
    from rotquant.auto_search import recipe_id

    lock = tmp_path / "selection-lock.json"
    v = Variant("proj", 4, 100, 1e-4, "known")
    other = Variant("proj", 3, 75, 2e-4, "new")
    table = {"proj": [other, v]}
    expected = {"proj": v}
    lock.write_text(
        json.dumps(
            {
                "source_hash": "teacher",
                "projections": {"proj": {"key": v.key}},
                "recipe": recipe_id(expected),
            }
        )
    )
    assert _locked_text(lock, "teacher", table, 100) == expected
    with pytest.raises(ValueError, match="budget"):
        _locked_text(lock, "teacher", table, 99)
    with pytest.raises(ValueError, match="incompatible"):
        _locked_text(lock, "unrelated", table, 100)
    with pytest.raises(ValueError, match="missing"):
        _locked_text(lock, "teacher", {"proj": [other]}, 100)


def test_mixed_vision_and_text_lock_validation():
    with pytest.raises(ValueError, match="vision_w3_mlps"):
        runner.CompressionConfig(joint=True, vision_bits=5, vision_w3_mlps=2)
    with pytest.raises(ValueError, match="reuse_text"):
        runner.CompressionConfig(joint=True, max_bytes=1, max_trials=2, reuse_text="file")
