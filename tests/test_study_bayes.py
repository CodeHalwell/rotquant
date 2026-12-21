"""Exercise the optional adviser without weights, inference or confirmation data."""

import json
import math

import pytest

from rotquant import auto, bayes, cli, sdk, study


def trial(settings, increase=0.1, **extra):
    return {
        "tier": "RQ4",
        "settings": settings,
        "increase": increase,
        "status": "development_only",
        "within_budget": True,
        "bytes": 90,
        **extra,
    }


def proposal(trials, remaining=8):
    return study.bayesian_agent({"tier": "RQ4", "trials": trials, "remaining_rounds": remaining})


@pytest.mark.parametrize("width", study.TIERS.values())
@pytest.mark.parametrize("joint,rotations,sites", [(False, 1, 0), (True, 2, 4), (True, 24, 70)])
def test_all_recipes_fit_existing_bounds(width, joint, rotations, sites):
    cfg = auto.CompressionConfig(
        bits=(width,), joint=joint, max_bytes=100, rotation_trials=rotations, refine_sites=sites
    )
    first = study._knobs(cfg)
    pool = study._bayes_pool(first, width)
    assert study.fingerprint(first) in pool
    bayes.validate({k: v[1] for k, v in pool.items()}, {})
    for settings, _ in pool.values():
        actual = study._validate_choice(cfg, first, settings, f"RQ{width}")
        assert actual.max_bytes == 100 and ("ternary" in actual.bits) == joint
        assert set(actual.scalar_bits) <= {width - 1, width, width + 1}


def test_only_in_budget_scored_development_trials_feed_the_surrogate(monkeypatch):
    first = study._knobs(auto.CompressionConfig(bits=(4,), max_bytes=100))
    choices = [cfg for cfg, _ in study._bayes_pool(first, 4).values() if cfg != first]
    history = [
        trial(first, 0.3, passes_selection=False),
        trial(choices[0], -0.7, bytes=101),
        trial(choices[1], -0.8, repetition={"passed": False}),
        trial(choices[2], -0.2, status="no_qualified_model"),
        trial(choices[3], -0.1, tier="RQ5"),
        trial(choices[4], None, bytes=None),
        trial(choices[5], -0.02),
    ]

    def choose(points, observed, *, seed, initial):
        expected = {
            study.fingerprint(first): math.log1p(0.3),
            study.fingerprint(choices[5]): math.log1p(-0.02),
        }
        assert observed == expected and initial == 3 and seed == 0
        assert all(study.fingerprint(t["settings"]) not in points for t in history[1:-1])
        return next(k for k in points if k not in observed)

    monkeypatch.setattr(bayes, "suggest", choose)
    assert proposal(history)["settings"] not in [t["settings"] for t in history]


def test_coding_failure_restricts_width_and_each_tier_can_stop():
    first = study._knobs(auto.CompressionConfig(bits=(4,)))
    assert proposal([trial(first, repetition={"passed": False})])["settings"]["bits"] == [4, 5]
    assert proposal([trial(first, repetition={"status": "inconclusive"})])["stop"]
    assert proposal([trial(first)], remaining=0)["stop"]
    history = [trial(cfg) for cfg, _ in study._bayes_pool(first, 4).values()]
    assert proposal(history)["stop"]


def test_cli_study_uses_gp_and_preserves_budget_and_data_checks(tmp_path, monkeypatch, capsys):
    dev = tmp_path / "development.jsonl"
    dev.touch()
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            {
                "format": sdk.FORMAT,
                "model": str(tmp_path),
                "offline": True,
                "data": dev.name,
                "output_root": "runs",
                "settings": {"compute_budget": 30, "max_bytes": 100},
            }
        )
    )
    calls = []

    def compress(model, *, settings, output_dir, **kwargs):
        assert "holdout_data" not in kwargs and 0 < settings.compute_budget <= 30
        if kwargs.get("plan_only"):
            return {"status": "planned"}
        assert kwargs["development_only"] and settings.max_bytes == 100
        calls.append(study._knobs(settings))
        report = {
            "status": "development_only",
            "source_hash": "a" * 64,
            "dataset": {"splits": {"calibration": {"digest": "c"}, "selection": {"digest": "s"}}},
            "selection": {"increase": 0.15 / len(calls), "passes_selection": False},
            "export": {"artifact_bytes": 90},
        }
        auto._write(output_dir / "report.json", report)
        return report

    monkeypatch.setattr(auto, "compress", compress)
    args = ["study", str(recipe), "--tiers", "RQ4", "--rounds", "6", "--bayes"]
    assert cli.main(args) == 0
    study_result = json.loads(capsys.readouterr().out)
    assert study_result["adviser"] == "bayes" and study_result["status"] == "development_only"
    assert not study_result["finalists"] and not study_result["qualified"]
    assert len({study.fingerprint(k) for k in calls}) == 6 and calls[0]["bits"] == [4]
    root = next((tmp_path / "runs").glob("study-*"))
    reasons = [json.loads(f.read_text())["reason"] for f in sorted(root.glob("*/proposal.json"))]
    assert "seeded" in reasons[0] and "expected improvement" in reasons[2]
    with pytest.raises(SystemExit):
        cli.main([*args, "--agent", "other"])
