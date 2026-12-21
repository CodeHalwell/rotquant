"""Local-only SDK boundaries for the matched direct IQ research workflow."""

import copy
import json
from pathlib import Path

import pytest

from rotquant import qwen4_sdk, sdk
from scripts import qwen4_matched_study as study


def test_matched_plan_is_unmeasured_and_never_runs_study(tmp_path, monkeypatch):
    def plan(cache):
        assert cache == tmp_path
        return {"budget_bytes": study.mixed.CAP, "projected_bytes": 11_979_997_842}

    monkeypatch.setattr(study.mixed, "plan", plan)
    monkeypatch.setattr(study, "run", lambda *a, **kw: pytest.fail("planning launched a study"))
    assert sdk.plan_qwen4_matched is qwen4_sdk.plan_qwen4_matched
    result = sdk.plan_qwen4_matched(str(tmp_path))
    assert result["status"] == "estimate" and result["artifact_bytes"] is None
    assert result["target"]["max_artifact_bytes"] == study.mixed.CAP
    assert result["target"]["requires_fresh_holdout"] is True
    assert result["quality_passed"] is None and result["promoted"] is False
    assert result["research_only"] and result["split"] == "development"
    assert not list(tmp_path.iterdir())


def test_matched_preserves_an_existing_run(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "run", lambda *a, **kw: pytest.fail("would start another study"))
    with pytest.raises(FileExistsError):
        sdk.run_qwen4_matched(*([tmp_path] * 6))


@pytest.mark.parametrize(
    ("issue", "cold"),
    [
        (None, True),
        (None, False),
        ("digest", False),
        ("size", False),
        ("promoted", False),
        ("quality", False),
        ("split", False),
        ("changed", False),
    ],
)
def test_matched_verifies_local_summary_and_frozen_package(tmp_path, monkeypatch, issue, cold):
    paths = [tmp_path / k for k in ("bf16", "diagnostic", "records", "probe", "trial11", "out")]

    def run(*args, threads, queries):
        expected = [paths[0], None, paths[2], None, None, paths[5]] if cold else paths
        assert list(args) == expected and (threads, queries) == (2, 5)
        dest = args[-1]
        frozen = dest / "study/frozen"
        frozen.mkdir(parents=True)
        manifest = study.tr.write(frozen / "manifest.json", {"model": "test"})
        check = dest / "check"
        check.mkdir()
        comparison = study.tr.write(check / "comparison.json", {"split": "development"})
        digest = study.tr.write(
            dest / "summary.json",
            {
                "format": "qwen4-matched-study-v1",
                "source": study.tr.SOURCE,
                "records": study.mixed.stream.RECORDS,
                "split": "holdout" if issue == "split" else "development",
                "threads": threads,
                "queries_per_arm": queries,
                "quality_passed": True if issue == "quality" else None,
                "promoted": issue == "promoted",
                "artifact_bytes": study.tr._bytes(frozen) + int(issue == "size"),
                "frozen_sha256": manifest,
                "comparison_sha256": comparison,
            },
        )
        if issue == "changed":
            (check / "comparison.json").write_bytes(b"changed")
        return "0" * 64 if issue == "digest" else digest

    monkeypatch.setattr(study, "run", run)
    assert sdk.run_qwen4_matched is qwen4_sdk.run_qwen4_matched
    if issue is not None:
        with pytest.raises(ValueError):
            sdk.run_qwen4_matched(*paths, threads=2, queries=5)
        return
    if cold:
        result = sdk.run_qwen4_matched(
            paths[0], records=paths[2], output=paths[5], threads=2, queries=5
        )
    else:
        result = sdk.run_qwen4_matched(*map(str, paths), threads=2, queries=5)
    assert result["status"] == "research" and result["research_only"]
    assert result["quality_passed"] is None and result["promoted"] is False
    assert result["summary_sha256"] == study.tr.sha(paths[-1] / "summary.json")
    assert Path(result["model_path"]) == paths[-1] / "study/frozen"
    assert Path(result["comparison_path"]) == paths[-1] / "check/comparison.json"


@pytest.mark.parametrize("missing", ["records", "output"])
def test_cold_start_requires_records_and_new_output(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(study, "run", lambda *a, **kw: pytest.fail("invalid study started"))
    kwargs = {"records": tmp_path / "records", "output": tmp_path / "out"}
    del kwargs[missing]
    with pytest.raises(ValueError, match=missing):
        sdk.run_qwen4_matched(tmp_path / "cache", **kwargs)


@pytest.mark.parametrize("optional", ["diagnostic_cache", "probe", "base"])
def test_invalid_supplied_input_is_never_silently_skipped(tmp_path, monkeypatch, optional):
    monkeypatch.setattr(study, "run", lambda *a, **kw: pytest.fail("invalid study started"))
    with pytest.raises(ValueError, match="nonempty"):
        sdk.run_qwen4_matched(
            tmp_path / "cache",
            records=tmp_path / "records",
            output=tmp_path / "out",
            **{optional: " "},
        )


def _development_receipt(*, qat):
    runner = study.search
    controls = {"identity": [3.0] * 48, "fitted": [3.1] * 48}
    if qat:
        controls["qat"] = [2.9] * 48
    prefix = runner.choose_prefix(controls)
    branch = prefix["selected"]
    control = controls[branch]

    def measure(key, settings):
        loss = control[0] + sum((v - 1) ** 2 for v in settings)
        return {str(s): [loss - (0.05 if qat and s == 0.97 else 0)] * 48 for s in runner.SCALES}

    result = runner.search(measure, control, queries=2, verbose=False)
    selected = result["sweeps"][result["selected"]][str(result["profile"][-1])]
    final = runner.bo.review(
        {"raw": controls["identity"], "selected": selected}, baseline="raw", **runner.OPTIONS
    )
    return {
        "format": "qwen4-matched-search-v1",
        "source": study.tr.SOURCE,
        "records": study.mixed.stream.RECORDS,
        "windows": [0, 48],
        "manifest_sha256": "a" * 64,
        "replay_sha256": "b" * 64,
        "overlay_sha256": "c" * 64 if qat else None,
        "prefix": prefix,
        "control_nll": controls,
        "search": result,
        "vs_raw": final,
        "branch": branch,
        "profile": result["profile"],
        "promoted": False,
        "quality_passed": None,
    }


@pytest.fixture(scope="module")
def search_data():
    return _development_receipt(qat=True)


@pytest.fixture
def search_path(tmp_path):
    folder = tmp_path / "study"
    folder.mkdir()
    return folder / "search.json"


@pytest.mark.parametrize("qat", [True, False])
def test_review_replays_only_the_pinned_search_and_returns_aggregates(
    search_path, search_data, qat, monkeypatch, capsys
):
    data = search_data if qat else _development_receipt(qat=False)
    pin = study.tr.write(search_path, data)
    read = Path.read_bytes
    opened = []

    def checked_read(path):
        opened.append(path)
        assert path == search_path
        return read(path)

    def never(*a, **kw):
        pytest.fail("review attempted to run a model or final comparison")

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    monkeypatch.setattr(study.search, "run", never)
    monkeypatch.setattr(study.search.runtime, "forward", never)
    monkeypatch.setattr(study.check, "compare", never)
    assert sdk.review_qwen4_matched is qwen4_sdk.review_qwen4_matched
    result = sdk.review_qwen4_matched(str(search_path), sha256=pin)
    assert opened == [search_path] and not capsys.readouterr().out
    search = data["search"]
    assert result["search_sha256"] == pin and result["split"] == "development"
    assert result["scored_tokens"] == 48 * 127
    assert result["selected"] == "p000" and result["leaders"] == search["leaders"]
    assert result["kept_search_profile"] is qat
    assert result["branch"] == data["branch"] and result["profile"] == data["profile"]
    assert result["settings"] == search["settings"]
    assert result["observed"] == len(search["scores"])
    assert result["scores"]["p000"]["nll"] == pytest.approx(2.85 if qat else 3.0)
    assert result["robust_delta_vs_raw"] == pytest.approx(-0.15 if qat else 0.0)
    assert result["quality_passed"] is None and not result["promoted"]
    assert result["next_experiments"] == [
        {"id": k, "settings": v, "status": "unmeasured"}
        for k, v in search["next_experiments"].items()
    ]
    assert result["scores"].keys().isdisjoint(search["next_experiments"])
    assert all(set(v) == {"nll", "robust_delta", "logit_scale"} for v in result["scores"].values())
    assert not {"control_nll", "prefix", "vs_raw", "sweeps", "search"}.intersection(result)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize(
    ("keys", "wrong"),
    [
        (("source",), "d" * 64),
        (("records",), "d" * 64),
        (("windows",), [48, 64]),
        (("overlay_sha256",), None),
        (("replay_sha256",), "bad"),
        (("control_nll", "verification"), [1] * 48),
        (("comparison",), {"split": "test"}),
        (("prefix", "split"), "test"),
        (("search", "split"), "confirmation"),
        (("vs_raw", "selected"), "raw"),
        (("branch",), "identity"),
        (("profile", 3), 0.94),
        (("promoted",), True),
        (("quality_passed",), False),
        (("search", "settings", "p000", 0), True),
        (("search", "queries_per_arm"), 9),
        (("search", "sweeps", "p000", "1.0"), [2.9] * 47),
        (("search", "sweeps", "p000", "0.97", 0), -0.1),
        (("search", "sweeps", "p000", "0.97", 0), 2.1),
        (("search", "groups", "random", 0), "p000"),
        (("search", "groups", "bayes", 0), "p000"),
        (("search", "scores", "p000", "robust_delta"), -1.0),
        (("search", "leaders", "bayes"), "p002"),
        (("search", "scales", "p000"), 0.94),
        (("search", "next_experiments"), {}),
    ],
)
def test_review_rejects_altered_protocol_or_ranking_even_if_repinned(
    search_path, search_data, keys, wrong
):
    data = copy.deepcopy(search_data)
    target = data
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = wrong
    pin = study.tr.write(search_path, data)
    with pytest.raises(ValueError):
        sdk.review_qwen4_matched(search_path, sha256=pin)


def test_review_rejects_wrong_digest_links_wrong_location_and_duplicate_keys(
    search_path, search_data
):
    pin = study.tr.write(search_path, search_data)
    with pytest.raises(ValueError, match="digest"):
        sdk.review_qwen4_matched(search_path, sha256="f" * 64)
    other = search_path.rename(search_path.parent / "comparison.json")
    with pytest.raises(ValueError, match="study/search.json"):
        sdk.review_qwen4_matched(other, sha256=pin)
    search_path.symlink_to(other)
    with pytest.raises(ValueError, match="study/search.json"):
        sdk.review_qwen4_matched(search_path, sha256=pin)
    search_path.unlink()
    search_path.write_text('{"split":"test","split":"development"}')
    with pytest.raises(ValueError, match="duplicate"):
        sdk.review_qwen4_matched(search_path, sha256=study.tr.sha(search_path))
