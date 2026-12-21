"""Test the rounded teacher residual on the selected trajectory before blind comparison."""

import argparse
import itertools
import math
from pathlib import Path

import torch

from rotquant import qwen4_residual as adapter
from rotquant import robust_search
from scripts import qwen4_adaptive_build as build
from scripts import qwen4_adaptive_check as comparison
from scripts import qwen4_adaptive_residual as repair
from scripts import qwen4_adaptive_search as study
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr


def make_overlay(run, output, base, report_pin):
    folder = run / "residual"
    comparison._pin(folder / "report.json", report_pin)
    report = tr._read(folder / "report.json")
    if (
        report["format"] != "qwen4-adaptive-residual-v1"
        or report["source"] != tr.SOURCE
        or report["calibration_sha256"] != build.CONFIG
        or report["rank"] != adapter.RANK
        or report["ridge"] != repair.DAMPING
        or report["manifest_sha256"] != base
        or len(report["layers"]) != 40
        or report["promoted"] is not False
        or report["quality_passed"] is not None
    ):
        raise ValueError("Wrong residual report or base")
    designs = {}
    for i, row in enumerate(report["layers"]):
        err = row["nmse"]
        info = tr._read(run / f"layer{i:02}.json")
        if (
            row["index"] != i
            or row["trace"] != info["trace"]
            or not math.isclose(err["identity"], min(info["nmse"].values()), abs_tol=1e-5)
            or set(err) != {"input", "routed", "identity"}
            or any(not math.isfinite(v) or v < 0 for v in err.values())
            or row["choice"] != min(("identity", "input", "routed"), key=err.get)
        ):
            raise ValueError("Changed residual selection")
        if row["choice"] != "identity":
            designs[str(i)] = row["choice"]
    if not designs:
        if report["factors_sha256"] is not None or report["bytes"] != 0:
            raise ValueError("Unexpected residual weights")
        return None, {}
    path = folder / "factors.safetensors"
    comparison._pin(path, report["factors_sha256"])
    if path.stat().st_size != report["bytes"]:
        raise ValueError("Unexpected residual size")
    output.mkdir()
    runtime._clone_file(path, output / path.name)
    pin = trace.write(
        output / "manifest.json",
        {
            "format": adapter.FORMAT,
            "base_manifest_sha256": base,
            "report_sha256": report_pin,
            "layers": designs,
            "factors_sha256": report["factors_sha256"],
        },
    )
    return pin, adapter.load(output, pin, base)


def proposals(sweeps):
    """Choose one unseen trajectory per method. Each gets the same logit sweep."""
    study.select(sweeps)
    profiles = dict(study.PROFILES)
    grid = itertools.product(
        (0.70, 0.775, 0.85, 0.925, 1.0, 1.075),
        (0.875, 0.925, 0.975, 1.0, 1.025, 1.05, 1.075, 1.125),
        (0.975, 1.0, 1.025, 1.05),
    )
    for i, triple in enumerate(grid):
        if triple not in study.PROFILES.values():
            profiles[f"trial{i}"] = triple
    # Compare routing policies at unit temperature. Each new forward can
    # then be rescored over all seven scales without recomputing its states.
    chosen = robust_search.propose_batch(
        {k: list(map(math.log, v)) for k, v in profiles.items()},
        {k: table["1.0"] for k, table in sweeps.items()},
        baseline="identity",
        seed=17,
        count=1,
        initial=5,
        **study.OPTIONS,
    )
    return {k: list(profiles[v[0]]) for k, v in chosen.items()}


def baseline(run, export_pin):
    folder = run / "study"
    comparison._pin(folder / "export.json", export_pin)
    receipt = tr._read(folder / "export.json")
    comparison._pin(folder / "search.json", receipt["search_sha256"])
    data = tr._read(folder / "search.json")
    frozen = folder / "frozen"
    model, manifest, profile, gains, overlay = runtime.load(frozen, receipt["manifest_sha256"])
    spec = tr._read(frozen / "manifest.json")
    if (
        data["format"] != "qwen4-adaptive-search-v1"
        or data["source"] != tr.SOURCE
        or data["windows"] != [study.FIRST, study.STOP]
        or data["split"] != "development"
        or manifest["format"] != build.FORMAT
        or data["manifest_sha256"] != spec["base_manifest_sha256"]
        or spec["search_sha256"] != receipt["search_sha256"]
        or profile != data["profile"]
        or overlay
        or not torch.equal(gains, torch.ones_like(gains))
        or receipt["artifact_bytes"] != tr._bytes(frozen)
    ):
        raise ValueError("Inconsistent adaptive search")
    sweeps = data["search"]["sweeps"]
    _, name, chosen = study.select(sweeps)
    if chosen != profile or name != data["branch"]:
        raise ValueError("Different winning trajectory")
    return (
        model,
        manifest,
        profile,
        gains,
        data["manifest_sha256"],
        sweeps[name][str(profile[-1])],
        proposals(sweeps),
    )


def review(reference, sweep):
    if len(reference) != study.N or (sweep and set(sweep) != {str(s) for s in study.SCALES}):
        raise ValueError("Incomplete paired search")
    return robust_search.review(
        {"baseline": reference, **sweep}, baseline="baseline", **study.OPTIONS
    )


def choose_trial(reference, profile, candidates, trials):
    if set(trials) != set(candidates) or set(trials) != {"bayes", "random"}:
        raise ValueError("Expected the paired search trajectories")
    losses = {"baseline": reference}
    for name, table in trials.items():
        if set(table) != {str(s) for s in study.SCALES} or len(reference) != study.N:
            raise ValueError("Incomplete trajectory sweep")
        losses.update({f"{name}@{key}": row for key, row in table.items()})
    report = robust_search.review(losses, baseline="baseline", **study.OPTIONS)
    key = report["selected"]
    if key != "baseline":
        name, scale = key.split("@")
        profile = [*candidates[name], *candidates[name], float(scale)]
    return report, profile, losses[key]


@torch.inference_mode()
def refine(run, parent, records, output, export_pin, report_pin, threads=4):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if (
        output.resolve().is_relative_to((run / "study").resolve())
        or output.resolve().is_relative_to((run / "model").resolve())
        or output.resolve().is_relative_to(parent.resolve())
    ):
        raise ValueError("Use a separate fresh study directory")
    model, m, profile, gains, base, reference, candidates = baseline(run, export_pin)
    output.mkdir(parents=True)
    tokens, _, _ = study._inputs(parent, records)
    trial_rows = {}
    measured = {}
    for name, triple in candidates.items():
        key = tuple(triple)
        if key not in measured:
            states, _, head = runtime.forward(
                model, m, tokens, gains, profile=[*triple, *triple, 1.0], threads=threads
            )
            measured[key] = study._sweep(m["config"], head, states, tokens)
            del states, head
        trial_rows[name] = measured[key]
        print(
            name,
            triple,
            min(math.exp(math.fsum(v) / study.N) for v in measured[key].values()),
            flush=True,
        )
    decision, profile, reference = choose_trial(reference, profile, candidates, trial_rows)
    print("Follow-up", decision["selected"], flush=True)
    overlay = output / "overlay"
    pin, correction = make_overlay(run, overlay, base, report_pin)
    sweep = {}
    if correction:
        states, _, head = runtime.forward(
            model, m, tokens, gains, profile=profile, overlay=correction, threads=threads
        )
        sweep = study._sweep(m["config"], head, states, tokens)
    result = review(reference, sweep)
    selected = result["selected"]
    keep = selected != "baseline"
    profile = [*profile[:-1], float(selected) if keep else profile[-1]]
    comparison._pin(run / "study/export.json", export_pin)
    comparison._pin(run / "residual/report.json", report_pin)
    dest = output / "study"
    dest.mkdir()
    proof = trace.write(
        dest / "search.json",
        {
            "format": "qwen4-adaptive-refinement-v1",
            "source": tr.SOURCE,
            "records": build.mixed.stream.RECORDS,
            "windows": [study.FIRST, study.STOP],
            "manifest_sha256": base,
            "export_sha256": export_pin,
            "report_sha256": report_pin,
            "profile": profile,
            "followup": {"candidates": candidates, "sweeps": trial_rows, "selection": decision},
            "reference": reference,
            "sweeps": sweep,
            "selection": result,
            "use_residual": keep,
            "overlay_sha256": pin if keep else None,
            "promoted": False,
            "quality_passed": None,
        },
    )
    release = runtime.export(
        model,
        base,
        dest / "frozen",
        profile,
        gains,
        search_pin=proof,
        overlay=overlay if keep else None,
        overlay_pin=pin if keep else None,
    )
    print(
        "Residual",
        keep,
        {k: round(math.exp(v["nll"]), 5) for k, v in result["scores"].items()},
        flush=True,
    )
    print("Frozen", release["manifest_sha256"], release["artifact_bytes"], flush=True)
    return trace.write(dest / "export.json", release)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "parent", "records", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    for k in ("export-pin", "report-pin"):
        cli.add_argument("--" + k, required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    print(refine(**vars(args)))
