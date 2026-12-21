"""Run a versioned RotQuant recipe from a Python mapping or a local JSON file.

Paths in JSON are relative to its directory. Python mappings and explicit
overrides use the current working directory. Each invocation has a private
output directory, even if planning or verification fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path

from . import auto, naming, qwen4_sdk, search

QuantisationName = naming.QuantisationName
propose_search = search.propose_search
review_qwen4_gain_search = qwen4_sdk.review_qwen4_gain_search
export_qwen4_gain_profile = qwen4_sdk.export_qwen4_gain_profile
qwen4_name = naming.qwen4_name
plan_qwen4_source = qwen4_sdk.plan_qwen4_source
plan_qwen4_matched = qwen4_sdk.plan_qwen4_matched
run_qwen4_matched = qwen4_sdk.run_qwen4_matched
review_qwen4_matched = qwen4_sdk.review_qwen4_matched
review_qwen4_adaptive = qwen4_sdk.review_qwen4_adaptive
review_qwen4_transfer = qwen4_sdk.review_qwen4_transfer
refine_qwen4_adaptive = qwen4_sdk.refine_qwen4_adaptive
train_qwen4_source = qwen4_sdk.train_qwen4_source
review_qwen4_source = qwen4_sdk.review_qwen4_source
review_qwen4_interventions = qwen4_sdk.review_qwen4_interventions
capture_qwen4_df11 = qwen4_sdk.capture_qwen4_df11
pack_qwen4_df11 = qwen4_sdk.pack_qwen4_df11
recover_qwen4_source = qwen4_sdk.recover_qwen4_source

FORMAT = "rotquant-recipe-v1"
_FLAGS = {"plan_only", "smoke", "offline", "regression_only", "keep_rejected"}
_PATHS = {"output_root", "cache_dir", "data", "holdout_data", "holdout_ledger"}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate recipe field {key!r}")
        result[key] = value
    return result


def _path(base, value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("expected a nonempty local path")
    return str((base / Path(value).expanduser()).resolve())


def _settings(values, base):
    if not isinstance(values, dict):
        raise TypeError("settings must be an object")
    unknown = values.keys() - {f.name for f in fields(auto.CompressionConfig)}
    if unknown:
        raise ValueError(f"unknown compression settings: {sorted(unknown)}")
    for key in ("bits", "ternary_blocks"):
        if key in values:
            if not isinstance(values[key], list):
                raise ValueError(f"{key} must be an array")
            values[key] = tuple(values[key])
    for key in ("history", "joint", "refit"):
        if key in values and type(values[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("compute_budget", "max_ppl_increase"):
        if key in values and type(values[key]) not in (float, int):
            raise ValueError(f"{key} must be a number")
    for key in ("prior_checkpoint", "reuse_text"):
        if values.get(key) is not None:
            values[key] = _path(base, values[key])
    return auto.CompressionConfig(**values)


def _load(source, overrides, *, development_only=False):
    if isinstance(source, Mapping):
        values = dict(source)
        if isinstance(values.get("settings"), auto.CompressionConfig):
            values["settings"] = asdict(values["settings"])
        if isinstance(values.get("model"), Path):
            values["model"] = values["model"].expanduser().resolve()
        for key in _PATHS | {"model"}:
            if isinstance(values.get(key), Path):
                values[key] = str(values[key])
        raw = json.dumps(values, allow_nan=False, indent=2).encode()
        base = Path.cwd()
    else:
        path = Path(source).expanduser().resolve()
        raw, base = path.read_bytes(), path.parent
    recipe = json.loads(raw, object_pairs_hook=_object)
    if not isinstance(recipe, dict) or recipe.get("format") != FORMAT:
        raise ValueError(f"expected a JSON object with format {FORMAT!r}")
    unknown = recipe.keys() - _FLAGS - _PATHS - {"format", "model", "revision", "settings"}
    if unknown:
        raise ValueError(f"unknown recipe fields: {sorted(unknown)}")
    model = recipe.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a local directory or a Hub model ID")
    revision = recipe.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError("revision must be a nonempty string")
    if overrides["model"] is not None:
        model, revision = _path(Path.cwd(), overrides["model"]), None
    elif model.startswith(("/", "./", "../", "~/")):
        model = _path(base, model)
    if Path(model).is_absolute():
        if not Path(model).is_dir():
            raise ValueError(f"missing local model directory: {model}")
        if revision is not None:
            raise ValueError("revision applies only to Hub models")
    else:
        from huggingface_hub.utils import validate_repo_id

        validate_repo_id(model)
        if Path(model).is_dir():
            raise ValueError("local model shadows Hub ID, use an explicit local path or change cwd")

    flags = {key: recipe.get(key, False) for key in _FLAGS}
    if any(type(x) is not bool for x in flags.values()) or any(
        type(overrides[k]) is not bool for k in _FLAGS - {"keep_rejected"}
    ):
        raise ValueError("recipe flags must be boolean")
    if flags["plan_only"] and flags["smoke"]:
        raise ValueError("plan_only and smoke are mutually exclusive")
    if overrides["smoke"] or overrides["plan_only"]:
        flags.update(smoke=overrides["smoke"], plan_only=overrides["plan_only"])
    for key in ("offline", "regression_only"):
        flags[key] |= overrides[key]

    paths = {}
    defaults = {"output_root": "runs", "cache_dir": "~/.cache/rotquant"}
    for key in sorted(_PATHS):
        if development_only and key == "holdout_data":
            # A study can tune a recipe before any confirmation batch exists.
            paths[key] = None
            continue
        value = recipe.get(key, defaults.get(key))
        if overrides[key] is not None:
            paths[key] = _path(Path.cwd(), overrides[key])
        elif value is not None or key in defaults:
            paths[key] = _path(base, value)
        else:
            paths[key] = None
    if flags["smoke"] and (paths["data"] or paths["holdout_data"]):
        raise ValueError("smoke uses built-in data and cannot take data or holdout_data")
    if not flags["plan_only"]:
        if flags["offline"] and not (paths["data"] or flags["smoke"]):
            raise ValueError("offline runs require local data or smoke mode")
        for key in ("data", "holdout_data"):
            if key == "holdout_data" and paths[key] and Path(paths[key]).is_dir():
                if flags["regression_only"]:
                    raise ValueError("regression_only requires a specific holdout file")
                continue
            if paths[key] and not Path(paths[key]).is_file():
                raise ValueError(f"missing {key} file: {paths[key]}")
    settings = _settings(recipe.get("settings", {}), base)
    return raw, dict(format=FORMAT, model=model, revision=revision, **paths, **flags), settings


def run_recipe(
    recipe: str | Path | Mapping,
    *,
    model: str | Path | None = None,
    output_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    data: str | Path | None = None,
    holdout_data: str | Path | None = None,
    holdout_ledger: str | Path | None = None,
    offline: bool = False,
    regression_only: bool = False,
    plan_only: bool = False,
    smoke: bool = False,
    progress: Callable[[str], None] = lambda _: None,
) -> dict:
    """Preflight once, then run one search pinned to the planned model revision.

    The model override selects a local checkpoint. Only a qualifying run
    returns a model path. Successful plan-only calls include metadata estimates
    in the returned plan, even when the worker's filesystem is remote.
    """
    if plan_only and smoke:
        raise ValueError("plan_only and smoke are mutually exclusive")
    raw, options, settings = _load(
        recipe,
        {
            "model": model,
            "output_root": output_root,
            "cache_dir": cache_dir,
            "data": data,
            "holdout_data": holdout_data,
            "holdout_ledger": holdout_ledger,
            "offline": offline,
            "plan_only": plan_only,
            "smoke": smoke,
            "regression_only": regression_only,
        },
    )
    root = Path(options["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    directory = Path(tempfile.mkdtemp(dir=root, prefix=stamp))
    (directory / "recipe.json").write_bytes(raw)
    auto._write(directory / "effective.json", {**options, "settings": asdict(settings)})
    plan = directory / "plan"
    summary = {
        "qualified": False,
        "output_dir": str(directory),
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "plan_report": str(plan / "report.json"),
        "report": str(plan / "report.json"),
        "revision": options["revision"],
    }
    progress(f"Recipe output · {directory}")
    started = time.monotonic()
    common = {
        "cache_dir": options["cache_dir"],
        "local_files_only": options["offline"],
        "progress": progress,
    }
    try:
        preflight = auto.compress(
            options["model"],
            revision=options["revision"],
            settings=settings,
            output_dir=plan,
            plan_only=True,
            **common,
        )
        summary["revision"] = preflight.get("revision") or options["revision"]
        summary["status"] = preflight["status"]
        if preflight["status"] != "planned":
            summary["reason"] = preflight.get("reason", "Planning stopped")
            return summary
        conflicts = preflight["plan"]["budget_conflicts"]
        summary["budget_conflicts"] = conflicts
        for key in ("coverage", "minimum_tensor_bytes", "minimum_serving_bytes"):
            if key in preflight["plan"]:
                summary[key] = preflight["plan"][key]
        if options["plan_only"]:
            # Studio receives the same summary on stdout locally and from Colab.
            # The worker's report path is not a file on the user's machine.
            summary["plan"] = preflight["plan"]
            return summary
        if conflicts:
            summary.update(status="no_qualified_model", reason=". ".join(conflicts))
            return summary
        if not Path(options["model"]).is_absolute() and not re.fullmatch(
            r"[0-9a-f]{40}", summary["revision"] or ""
        ):
            raise ValueError("planning did not resolve an immutable Hub model revision")
        remaining = settings.compute_budget - (time.monotonic() - started)
        if remaining <= 0:
            summary.update(status="budget_exhausted", reason="No time remaining after preflight")
            return summary
        run = directory / "run"
        summary["report"] = str(run / "report.json")
        report = auto.compress(
            options["model"],
            revision=summary["revision"],
            output_dir=run,
            settings=replace(settings, compute_budget=remaining),
            data=options["data"],
            holdout_data=options["holdout_data"],
            holdout_ledger=options["holdout_ledger"],
            regression_only=options["regression_only"],
            smoke=options["smoke"],
            keep_rejected=options["keep_rejected"],
            **common,
        )
        for key in (
            "status",
            "reason",
            "rejected",
            "holdout",
            "paired_quality",
            "fidelity",
            "cache_fidelity",
            "repetition",
            "agent",
        ):
            if key in report:
                summary[key] = report[key]
        if "coverage" in report.get("calibration", {}):
            summary["coverage"] = report["calibration"]["coverage"]
        if report["status"] == "passed" and report["qualified"]:
            summary.update(
                qualified=True,
                model=str(run / report["artifact"]),
                bytes=report["export"]["artifact_bytes"],
                manifest_sha256=report["export"]["manifest_sha256"],
            )
        return summary
    except Exception as exc:
        summary.update(status="failed", qualified=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        auto._write(directory / "summary.json", summary)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rotquant recipe", description=__doc__)
    parser.add_argument("recipe", type=Path, help=f"local {FORMAT} JSON file")
    parser.add_argument(
        "--model", type=Path, help="use a local checkpoint instead of the configured source"
    )
    parser.add_argument("--output-root", type=Path, help="create a new run beneath this directory")
    parser.add_argument("--cache-dir", type=Path, help="private activation and fit cache")
    parser.add_argument("--data", type=Path, help="local calibration and evaluation corpus")
    parser.add_argument(
        "--holdout-data", type=Path, help="verification file or directory of fresh batches"
    )
    parser.add_argument("--holdout-ledger", type=Path, help="shared verification history file")
    parser.add_argument("--offline", action="store_true", help="disable Hub downloads")
    parser.add_argument("--regression-only", action="store_true", help="never promote the result")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="stop after metadata planning")
    mode.add_argument("--smoke", action="store_true", help="use synthetic data without promotion")
    try:
        summary = run_recipe(
            **vars(parser.parse_args(argv)),
            progress=lambda msg: print(msg, file=sys.stderr, flush=True),
        )
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        print(f"rotquant recipe failed · {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["status"] in {"passed", "smoke_only", "planned"} else 2
