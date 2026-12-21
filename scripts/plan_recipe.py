"""Plan a public Hugging Face URL or export an offline Studio entry without weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

RECIPES = Path(__file__).resolve().parents[1] / "recipes"
_TEXT = {"title", "architecture", "scope", "protect", "check", "guide"}
_FIELDS = _TEXT | {"stage", "config_sha256", "layers", "context", "recipe"}
_METADATA = {"projections", "coverage", "cache_known", "tensor_bytes"}
_IDENTITY = {"format", "model", "revision", "plan_only"}
_BASE = "thinkingmachines/Inkling-2-Mini-Base"
_SETTINGS = {
    "bits": list,
    "context_length": int,
    "teacher_top_k": int,
    "max_ppl_increase": float,
    "vocabulary": str,
    "kv_cache": str,
    "dtype": str,
    "objective": str,
}


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _object(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def _bits(widths):
    return (
        isinstance(widths, list)
        and widths
        and all(type(b) is int and 1 <= b <= 8 for b in widths)
        and widths == sorted(set(widths))
    )


def _validate(row):
    stage, recipe = row["stage"], row["recipe"]
    _check(stage in {"blocked", "released", "inspect", "metadata"}, "unknown stage")
    _check(
        row.keys() == (_FIELDS | _METADATA if stage == "metadata" else _FIELDS),
        "incorrect plan fields",
    )
    for field in _TEXT:
        _check(isinstance(row[field], str) and row[field].strip(), f"invalid {field}")
    for field in ("layers", "context"):
        _check(type(row[field]) is int and row[field] > 0, f"invalid {field}")
    model = recipe["model"]
    _check(
        re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", model, re.ASCII)
        and ".." not in model
        and "--" not in model,
        "invalid Hub model ID",
    )
    _check(re.fullmatch("[0-9a-f]{40}", recipe["revision"]), "immutable revision required")
    _check(re.fullmatch("[0-9a-f]{64}", row["config_sha256"]), "invalid config pin")
    if stage == "inspect" or model == _BASE:
        base = json.loads(
            (RECIPES / "inkling-2-mini-base.json").read_bytes(), object_pairs_hook=_object
        )
        _check(
            stage == "inspect"
            and recipe == base
            and model == _BASE
            and recipe["format"] == "rotquant-special-v1",
            "unexpected inspection recipe",
        )
        return
    _check(recipe["plan_only"] is True, "only planning recipes are allowed")
    if stage == "metadata":
        _check(
            recipe.keys() == _IDENTITY | {"settings"} and recipe["format"] == "rotquant-recipe-v1",
            "expected a metadata recipe",
        )
        settings = recipe["settings"]
        _check(
            settings.keys() == _SETTINGS.keys()
            and all(type(settings[k]) is t for k, t in _SETTINGS.items())
            and 0 < settings["context_length"] <= row["context"]
            and 0 < settings["teacher_top_k"]
            and 0 < settings["max_ppl_increase"] <= 1,
            "unexpected metadata settings",
        )
        sizes = row["tensor_bytes"]
        _check(
            _bits(settings["bits"])
            and sizes.keys() == set(map(str, settings["bits"]))
            and all(type(n) is int and n > 0 for n in sizes.values()),
            "invalid tensor sizes",
        )
        _check(
            type(row["cache_known"]) is bool
            and type(row["projections"]) is int
            and row["projections"] > 0
            and type(row["coverage"]) in (int, float)
            and 0 < row["coverage"] <= 1,
            "invalid projection coverage",
        )
        return
    extra = "blocker" if stage == "blocked" else "baselines"
    if stage == "blocked":
        _check(isinstance(recipe[extra], str) and recipe[extra].strip(), "missing blocker")
    else:
        paths = recipe[extra]
        _check(
            isinstance(paths, list)
            and paths
            and all(re.fullmatch(r"recipes/[\w.-]+\.json", path) for path in paths),
            "invalid baseline recipes",
        )
    _check(
        recipe["format"] == "rotquant-design-v1"
        and recipe.keys() == _IDENTITY | {"scope", "protect", "validate", "expert_bits", extra}
        and _bits(recipe["expert_bits"])
        and recipe["scope"] == row["scope"]
        and recipe["protect"] == row["protect"]
        and recipe["validate"] == row["check"],
        "expected a design-only recipe",
    )


def catalogue():
    entries = json.loads((RECIPES / "model-plans.json").read_bytes(), object_pairs_hook=_object)
    _check(isinstance(entries, list) and entries, "empty or invalid model catalogue")
    models = {}
    for i, entry in enumerate(entries):
        try:
            _validate(entry)
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid plan {i + 1}: {exc}") from exc
        model = entry["recipe"]["model"]
        _check(model not in models, f"duplicate model {model}")
        models[model] = entry
    return models


def _verify(entry, config):
    from rotquant.sdk import run_recipe

    # Isolate the exact bytes checked by SHA. The SDK cannot discover adjacent model files.
    with tempfile.TemporaryDirectory(prefix="rotquant-plan-") as temp:
        root = Path(temp)
        source = root / "source"
        source.mkdir()
        (source / "config.json").write_bytes(config)
        result = run_recipe(
            entry["recipe"],
            model=source,
            offline=True,
            plan_only=True,
            output_root=root / "runs",
            cache_dir=root / "cache",
        )
    _check(result.get("status") == "planned", result.get("reason", "SDK planning failed"))
    plan = result["plan"]
    _check(
        plan["mode"] == "metadata_only"
        and plan["architecture"] in json.loads(config)["architectures"],
        "unexpected SDK planning mode or architecture",
    )
    observed = {
        "projections": plan["projection_count"],
        "coverage": round(plan["projection_fraction"], 5),
        "cache_known": plan["runtime"]["capacity_known"],
        "tensor_bytes": {k: v["tensor_bytes"] for k, v in plan["per_bit"].items()},
    }
    for field, value in observed.items():
        _check(value == entry[field], f"SDK {field} differs from the pinned plan")


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", help="offline catalogue ID, or a public Hugging Face URL")
    source.add_argument("--url", help="public model URL or Hub ID to inspect online")
    source.add_argument("--url-stdin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help="check the SHA256 of a local config.json")
    parser.add_argument("--verify", action="store_true", help="repeat offline metadata planning")
    parser.add_argument("--output", type=Path, help="new directory for plan.json and recipe.json")
    args = parser.parse_args(argv)
    try:
        models = catalogue()
        url = args.url
        if args.url_stdin:
            raw = sys.stdin.buffer.read(8193)
            _check(len(raw) <= 8192, "model URL is too long")
            url = raw.decode("utf-8").strip()
        if args.model and "://" in args.model:
            url = args.model
        if url is not None:
            from scripts.hub_recipe import plan_from_url

            _check(not (args.config or args.verify), "use --config and --verify with an offline ID")
            entry = plan_from_url(url, models)
        elif args.model is None:
            _check(not (args.config or args.verify or args.output), "select a --model first")
            listing = [
                {"model": k, "title": v["title"], "stage": v["stage"]} for k, v in models.items()
            ]
            print(_json(listing), end="")
            return
        else:
            _check(args.model in models, "unknown --model. Use --url for a new model.")
            entry = models[args.model]
        if args.verify:
            _check(entry["stage"] == "metadata", "--verify requires a metadata plan")
            _check(args.config, "--verify requires --config")
        if args.config:
            _check(
                args.config.is_file() and args.config.stat().st_size <= 1 << 20,
                "expected a local config file up to 1 MiB",
            )
            with args.config.open("rb") as stream:
                config = stream.read((1 << 20) + 1)
            _check(
                hashlib.sha256(config).hexdigest() == entry["config_sha256"],
                "config SHA256 mismatch",
            )
            if args.verify:
                _verify(entry, config)
            print(
                "Verified config and SDK estimates" if args.verify else "Verified config SHA256",
                file=sys.stderr,
            )
        if args.output:
            args.output.mkdir(mode=0o700, parents=True)
            for name, obj in (("plan", entry), ("recipe", entry["recipe"])):
                with (args.output / f"{name}.json").open("x", encoding="utf-8") as f:
                    f.write(_json(obj))
        print(_json(entry), end="")
    except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    if "--url-stdin" in sys.argv or any(
        arg.startswith("--url") or "://" in arg for arg in sys.argv[1:]
    ):
        from scripts.hub_recipe import offline_estimator_environment

        offline_estimator_environment()
    main()
