"""Inspect pinned Clef and Inkling layouts or run paired expert compression on development data."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import torch

from rotquant.adviser import advise
from rotquant.sdk import _object
from rotquant.special_eval import evaluate, image_paths
from rotquant.special_experts import pack_experts, restore_experts, routing_drift
from rotquant.special_sources import CLEF, INKLING, INKLING_BASE, SOURCES, digest, inspect_source


def _recipe(recipe, bits):
    value = (
        dict(recipe)
        if isinstance(recipe, Mapping)
        else json.loads(Path(recipe).read_bytes(), object_pairs_hook=_object)
    )
    if not isinstance(value, dict) or not isinstance(value.get("model"), str):
        raise TypeError("Expected a specialist model recipe")
    keys = {"format", "model", "revision", "bits", "maximum_input_tokens"}
    if value.get("model") in (INKLING, INKLING_BASE):
        keys.update(("core_bits", "max_new_tokens"))
    if (
        value.keys() != keys
        or value.get("format") != "rotquant-special-v1"
        or value["model"] not in SOURCES
    ):
        raise ValueError("Expected a supported rotquant-special-v1 recipe")
    if bits is not None:
        value["bits"] = bits
        if "core_bits" in value:
            value["core_bits"] = bits
    for key in ("bits", "core_bits", "maximum_input_tokens", "max_new_tokens"):
        if key in value and (
            type(value[key]) is not int
            or not 1 <= value[key] <= (8 if key.endswith("bits") else 1048576)
        ):
            raise ValueError(f"Invalid {key}")
    return value


def _inkling_base_plan(layout, recipe):
    """Size the planned expert codes once per physical layer, even for repeated layers."""
    count = layout["unique_layers"]
    repeated = layout["core_end"] - layout["core_start"]
    per_layer = layout["expert_parameters"] // count
    bits = repeated * recipe["core_bits"] + (count - repeated) * recipe["bits"]
    codes = per_layer * bits // 8
    # Both input widths in this pinned layout are multiples of the 128-value group.
    scales = layout["expert_parameters"] // 128
    protected = layout["source_tensor_bytes"] - layout["expert_source_bytes"]
    return {
        "inspection_only": True,
        "expert_code_bytes": codes,
        "expert_scale_code_bytes": scales,
        "protected_tensor_bytes": protected,
        "tensor_lower_bound_bytes": protected + codes + scales,
        "excludes": ["rotation signs", "secondary scales", "codebooks", "headers", "side files"],
        "next_step": "Validate raw completion scoring against the base checkpoint.",
    }


def _records(path):
    manifest = path.parent / "manifest.json"
    if manifest.exists():
        from rotquant.eval import suite

        spec = json.loads(manifest.read_bytes())
        if (
            spec.get("format") != "rotquant-task-suite-v1"
            or spec.get("role") != "selection"
            or path.name != "prompts.jsonl"
            or digest(path) != spec["files"][path.name]
        ):
            raise ValueError("Only unmodified selection prompts can feed experiments")
        _, rows = suite._load(path.parent, digest(manifest), labels=False)
    else:
        rows = [
            json.loads(line, object_pairs_hook=_object)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
    if (
        not rows
        or any(
            not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]
            for row in rows
        )
        or len({row["id"] for row in rows}) != len(rows)
        or any(
            "prompt" not in row
            or row.keys() - {"id", "task", "prompt", "images", "options", "question"}
            for row in rows
        )
    ):
        raise ValueError("Supply distinct label-free development prompts")
    return rows


def _input_digest(path, rows):
    files = [digest(path)]
    if (manifest := path.parent / "manifest.json").exists():
        files.append(digest(manifest))
    for row in rows:
        files.extend(digest(image) for image in image_paths(path.parent, row.get("images", [])))
    return hashlib.sha256("".join(files).encode()).hexdigest()


def _load(model, root, device):
    import transformers as hf

    if model == CLEF:
        # verify_source checks every .py against the pinned snapshot before loading.
        spec = importlib.util.spec_from_file_location(
            "_rotquant_clef2_release", root / "joint_schema_model.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            del sys.modules[spec.name]
        backbone, processor = module.load_release_model(
            root, device=device, offload_ngram_to_cpu=device == "cuda", local_files_only=True
        )
        return (backbone, processor, module), backbone.language_model.model.language_model.layers

    config = hf.AutoConfig.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    # The original modelopt tag does not describe the four MXFP8 layers.
    # Transformers' Inkling2LoopDequantizeExperts handles both formats and
    # interleaves the original gate/up rows during conversion.
    del config.quantization_config
    backbone, info = hf.Inkling2LoopForConditionalGeneration.from_pretrained(
        root,
        config=config,
        device_map={"": device},
        dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        use_kernels=False,
        output_loading_info=True,
    )
    if any(
        info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise RuntimeError(f"Incomplete Inkling conversion: {info}")
    processor = hf.AutoProcessor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    return (backbone.eval(), processor, None), backbone.model.language_model.layers


def _write_predictions(path, values):
    with path.open("x") as f:
        for row in values:
            print(json.dumps(row, allow_nan=False), file=f)


@torch.inference_mode()
def _experiment(runtime, layers, report, rows, prompts, destination, seed, adviser):
    layout, recipe = report["layout"], report["recipe"]
    ref = evaluate(runtime, layers, recipe, layout, rows, prompts.parent)
    _write_predictions(destination / "teacher.jsonl", ref["predictions"])
    overlay = destination / "experts"
    report["overlay"] = pack_experts(layers, layout, recipe, overlay, seed)
    restore_experts(layers, layout, recipe, overlay, report["overlay"]["manifest_sha256"])
    student = evaluate(runtime, layers, recipe, layout, rows, prompts.parent, ref)
    if _input_digest(prompts, rows) != report["inputs_sha256"]:
        raise ValueError("Development inputs changed during evaluation")
    _write_predictions(destination / "candidate.jsonl", student["predictions"])
    report.update(
        status="development_only",
        quality=student["quality"],
        routing=routing_drift(ref["traces"], student["traces"], layout),
    )
    report["agent"] = adviser(
        {
            "architecture": "clef-2" if recipe["model"] == CLEF else "inkling-2-mini",
            "status": report["status"],
            "bytes": report["overlay"]["estimated_payload_bytes"],
            "bits": sorted({recipe["bits"], recipe.get("core_bits", recipe["bits"])}),
            "development": {k: report["quality"].get(k) for k in ("decision_kl", "top1_agreement")}
            | {"increase": report["quality"].get("ppl_increase")},
        }
    )
    if not isinstance(report["agent"], dict) or report["agent"].get("action") not in {
        "inspect",
        "shrink",
        "recover",
        "refine",
    }:
        raise ValueError("Unknown specialist experiment action")


def _proposal(recipe, seed, advice):
    """An adviser may suggest widths or another random rotation, never new inputs or commands."""
    action = advice["action"]
    if action == "inspect":
        return None
    if action == "refine":
        return recipe, seed + 1
    widths = advice.get("bits")
    if (
        not isinstance(widths, list)
        or not widths
        or any(type(b) is not int or not 1 <= b <= 8 for b in widths)
    ):
        raise ValueError("Adviser must propose 1 to 8 bit integer widths")
    mixed = "core_bits" in recipe
    if action == "recover":
        width = max(widths)
        if mixed and len(set(widths)) > 1:
            return {**recipe, "core_bits": width, "bits": sorted(set(widths))[-2]}, seed
    else:
        width = min(widths)
        if mixed and len(set(widths)) > 1:
            return {**recipe, "core_bits": sorted(set(widths))[1], "bits": width}, seed
    return _recipe(recipe, width), seed


def _frontier(trials):
    """Keep measured non-dominated byte and quality pairs."""
    best = float("inf")
    frontier = []
    for trial in sorted(trials, key=lambda t: (t["estimated_payload_bytes"], t["loss"])):
        if trial["loss"] < best:
            frontier.append(trial["run"])
            best = trial["loss"]
    return frontier


def _study(recipe, root, destination, prompts, device, seed, rounds, adviser):
    metric = "decision_kl" if recipe["model"] == CLEF else "ppl_increase"
    records = []
    summary = {
        "format": "rotquant-special-study-v1",
        "model": recipe["model"],
        "qualified": False,
        "status": "running",
        "metric": metric,
        "trials": records,
    }
    path = Path(prompts).resolve()
    seen = set()
    try:
        benchmark = summary["inputs_sha256"] = _input_digest(path, _records(path))
        for i in range(rounds):
            proposal = recipe["bits"], recipe.get("core_bits"), seed
            if proposal in seen:
                summary["stop"] = "duplicate"
                break
            seen.add(proposal)
            if _input_digest(path, _records(path)) != benchmark:
                raise ValueError("Study development prompts changed")
            name = f"trial-{i:03d}"
            # Reload the original source each round. Chaining lossy overlays would
            # confound the effect of a width or rotation change.
            result = run_recipe(
                recipe,
                source=root,
                output=destination / name,
                stage="experiment",
                prompts=path,
                device=device,
                seed=seed,
                adviser=adviser,
            )
            records.append(
                {
                    "run": name,
                    "loss": result["quality"][metric],
                    "estimated_payload_bytes": result["overlay"]["estimated_payload_bytes"],
                    "recipe": recipe,
                    "seed": seed,
                    "agent": result["agent"],
                }
            )
            summary["frontier"] = _frontier(records)
            next_trial = _proposal(recipe, seed, result["agent"])
            if next_trial is None:
                summary["stop"] = "inspect"
                break
            recipe, seed = next_trial
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        else:
            summary["stop"] = "round_budget"
        summary["status"] = "development_only"
        return summary
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (destination / "report.json").write_text(
            json.dumps(summary, allow_nan=False, indent=2) + "\n"
        )


def run_recipe(
    recipe,
    *,
    source,
    output,
    stage="inspect",
    prompts=None,
    device="cuda",
    bits=None,
    seed=0,
    rounds=1,
    adviser=advise,
):
    """A local reference path. A packed overlay still requires the original source."""
    if stage not in {"inspect", "experiment"} or (stage == "experiment") != (prompts is not None):
        raise ValueError("Only experiment requires development --prompts")
    if type(seed) is not int or device not in ("cuda", "cpu"):
        raise ValueError("Invalid seed or device")
    if type(rounds) is not int or not 1 <= rounds <= 16 or (stage == "inspect" and rounds != 1):
        raise ValueError("Expected one inspection or 1 to 16 experiment rounds")
    recipe = _recipe(recipe, bits)
    if recipe["model"] == INKLING_BASE and stage != "inspect":
        raise ValueError(
            "Inkling Base supports inspection only. Experiments need raw completion scoring."
        )
    root, destination = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if destination.is_relative_to(root):
        raise ValueError("Keep outputs outside the original source")
    destination.mkdir(parents=True, mode=0o700)
    if rounds > 1:
        return _study(recipe, root, destination, prompts, device, seed, rounds, adviser)
    report = {
        "format": "rotquant-special-result-v1",
        "model": recipe["model"],
        "revision": recipe["revision"],
        "recipe": recipe,
        "stage": stage,
        "seed": seed,
        "status": "running",
        "qualified": False,
    }
    start = time.monotonic()
    try:
        if stage == "experiment":
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            prompts = Path(prompts).resolve()
            rows = _records(prompts)
            report.update(
                prompts_sha256=digest(prompts),
                inputs_sha256=_input_digest(prompts, rows),
                examples=len(rows),
            )
        report["layout"] = inspect_source(recipe, root, verify=stage == "experiment")
        if stage == "inspect":
            if recipe["model"] == INKLING_BASE:
                report["plan"] = _inkling_base_plan(report["layout"], recipe)
            report["status"] = "metadata_only"
            return report
        import transformers

        report["runtime"] = {
            "device": device,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "replay": "dense_dequantized",
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        }
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        runtime, layers = _load(recipe["model"], root, device)
        _experiment(runtime, layers, report, rows, prompts, destination, seed, adviser)
        if device == "cuda":
            report["runtime"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        return report
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - start
        (destination / "report.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("inspect", "experiment"), default="inspect")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--bits",
        type=int,
        choices=range(1, 9),
        help="Override all expert widths, including core layers",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rounds", type=int, default=1, help="Finite development trials with immutable inputs"
    )
    print(json.dumps(run_recipe(**vars(parser.parse_args(argv))), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
