"""Command-line interface for reproducible compression runs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path


def _quantity(text, units):
    match = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)([a-zA-Z%]*)", text)
    if not match or match[2].lower() not in units:
        raise argparse.ArgumentTypeError(f"invalid quantity {text!r}")
    return Decimal(match[1]) * units[match[2].lower()]


def _bytes(text):
    amount = _quantity(
        text,
        {
            "": 1,
            "b": 1,
            "kb": 10**3,
            "mb": 10**6,
            "gb": 10**9,
            "kib": 1024,
            "mib": 1024**2,
            "gib": 1024**3,
        },
    )
    if amount != int(amount):
        raise argparse.ArgumentTypeError("size must be a whole number of bytes")
    return int(amount)


def _duration(text):
    return float(_quantity(text, {"": 1, "s": 1, "m": 60, "h": 3600}))


def _fraction(text):
    return float(_quantity(text, {"%": Decimal("0.01"), "": 1}))


def _bits(text):
    return tuple("ternary" if x.strip() == "ternary" else int(x) for x in text.split(","))


def parser():
    from .auto import CompressionConfig

    defaults = CompressionConfig()
    root = argparse.ArgumentParser(prog="rotquant")
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("recipe", help="run a versioned JSON compression recipe")
    sub.add_parser("study", help="run a bounded agent-guided compression study")
    cmd = sub.add_parser(
        "compress",
        help="find the smallest verified packed model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    cmd.add_argument("model", help="Hugging Face ID or local safetensors directory")
    cmd.add_argument("--revision", help="model commit, tag or branch")
    cmd.add_argument("--output", type=Path, help="new run directory (default runs/<timestamp>)")
    cmd.add_argument(
        "--cache-dir", type=Path, help="private reusable cache, default ~/.cache/rotquant"
    )
    source = cmd.add_mutually_exclusive_group()
    source.add_argument(
        "--data", type=Path, help="JSONL or blank-line-separated documents (default WikiText-2)"
    )
    source.add_argument(
        "--smoke", action="store_true", help="exercise the path on built-in data, never promote"
    )
    cmd.add_argument("--holdout-data", type=Path, help="verification file or directory of fresh batches")
    cmd.add_argument("--holdout-ledger", type=Path, help="shared SQLite document history (default inside cache)")
    cmd.add_argument("--regression-only", action="store_true", help="replay known documents without qualification")
    cmd.add_argument("--teacher-top-k", type=int, default=defaults.teacher_top_k)
    cmd.add_argument(
        "--repetition-tokens", type=int,
        help="coding probe cap per prompt (auto 256 on non-smoke contexts >=256, 0 disables)",
    )
    cmd.add_argument("--max-teacher-kl", type=float, help="maximum pooled teacher-to-export KL, nats")
    cmd.add_argument("--min-top1-agreement", type=_fraction, help="minimum top-1 agreement with the teacher")
    cmd.add_argument("--max-cache-kl", type=float, default=defaults.max_cache_kl, help="maximum dense-to-packed cache KL, nats")
    cmd.add_argument("--min-cache-top1", type=_fraction, help="minimum paired cache top-1 agreement")
    cmd.add_argument(
        "--local-files-only", action="store_true", help="use only local model and data"
    )
    cmd.add_argument(
        "--plan-only",
        action="store_true",
        help="estimate storage from metadata without loading weights",
    )
    cmd.add_argument("--objective", choices=["smallest", "quality"], default="smallest")
    cmd.add_argument(
        "--vision-bits",
        type=int,
        choices=[4, 5, 6, 8],
        help="pack Qwen3.5 vision projections in joint mode",
    )
    cmd.add_argument(
        "--prior-checkpoint", help="pinned scalar checkpoint with a W6 tied vocabulary"
    )
    cmd.add_argument("--prior-sha256", help="SHA-256 of the prior rotquant_config.json")
    cmd.add_argument(
        "--target-device", choices=["auto", "cpu", "cuda", "mps"], default=defaults.target_device
    )
    cmd.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default=defaults.dtype)
    cmd.add_argument(
        "--max-ppl-increase",
        type=_fraction,
        default=defaults.max_ppl_increase,
        help="strict relative limit, e.g. 2%% or 0.02",
    )
    cmd.add_argument("--max-bytes", type=_bytes, help="complete output size, e.g. 2.75GB")
    cmd.add_argument("--max-vram", type=_bytes, help="batch-one memory budget, e.g. 14GiB")
    cmd.add_argument(
        "--workspace-bytes",
        type=_bytes,
        default=defaults.workspace_bytes,
        help="headroom reserved within --max-vram",
    )
    cmd.add_argument(
        "--compute-budget",
        type=_duration,
        default=defaults.compute_budget,
        help="cooperative deadline in s, m or h, e.g. 60m",
    )
    cmd.add_argument(
        "--bits",
        type=_bits,
        default=defaults.bits,
        help="comma-separated choices, e.g. ternary,2,3,4",
    )
    cmd.add_argument(
        "--ternary-blocks",
        type=lambda s: tuple(map(int, s.split(","))),
        default=defaults.ternary_blocks,
        help="FWHT block sizes for PTQ1_0, first used for vocabulary",
    )
    cmd.add_argument(
        "--joint",
        action="store_true",
        help="add ternary, entropy QAT, learned rate GPTQ, Huffman pages and cache search. Auto vocabulary prefers W6",
    )
    cmd.add_argument(
        "--entropy-beta",
        type=float,
        default=defaults.entropy_beta,
        help="soft ternary entropy cost during QAT",
    )
    cmd.add_argument(
        "--rate-lambda",
        type=float,
        default=defaults.rate_lambda,
        help="GPTQ assignment cost per estimated bit",
    )
    cmd.add_argument("--method", choices=["rtn", "gptq"], default=defaults.method)
    cmd.add_argument(
        "--refit",
        action="store_true",
        help="also try GPTQ and Hessian scale refit on sensitive projections",
    )
    cmd.add_argument(
        "--vocabulary",
        choices=["auto", "keep", "4", "5", "6", "8", "ternary"],
        default=defaults.vocabulary,
        help="auto uses ternary with ternary projections, otherwise 6 bits for eligible tied weights",
    )
    cmd.add_argument(
        "--kv-cache", choices=["auto", "fp16", "k4v4", "adaptive"], default=defaults.kv_cache
    )
    cmd.add_argument(
        "--prefix-cache-bytes",
        type=_bytes,
        default=defaults.prefix_cache_bytes,
        help="CPU memory for unchanged prefixes, 0 disables",
    )
    cmd.add_argument(
        "--no-history",
        action="store_false",
        dest="history",
        help="ignore and do not write same-family calibration profiles",
    )
    for field, help_text in {
        "rate_steps": "rotation optimisation steps per refined scalar fit",
        "qat_steps": "entropy-aware distillation steps per refined ternary tile",
        "context_length": "target serving context in tokens",
        "eval_length": "maximum long test length (other screens use half)",
        "seed": "seed for sampling and rotations",
        "calibration_tokens": "maximum sampled activation rows per projection",
        "max_trials": "maximum whole-model selection trials",
        "block_trials": "joint precision combinations on one sensitive block (0 disables)",
        "rotation_trials": "FWHT sign choices at sensitive sites including the initial rotation",
        "refine_sites": "maximum projections to refine",
        "group_size": "weight group size",
    }.items():
        cmd.add_argument(
            "--" + field.replace("_", "-"),
            type=int,
            default=getattr(defaults, field),
            help=help_text,
        )
    return root


def main(argv=None):
    from .auto import CompressionConfig, compress

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "study":
        from .study import main as study

        return study(argv[1:])
    if argv and argv[0] == "recipe":
        from .sdk import main as run_recipe

        return run_recipe(argv[1:])
    args = vars(parser().parse_args(argv))
    args.pop("command")
    model = args.pop("model")
    output = args.pop("output") or Path("runs") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    options = {
        k: args.pop(k)
        for k in ("cache_dir", "data", "holdout_data", "holdout_ledger", "regression_only", "local_files_only", "smoke", "plan_only", "revision")
    }
    try:
        report = compress(
            model,
            output_dir=output,
            settings=CompressionConfig(**args),
            progress=lambda s: print(s, flush=True, file=sys.stderr),
            **options,
        )
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        print(f"rotquant failed · {exc}", file=sys.stderr)
        return 1
    summary = {"status": report["status"], "report": str(output / "report.json")}
    for key in ("holdout", "paired_quality", "fidelity", "cache_fidelity", "repetition", "agent"):
        if key in report:
            summary[key] = report[key]
    if "plan" in report:
        summary["plan"] = report["plan"]
    if report["qualified"]:
        summary.update(
            model=str(output / report["artifact"]),
            bytes=report["export"]["artifact_bytes"],
            increases={k: v["increase"] for k, v in report["held_out"].items()},
        )
    if "reason" in report:
        summary["reason"] = report["reason"]
    print(json.dumps(summary, indent=2))
    return 0 if report["status"] in {"passed", "smoke_only", "planned"} else 2
