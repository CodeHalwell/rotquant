"""Fit and evaluate a local dense Qwen3.5-family text decoder one block at a time."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from rotquant.auto_eval import make_splits
from rotquant.cli import _bits, _bytes, _fraction
from rotquant.stream_qwen import StreamConfig, export_checkpoint, plan_stream, stream_compress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local Hugging Face safetensors directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--export-v4", type=Path, help="also write a standard RotQuant v4 checkpoint"
    )
    parser.add_argument("--resume", action="store_true")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--data", type=Path, help="text paragraphs or split JSONL, as in rotquant compress"
    )
    source.add_argument("--smoke", action="store_true", help="workflow test only")
    source.add_argument("--plan-only", action="store_true", help="read local config.json only")
    defaults = StreamConfig()
    parser.add_argument("--bits", type=_bits, default=defaults.bits)
    parser.add_argument(
        "--ternary-blocks",
        type=lambda s: tuple(int(x) for x in s.split(",")),
        default=defaults.ternary_blocks,
    )
    parser.add_argument("--target-device", choices=("cpu", "cuda", "mps", "auto"), default="auto")
    parser.add_argument(
        "--dtype", choices=("float16", "float32", "bfloat16"), default=defaults.dtype
    )
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--trials",
        type=int,
        default=defaults.trials,
        help="shortlisted combinations per layer after single-substitution probes",
    )
    parser.add_argument("--calibration-tokens", type=int, default=defaults.calibration_tokens)
    parser.add_argument("--max-tensor-bytes", type=_bytes, help="text tensor budget, e.g. 8GB")
    parser.add_argument("--max-ppl-increase", type=_fraction, default=defaults.max_ppl_increase)
    args = parser.parse_args(argv)
    opts = StreamConfig(**{k: getattr(args, k) for k in vars(defaults)})
    if args.plan_only:
        if args.output or args.export_v4 or args.resume:
            parser.error("--plan-only prints to stdout and does not create or resume a run")
        print(json.dumps(plan_stream(args.source, opts), indent=2))
        return 0
    if not args.output:
        parser.error("--output is required for fitting")
    tokenizer = AutoTokenizer.from_pretrained(
        args.source, local_files_only=True, trust_remote_code=False
    )
    rows = make_splits(
        tokenizer, data=args.data, context_length=args.context_length, seed=args.seed
    )
    report = stream_compress(
        args.source,
        args.output,
        rows,
        settings=opts,
        resume=args.resume,
        smoke=args.smoke,
        tokenizer=tokenizer,
        progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    if args.export_v4:
        report["v4_export"] = export_checkpoint(
            args.output / "model", args.export_v4, tokenizer=tokenizer
        )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed_text_limit"] or args.smoke else 2


if __name__ == "__main__":
    raise SystemExit(main())
