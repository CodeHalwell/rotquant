"""Reproduce the seed-zero full Qwen3.5-4B C4 experiment from frozen local inputs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from rotquant.auto import CompressionConfig, compress
from rotquant.checkpoint import _sha256

REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"
SOURCE = "93346cc555c1aa4bed5e69c48a0a02f99656371da108c98f191ba2788a558784"
DATA = "c65a8d626c12b28dfac9116976effdc4e37b9b01ca64288690acd99e21751f2d"
PRIOR = "2f8ab4b674e5a30326525b7244715f937262a66e6a80fdbfacecfbe0c3da5623"


def frozen_inputs(model, data):
    if _sha256(data) != DATA or _sha256(model / "model.safetensors") != SOURCE:
        raise ValueError("expected the frozen seed-zero C4 data and original FP16 model")
    record = json.loads(data.read_bytes())
    if record["model_revision"] != REVISION:
        raise ValueError("wrong tokenizer revision")
    seen = set()
    result = {}
    for split in ("calibration", "selection", "test", "long_test"):
        items = record["documents"][split]
        ids = {row["source_row"] for row in items}
        if len(ids) != len(items) or ids & seen:
            raise ValueError("overlapping C4 documents")
        seen.update(ids)
        result[split] = [torch.tensor([row["input_ids"]]) for row in items]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "prior", "output", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=2_750_000_000,
        help="Complete checkpoint cap in decimal bytes, including tokenizer",
    )
    parser.add_argument("--holdout-data", type=Path, help="New test and long_test documents")
    parser.add_argument("--holdout-ledger", type=Path)
    parser.add_argument("--vision-bits", type=int, default=6)
    parser.add_argument("--kv-cache", default="fp16")
    parser.add_argument(
        "--vision-w3-mlps",
        type=int,
        default=0,
        help="Fit this many W4 vision MLP projections at W3 by extra weight error",
    )
    parser.add_argument(
        "--reuse-text",
        metavar="SELECTION_LOCK",
        help="Reuse the text projection keys from a prior selection-lock.json",
    )
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, True)
    settings = CompressionConfig(
        joint=True,
        target_device="cuda",
        objective="quality",
        max_bytes=args.max_bytes,
        max_ppl_increase=0.02,
        bits=("ternary", 4, 5),
        ternary_blocks=(128,),
        vocabulary="6",
        prior_checkpoint=str(args.prior),
        prior_sha256=PRIOR,
        vision_bits=args.vision_bits,
        kv_cache=args.kv_cache,
        context_length=32768,
        eval_length=2048,
        calibration_tokens=128,
        rotation_trials=1,
        refine_sites=4,
        block_trials=12,
        max_trials=1 if args.reuse_text else 6,
        vision_w3_mlps=args.vision_w3_mlps,
        reuse_text=args.reuse_text,
        history=False,
        compute_budget=7200,
    )
    report = compress(
        args.model,
        data=frozen_inputs(args.model, args.data),
        holdout_data=args.holdout_data,
        holdout_ledger=args.holdout_ledger,
        regression_only=args.holdout_data is None,
        revision=REVISION,
        settings=settings,
        local_files_only=True,
        keep_rejected=True,
        output_dir=args.output,
        cache_dir=args.cache,
        progress=lambda msg: print(time.strftime("%T"), msg, flush=True),
    )
    print(report["status"], report.get("reason", ""), report.get("rejected"))
    return 0 if report["qualified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
