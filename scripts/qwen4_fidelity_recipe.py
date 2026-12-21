"""Run a Qwen4 confirmation recipe locally or transfer pinned stages across hosts."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping
from contextlib import redirect_stdout
from pathlib import Path

import torch

from rotquant.sdk import _object, _path
from scripts import qwen4_fidelity_eval as evaluation

FORMAT = "rotquant-qwen4-fidelity-v1"
_PATHS = {
    "output_root",
    "holdout_ledger",
    "model",
    "cache",
    "inputs",
    "tokenizer",
    "previous",
    "held",
    "prefix",
}
_STAGES = ("all", "prepare", "teacher", "score")


def _load(recipe):
    if isinstance(recipe, Mapping):
        spec, base = dict(recipe), Path.cwd()
    else:
        path = Path(recipe).expanduser().resolve()
        spec, base = json.loads(path.read_bytes(), object_pairs_hook=_object), path.parent
    if not isinstance(spec, dict) or spec.get("format") != FORMAT:
        raise ValueError(f"Expected recipe format {FORMAT!r}")
    modes = {"ggml", "bridge"} & spec.keys()
    fields = _PATHS | modes | {"format", "digest", "limit_bytes"}
    if len(modes) != 1 or spec.keys() - {"prefix_sha256", "stock_shards"} != fields:
        raise ValueError(f"Expected one of ggml or bridge and these fields: {sorted(fields)}")
    if type(spec["limit_bytes"]) is not int or not 0 < spec["limit_bytes"] <= evaluation.ev.LIMIT:
        raise ValueError("Invalid byte limit")
    paths = {name: Path(_path(base, spec[name])) for name in _PATHS | modes}
    if "stock_shards" in spec:
        paths["stock_shards"] = Path(_path(base, spec["stock_shards"]))
    paths["ledger"] = paths.pop("holdout_ledger")
    paths.setdefault("bridge", None)
    paths.setdefault("ggml", None)
    return argparse.Namespace(
        **paths,
        limit_bytes=spec["limit_bytes"],
        digest=spec["digest"],
        prefix_sha256=spec.get("prefix_sha256"),
    )


def run_recipe(recipe, *, stage="all", run_dir=None, pin=None, teacher_sha256=None):
    """Run the three pinned stages. The staged API requires externally supplied digests."""
    if stage not in _STAGES:
        raise ValueError(f"Expected a stage in {_STAGES}")
    args = _load(recipe)
    start = stage in ("all", "prepare")
    if start:
        if pin is not None or teacher_sha256 is not None:
            raise ValueError("Initial stages generate their own pins")
        if stage == "all" and args.bridge:
            raise ValueError("Use staged execution for the Metal bridge")
    elif run_dir is None or not pin or (stage == "score") != (teacher_sha256 is not None):
        raise ValueError(
            "Supply run_dir and pin for staged execution, plus teacher_sha256 for score"
        )
    if (stage in ("all", "teacher") or (stage == "score" and args.ggml)) and (
        not args.cache.is_dir() or not torch.cuda.is_available()
    ):
        raise RuntimeError("This stage requires CUDA and the local Qwen4 cache")
    if run_dir is None:
        args.output_root.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="qwen4-fidelity-", dir=args.output_root))
    else:
        root = Path(run_dir).expanduser().absolute()
        if start:
            root.mkdir(parents=True)
    args.lock = root / "frozen" / "lock.json"
    args.teacher = root / "teacher"
    if start:
        args.output = args.lock.parent
        if args.prefix_sha256 is None:
            args.prefix_sha256 = evaluation.sha(args.prefix)
        pin = evaluation.prepare(args)
    else:
        lock = evaluation._read(args.lock, pin)
        if (
            lock["identity"]["manifest_sha256"] != args.digest
            or lock["limit_bytes"] != args.limit_bytes
        ):
            raise ValueError("Recipe and frozen candidate disagree")
    args.pin = pin
    result = {"run_dir": str(root), "pin": pin}
    if stage == "prepare":
        return result
    if stage != "score":
        args.output = args.teacher
        teacher_sha256 = evaluation.teacher(args)
    args.teacher_sha256 = teacher_sha256
    result["teacher_sha256"] = teacher_sha256
    if stage != "teacher":
        args.output = root / "scored"
        digest = evaluation.score(args)
        report = args.output / "report.json"
        receipt = evaluation._read(report, digest)
        quality = receipt["quality"]
        result.update(report=str(report), report_sha256=digest)
        result["candidate_timing"] = receipt["candidate_timing"]
        result["teacher_timing"] = receipt["original"].get("timing")
        result["artifact_bytes"] = receipt["candidate"]["artifact_bytes"]
        result["controls"] = {
            name: receipt["controls"][name]["status"] for name in ("uncalibrated", "stock")
        }
        for name in (
            "ppl_change_percent",
            "one_sided_upper_95_percent",
            "confirmed_below_2_percent",
            "teacher_topk_tail_kl",
            "top1_agreement",
        ):
            result[name] = quality[name]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--stage", choices=_STAGES, default="all")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--pin", help="SHA-256 supplied by prepare")
    parser.add_argument("--teacher-sha256", help="SHA-256 supplied by teacher")
    args = vars(parser.parse_args(argv))
    with redirect_stdout(sys.stderr):
        result = run_recipe(**args)
    print(json.dumps(result, allow_nan=False))
    return 2 if result.get("confirmed_below_2_percent") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
