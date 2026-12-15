"""Compare saved 128-token server runs or paired development scores for the 14.998 GB hybrid.

Benchmark responses establish token parity and speed. Only the scoring receipts
identify the checkpoint and runtime by digest. No model is executed here.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from scripts.qwen35_half_speed import PROMPT_SHA

# The UTF-8 prompt echoed by llama-server for the pinned calibration IDs.
PROMPT_TEXT = "10c45228226ab150b5bc8550153107df5d0a0b93609e9b25c27b91c5bcbf80ee"
PACKAGE = "19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb"
BACKBONE = "3d4bfebeeebd05042c999515bab3818efea0924640de0cda705955e52c08f2cc"
GOAL = 40.0
VOCAB = 248_320
CACHED_ROWS = 64


def _timing(row, n):
    # llama-server samples token one at the end of prefill.
    if (row["cache_n"], row["prompt_n"], row["predicted_n"]) != (0, 128, n):
        raise ValueError("Partial or cached round")
    for key, count in (("prompt", 128), ("predicted", n - 1)):
        ms = row[key + "_ms"]
        if not (
            math.isfinite(ms)
            and ms > 0
            and math.isclose(row[key + "_per_second"], count * 1000 / ms)
            and math.isclose(row[key + "_per_token_ms"], ms / count)
        ):
            raise ValueError("Inconsistent server timing")
    wall = row["wall_seconds"]
    if not math.isfinite(wall) or wall * 1000 < row["prompt_ms"] + row["predicted_ms"]:
        raise ValueError("Inconsistent request duration")


def _bench(folder):
    raw = (folder / "summary.json").read_bytes()
    summary = json.loads(raw)
    rows, settings, alias = summary["rounds"], summary["settings"], summary["alias"]
    n = settings["n_predict"]
    if not (
        rows
        and alias.strip()
        and summary["prompt_sha256"] == PROMPT_SHA
        and type(n) is int
        and n in (32, 128)
        and settings
        == {
            "temperature": 0,
            "cache_prompt": False,
            "n_predict": n,
            "ignore_eos": True,
            "seed": 0,
            "return_tokens": True,
        }
    ):
        raise ValueError("Unexpected benchmark settings")
    files = [folder / f"round{i}.json" for i in range(len(rows) + 1)]
    if set(files) != set(folder.glob("round*.json")):
        raise ValueError("Missing or extra benchmark rounds")
    outputs = []
    for i, path in enumerate(files):
        result = json.loads(path.read_bytes())
        tokens, timing = result["tokens"], result["timings"]
        if (
            result["model"] != alias
            or hashlib.sha256(result["prompt"].encode()).hexdigest() != PROMPT_TEXT
            or result["truncated"]
            or result["stop_type"] != "limit"
            or (result["tokens_evaluated"], result["tokens_predicted"]) != (128, n)
            or any(
                result["generation_settings"][k] != settings[k]
                for k in ("seed", "temperature", "ignore_eos", "n_predict")
            )
            or len(tokens) != n
            or any(type(t) is not int or not 0 <= t < 248320 for t in tokens)
            or (i and timing != rows[i - 1])
        ):
            raise ValueError(f"Invalid or mismatched round {i}")
        _timing(timing, n)
        outputs.append(tokens)
    metrics = {
        "median_pp": median(t["prompt_per_second"] for t in rows),
        "median_tg": median(t["predicted_per_second"] for t in rows),
        "median_e2e": median(n / t["wall_seconds"] for t in rows),
    }
    if any(summary[k] != v for k, v in metrics.items()):
        raise ValueError("Reported median disagrees with timed rounds")
    return (
        alias,
        outputs,
        {**metrics, "timed_rounds": len(rows), "summary_sha256": hashlib.sha256(raw).hexdigest()},
    )


def bench(baseline, candidate):
    alias, old, before = _bench(baseline)
    name, new, after = _bench(candidate)
    if alias != name or len(old[0]) != len(new[0]):
        raise ValueError("Different alias or generation length")
    if any(tokens != old[0] for tokens in old):
        raise ValueError("Inconsistent greedy baseline")
    mismatches = [i for i, tokens in enumerate(new) if tokens != old[0]]
    return {
        "alias": alias,
        "prompt_sha256": PROMPT_SHA,
        "n_predict": len(old[0]),
        "baseline": before,
        "candidate": after,
        "decode_speedup": after["median_tg"] / before["median_tg"],
        "mismatched_rounds_including_warmup": mismatches,
        "tokens_identical": not mismatches,
        "target_decode_tokens_per_second": GOAL,
        "met_target_with_identical_tokens": after["median_tg"] >= GOAL and not mismatches,
    }


def dev(baseline, candidate, records):
    from scripts import qwen4_recovery_eval as ev

    ids = ev._inputs(records, "dev")

    def read(path):
        pin = (path / "manifest.sha256").read_text().strip()
        losses, receipt = ev._read(path, "dev", "candidate", ids, pin)
        if (
            receipt["kind"],
            receipt["manifest_sha256"],
            receipt["body_sha256"],
            receipt["artifact_bytes"],
        ) != ("hybrid", PACKAGE, BACKBONE, 14_998_010_288):
            raise ValueError("Expected the frozen 14.998 GB hybrid")
        return losses, receipt

    a, left = read(baseline)
    b, right = read(candidate)
    paired = ev.metrics._paired(a, b)
    absolute = (b.double() - a.double()).abs()
    return {
        "manifest_sha256": PACKAGE,
        "records_sha256": left["records_sha256"],
        "baseline_receipt": left["receipt_sha256"],
        "candidate_receipt": right["receipt_sha256"],
        "documents": len(a),
        "targets": a.numel(),
        "baseline_ppl": left["ppl"],
        "candidate_ppl": right["ppl"],
        "delta_nll": paired["delta_nll"],
        "ppl_change_percent": paired["ppl_change_percent"],
        "paired_bootstrap": paired["paired_bootstrap"],
        "mean_abs_token_nll_delta": absolute.mean().item(),
        "max_abs_token_nll_delta": absolute.max().item(),
        "nll_bit_exact": a.numpy().tobytes() == b.numpy().tobytes(),
    }


def cached(baseline, candidate):
    """Compare raw --cached outputs from two scorers on the same input rows."""
    import numpy as np

    size = baseline.stat().st_size
    stride = VOCAB * CACHED_ROWS * 4
    if not size or size % stride or candidate.stat().st_size != size:
        raise ValueError("Expected equal numbers of complete FP32 cached documents")
    left, right = hashlib.sha256(), hashlib.sha256()
    changes = bits = 0
    peak = 0.0
    with baseline.open("rb") as a, candidate.open("rb") as b:
        for _ in range(size // stride * CACHED_ROWS):
            x, y = a.read(VOCAB * 4), b.read(VOCAB * 4)
            left.update(x)
            right.update(y)
            p, q = np.frombuffer(x, dtype="<f4"), np.frombuffer(y, dtype="<f4")
            if not (np.isfinite(p).all() and np.isfinite(q).all()):
                raise ValueError("Non-finite cached logits")
            if x != y:
                bits += int(np.count_nonzero(p.view("<u4") != q.view("<u4")))
                changes += int(p.argmax() != q.argmax())
                peak = max(peak, float(np.max(np.abs(p.astype(np.float64) - q))))
    return {
        "documents": size // stride,
        "positions": size // (4 * VOCAB),
        "logits": size // 4,
        "baseline_sha256": left.hexdigest(),
        "candidate_sha256": right.hexdigest(),
        "bit_exact": bits == 0,
        "differing_logits": bits,
        "greedy_changes": changes,
        "max_abs_delta": peak,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    for action in (bench, dev, cached):
        parser = modes.add_parser(action.__name__)
        parser.set_defaults(action=action)
        for name in ("baseline", "candidate", "output"):
            parser.add_argument("--" + name, type=Path, required=name != "output")
        if action == dev:
            parser.add_argument("--records", type=Path, required=True)
    args = vars(cli.parse_args())
    output, compare = args.pop("output"), args.pop("action")
    result = json.dumps(compare(**args), indent=2, allow_nan=False)
    if output:
        with output.open("x") as stream:
            stream.write(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
