"""Replay native development responses and apply the same repetition gate as the SDK.

The report contains measurements and digests only. No model server or GPU is
required for scoring. Never execute generated programs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from tokenizers import Tokenizer

from rotquant.auto_repetition import score_rows
from scripts import qwen4_chat_bench as bench
from scripts import qwen4_repetition as run
from scripts.qwen4_ten_frequency import TOKENIZER_SHA

SEEDS = ("extended", "seed17", "seed42")
DRY = ("dry", "dry17", "dry42")
PRIMARY = ("gateway", "csv", "retry", *SEEDS)


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _checked(condition, reason):
    if not condition:
        raise ValueError(reason)


def replay(folder, tokenizer, *, diagnostic=False):
    rows = {}
    for label, prompt, seed, limit, options in run.cases():
        if diagnostic and label not in SEEDS:
            continue
        body = run.request(prompt, seed, limit, options)
        answer, observed = run.existing(folder, label, body)
        _checked(observed["cache_n"] == 0, "Expected an uncached coding request")
        _checked(
            0 < observed["n"] <= limit and (observed["finish"] == "stop" or observed["n"] == limit),
            "Unexpected completion length",
        )
        recorded = json.loads((folder / f"{label}.metrics.json").read_bytes())
        for key in ("request_sha256", "response_sha256", "finish", "n", "prompt_n", "cache_n"):
            _checked(observed[key] == recorded[key], f"Unmatched {label} {key}")
        channels = {}
        for key in ("content", "reasoning_content"):
            tokens = tokenizer.encode(answer[key], add_special_tokens=False).ids
            channels[key] = run.analyse(tokens)
            _checked(channels[key] == recorded[key], f"Token replay differs for {label} {key}")
        content = channels["content"]
        thoughts = channels["reasoning_content"]
        rows[label] = {
            "id": label,
            "seed": seed,
            "prompt": prompt,
            "cap": limit,
            "completed": bench.completed(observed) and bool(answer["content"].strip()),
            "generated_tokens": observed["n"],
            "valid": bool(answer["content"].strip()),
            "prompt_tokens": observed["prompt_n"],
            "request_sha256": observed["request_sha256"],
            "output_sha256": observed["response_sha256"],
            "visible_tokens": content["tokens"],
            "repetition": content["loop"],
            "repeated_block": content["copy"],
            "thinking_tokens": thoughts["tokens"],
            "thinking_loop": thoughts["loop"],
        }
    return rows


def prefix_metrics(folder):
    rows = []
    for count in range(3):
        for dry in (False, True):
            label = f"prefix{count}" + ("-dry" if dry else "")
            data = (folder / f"{label}.request.json").read_bytes()
            body = json.loads(data)
            raw = (folder / f"{label}.json").read_bytes()
            sample = json.loads(raw)
            settings = sample["generation_settings"]
            _checked(
                body["prompt"].endswith(run.PREAMBLE + count * run.CYCLE),
                "Unexpected import prefix",
            )
            _checked(
                body["cache_prompt"] is False
                and sample["truncated"] is False
                and sample["stop"] is True,
                "Incomplete prefix run",
            )
            _checked(
                body["seed"] == settings["seed"] == 1
                and body["n_predict"] == settings["n_predict"] == 160
                and settings["post_sampling_probs"] is True
                and settings["top_k"] <= 0,
                "Unexpected prefix sampler",
            )
            for key in ("temperature", "top_p", "min_p", "repeat_penalty", "presence_penalty"):
                _checked(math.isclose(body[key], settings[key], rel_tol=1e-6), "Sampler mismatch")
            for key, v in (run.DRY if dry else {"dry_multiplier": 0.0}).items():
                _checked(
                    math.isclose(settings[key], v, rel_tol=1e-6), "Wrong repetition protection"
                )
            ids = sample["tokens"]
            probabilities = sample["completion_probabilities"]
            _checked(
                (len(ids) == 160 or (0 < len(ids) < 160 and sample["stop_type"] == "eos"))
                and len(ids) == len(probabilities)
                and sample["tokens_predicted"] == len(ids),
                "Unexpected prefix coverage",
            )
            _checked(ids == [t["id"] for t in probabilities], "Altered generated token IDs")
            tail = [item["prob"] for item in probabilities[-40:]]
            _checked(all(0 <= p <= 1 for p in tail), "Invalid token probability")
            rows.append(
                {
                    "id": label,
                    "request_sha256": _hash(data),
                    "output_sha256": _hash(raw),
                    "finish": sample["stop_type"],
                    "tail_tokens": len(tail),
                    "tail_singleton_tokens": sum(
                        len(item["top_probs"]) == 1 and item["prob"] == 1.0
                        for item in probabilities[-40:]
                    ),
                    "tail_mean_sampled_probability": sum(tail) / len(tail),
                    **run.analyse(ids),
                }
            )
    return rows


def paired(rows, reference, labels):
    selected = [rows[label] for label in labels]
    original = [reference[label] for label in labels]
    for left, right in zip(selected, original, strict=True):
        for key in ("request_sha256", "prompt_tokens"):
            _checked(left[key] == right[key], f"Unmatched {key}")
    return score_rows(selected, score_rows(original))


def compare(root, tokenizer_path, *, reference, candidates, diagnostics=()):
    names = [reference, *candidates, *diagnostics]
    _checked(
        len(names) == len(set(names))
        and all(Path(n).name == n and n not in ("", ".", "..") for n in names),
        "Distinct run names required",
    )
    _checked(_hash(tokenizer_path.read_bytes()) == TOKENIZER_SHA, "Qwen4 tokenizer digest mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    base = replay(root / reference, tokenizer)
    result = {
        "protocol": "qwen4-coding-v1",
        "split": "development",
        "reference": reference,
        "tokenizer_sha256": TOKENIZER_SHA,
        "models": {},
    }
    pins = None
    for name in names:
        diagnostic = name in diagnostics
        rows = base if name == reference else replay(root / name, tokenizer, diagnostic=diagnostic)
        prefixes = prefix_metrics(root / (name + "-prefix"))
        hashes = [p["request_sha256"] for p in prefixes]
        if pins is None:
            pins = hashes
        _checked(hashes == pins, "Mismatched prefix requests")
        model = {"prefix": prefixes, "stress": paired(rows, base, SEEDS)}
        if not diagnostic:
            model.update(
                primary=paired(rows, base, PRIMARY),
                protected=paired(rows, base, DRY),
                controls=[rows[k] for k in ("imports", "penalty", "no_thinking")],
            )
        result["models"][name] = model
    # Sampler mitigations and artificial prefixes are diagnostics. Neither
    # can rescue a failing unprotected candidate or disqualify a passing one.
    result["failed_candidates"] = [
        name for name in candidates if not result["models"][name]["primary"]["passed"]
    ]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--reference", required=True)
    p.add_argument("--candidates", required=True, nargs="+")
    p.add_argument("--diagnostics", nargs="*", default=[])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--require-pass",
        action="store_true",
        help="Reject a coding regression after saving the report.",
    )
    args = p.parse_args()
    report = compare(
        args.root,
        args.tokenizer,
        reference=args.reference,
        candidates=args.candidates,
        diagnostics=args.diagnostics,
    )
    run.save(args.output, report)
    if args.require_pass and report["failed_candidates"]:
        raise SystemExit(
            "Coding repetition gate failed for " + ", ".join(report["failed_candidates"])
        )
