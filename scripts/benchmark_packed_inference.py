"""Batch-one 4B prefill and decode, matching prompts, packed weights and cache policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
import transformers

from rotquant import packed_inference
from rotquant.kv_adaptive import AdaptiveKVConfig
from rotquant.kv_runtime import cache_precision, cache_storage_bytes
from rotquant.linear import QuantLinear
from rotquant.vocabulary import PackedEmbedding, PackedOutputHead
from scripts.native_hashing import digest
from scripts.qwen35_inference_model import prepare
from scripts.replay_qwen35_fp16 import CASE_HASH
from scripts.w4_research_worker import parity_row

ARMS = {"portable": (False, False), "scalar": (True, False), "both": (True, True)}
CACHE = AdaptiveKVConfig(target_bits=3.0, group_size=64, sink_tokens=4, recent_window=32)


def _write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _check_counts(session, arms, n_linear, n_attention, decode, backend):
    if arms[0]:
        s = session.scalar
        calls = decode + 1
        if (
            s["linear"] != calls * n_linear
            or s["head"] != calls
            or s[backend] != calls * (n_linear + 1)
            or s["fallback"]
        ):
            raise RuntimeError(f"incomplete projection dispatch: {s}")
    if arms[1] and (session.kv[backend] != n_attention * decode or session.kv["fallback"]):
        raise RuntimeError(f"incomplete KV dispatch: {session.kv}")


@contextmanager
def projection_profile(model):
    """Diagnostic forward hooks. Never install these during throughput measurements."""
    events = []
    handles = []
    stage = ["prefill"]

    def record(label):
        def start(module, inputs):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append((stage[0], label, event, torch.cuda.Event(enable_timing=True)))

        return start

    def finish(module, inputs, output):
        events[-1][-1].record()

    try:
        for module in model.modules():
            if isinstance(module, QuantLinear):
                label = f"W{module.qweight.packed.bits}"
            elif isinstance(module, PackedOutputHead):
                label = "head"
            elif isinstance(module, PackedEmbedding):
                label = "embeddings"
            else:
                continue
            handles.append(module.register_forward_pre_hook(record(label)))
            handles.append(module.register_forward_hook(finish))
        yield stage, events
    finally:
        for h in handles:
            h.remove()


def _request(model, tokens, decode, arm, backend, *, profile=None, greedy=False, replay=False):
    device = tokens.device
    prompt = tokens[:, :-decode]
    suffix = tokens[:, -decode:].split(1, dim=1)
    scalar, attention = ARMS[arm]
    with packed_inference(
        model,
        kv_config=CACHE,
        backend=backend,
        scalar=scalar,
        attention=attention,
        strict=True,
        replay=scalar and replay,
    ) as session:
        kwargs = session.model_kwargs(model)

        def step(x):
            return model(input_ids=x, logits_to_keep=1, use_cache=True, **kwargs).logits[0, -1]

        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        rows = [step(prompt)]
        _sync(device)
        prefilled = time.perf_counter()
        if profile is not None:
            profile[0] = "decode"
        for token in suffix:
            if greedy:
                token = rows[-1].argmax().reshape(1, 1)
            rows.append(step(token))
        _sync(device)
        end = time.perf_counter()
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        if int(session.cache.get_seq_length()) != tokens.shape[1]:
            raise RuntimeError("cache missed tokens")
        count = sum(isinstance(m, QuantLinear) for m in model.modules())
        full = sum(t == "full_attention" for t in model.config.layer_types)
        _check_counts(session, ARMS[arm], count, full, decode, backend)
        data = {
            "prefill_seconds": prefilled - start,
            "decode_seconds": end - prefilled,
            "peak_allocated_bytes": peak,
            "scalar": dict(session.scalar),
            "kv": dict(session.kv),
            "storage": cache_storage_bytes(session.cache, require_device=device.type),
            "precision": cache_precision(session.cache),
        }
        outputs = torch.stack(rows).float().cpu()
        if not outputs.isfinite().all():
            raise ValueError("nonfinite model output")
        return outputs, data


def compare(candidate, reference):
    if candidate.shape != reference.shape or candidate.ndim != 2 or not len(candidate):
        raise ValueError("expected matched full-vocabulary logits")
    rows = []
    for x, y in zip(candidate, reference, strict=True):
        if not x.isfinite().all() or not y.isfinite().all():
            raise ValueError("nonfinite logits")
        row = parity_row(x.numpy()[None], y.numpy()[None])
        rows.append({"passed": bool(row["passed"]), **row["metrics"]})
    return {
        "passed": all(r["passed"] for r in rows),
        "rows": rows,
        "top1_matches": int((candidate.argmax(-1) == reference.argmax(-1)).sum()),
    }


def summarize(samples, prompt, decode):
    if not samples or any(
        s[k] <= 0 or not math.isfinite(s[k])
        for s in samples
        for k in ("prefill_seconds", "decode_seconds")
    ):
        raise ValueError("invalid timing samples")
    return {
        "prefill_tps": prompt / statistics.median(s["prefill_seconds"] for s in samples),
        "decode_tps": decode / statistics.median(s["decode_seconds"] for s in samples),
        "prefill_and_decode_ms": 1000
        * statistics.median(s["prefill_seconds"] + s["decode_seconds"] for s in samples),
        "peak_allocated_bytes": max(s["peak_allocated_bytes"] for s in samples),
    }


def prompt_ids(diagnostics, length):
    if digest(diagnostics) != CASE_HASH:
        raise ValueError("seed-0 diagnostics changed")
    seq = [t for c in json.loads(diagnostics.read_text())["cases"] for t in c["prompt_ids"]]
    return torch.tensor([(seq * (1 + length // len(seq)))[:length]])


@torch.inference_mode()
def benchmark(model, identity, tokens, args):
    decode = args.decode
    request = partial(_request, backend=args.backend, replay=args.replay)
    samples = {arm: [] for arm in ARMS}
    parity = {}
    # Use the portable model's own greedy trajectory as input to all timed steps.
    reference, _ = request(model, tokens, decode, "portable", greedy=True)
    tokens = tokens.clone()
    tokens[:, -decode:] = reference[:-1].argmax(-1).to(tokens.device)
    print("Warm portable greedy tokens", tokens[0, -decode:].tolist(), flush=True)
    for arm in ("scalar", "both"):
        candidate, detail = request(model, tokens, decode, arm)
        parity[arm] = compare(candidate, reference)
        print(
            "Warm", arm, detail["scalar"], detail["kv"], "passed", parity[arm]["passed"], flush=True
        )
        _write(args.output / (arm + "-parity.json"), parity[arm])
    for i in range(args.repeats):
        for arm in list(ARMS) if i % 2 == 0 else list(reversed(ARMS)):
            candidate, detail = request(model, tokens, decode, arm)
            detail["parity"] = compare(candidate, reference)
            samples[arm].append(detail)
            _write(args.output / f"{arm}-{i}.json", detail)
            print(
                i,
                arm,
                "prefill ms",
                round(detail["prefill_seconds"] * 1000, 2),
                "decode tok/s",
                round(decode / detail["decode_seconds"], 3),
                "parity",
                detail["parity"]["passed"],
                flush=True,
            )
    results = {a: summarize(rows, args.prompt, decode) for a, rows in samples.items()}
    profiles = {}
    for arm in ("portable", "both"):
        with projection_profile(model) as (stage, events):
            request(model, tokens, decode, arm, profile=stage)
        totals = defaultdict(float)
        for phase, label, start, end in events:
            totals[f"{phase}_{label}_ms"] += start.elapsed_time(end)
        profiles[arm] = dict(totals)
    with packed_inference(
        model, kv_config=CACHE, backend=args.backend, strict=True, replay=args.replay
    ) as session:
        new_ids = model.generate(
            input_ids=tokens[:, : args.prompt],
            attention_mask=torch.ones_like(tokens[:, : args.prompt]),
            max_new_tokens=decode,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            **session.model_kwargs(model),
        )[:, args.prompt :]
        generated = new_ids[0].tolist()
        _check_counts(
            session,
            ARMS["both"],
            sum(isinstance(m, QuantLinear) for m in model.modules()),
            model.config.layer_types.count("full_attention"),
            len(generated) - 1,
            args.backend,
        )
    same = generated == tokens[0, args.prompt :].tolist()
    passed = (
        all(v["passed"] for v in parity.values())
        and same
        and all(sample["parity"]["passed"] for rows in samples.values() for sample in rows)
    )
    return {
        "protocol": "rotquant-4b-inference-v2",
        "model": identity,
        "scope": "One warm-up then alternating runs. Batch 1, adaptive KV, fixed greedy continuation. Timings include cache updates and LM head. No compilation or timing hooks. Separate generate check and cumulative projection profile.",
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "torch": str(torch.__version__),
        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "transformers": transformers.__version__,
        "backend": args.backend,
        "scalar_replay": args.replay,
        "attention_replay": args.replay,
        "prompt": args.prompt,
        "decode": decode,
        "repeats": args.repeats,
        "tokens_sha256": hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest(),
        "timings": results,
        "projection_profile": profiles,
        "greedy_tokens": generated,
        "portable_tokens": tokens[0, -decode:].tolist(),
        "greedy_matches": same,
        "parity_passed": passed,
        "warm_parity": parity,
        "samples": samples,
        "decode_speedup": results["both"]["decode_tps"] / results["portable"]["decode_tps"],
        "request_speedup": results["portable"]["prefill_and_decode_ms"]
        / results["both"]["prefill_and_decode_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path)
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", type=int, default=128)
    parser.add_argument("--decode", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--backend", choices=("cuda", "triton"), default="cuda")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="CUDA unpack with PyTorch linear and attention reductions",
    )
    args = parser.parse_args()
    if args.replay and args.backend != "cuda":
        parser.error("--replay requires --backend cuda")
    if min(args.decode, args.repeats) < 1 or args.prompt <= CACHE.sink_tokens + CACHE.recent_window:
        parser.error("use a prompt with packed rows and positive decode and repeat counts")
    if not torch.cuda.is_available():
        parser.error("a CUDA device is required")
    args.output.mkdir(parents=True, exist_ok=False)
    tokens = prompt_ids(args.diagnostics, args.prompt + args.decode).cuda()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    model, identity = prepare(args.source, args.checkpoint)
    _write(args.output / "weights.json", identity)
    result = benchmark(model, identity, tokens, args)
    _write(args.output / "summary.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "model",
                    "timings",
                    "greedy_matches",
                    "parity_passed",
                    "decode_speedup",
                    "request_speedup",
                )
            }
        ),
        flush=True,
    )
    if not result["parity_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
