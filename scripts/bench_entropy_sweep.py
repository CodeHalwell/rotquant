"""Compare page decoders on identical projections in one CUDA process.

Supply a local safetensors shard with --source, or use --prior with its
manifest SHA256 and --tensor names to load already-fitted GPTQ weights.
Without either, use a seeded synthetic projection. Test inputs are Gaussian.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from rotquant import entropy_cuda
from rotquant.entropy_linear import EntropyLinear, dump_entropy, load_entropy
from rotquant.entropy_qat import fit_entropy_qat
from rotquant.rate_gptq import fit_rate_gptq
from scripts.benchmark_entropy import (
    _check_exact,
    _difference,
    _measure,
    _native_context,
    _projection,
)


def _clock_mhz(x):
    try:
        return torch.cuda.clock_rate(x.device)
    except Exception:  # Optional NVML may be absent or disabled by a hosted runtime.
        return None


def _modes(variants, tokens, kind):
    allowed = {"auto", "baseline", "previous", "warp64" if tokens > 1 else "words_col"}
    if tokens == 1 and kind == "scalar":
        allowed.update(("packed256", "ahead64"))
        allowed.update(entropy_cuda.COMPACT)
        allowed.update(entropy_cuda.LONG)
    selected = [name for name in variants if name in allowed]
    return list(dict.fromkeys(["fixed_native", "baseline", *selected]))


def _prime(fixed, encoded, x, prime_ms):
    # Finish both compiles, then sustain work while the GPU returns from idle.
    with _native_context(fixed):
        fixed(x)
    torch.cuda.synchronize()
    before = _clock_mhz(x)
    with entropy_cuda.variant("baseline"):
        deadline = time.monotonic() + prime_ms / 1000
        while time.monotonic() < deadline:
            for _ in range(8):
                encoded(x)
            torch.cuda.synchronize()
    return before, _clock_mhz(x)


def _capture_backend(name, fixed, encoded, x, precompute=False):
    """Capture each warmed scalar projection once and reuse the graph across rounds."""
    native = name == "fixed_native"
    fn = fixed if native else encoded
    mode = _native_context(fixed) if native else entropy_cuda.variant(name)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        mode as stats,
        entropy_cuda.graph_capture(precompute_pairs=precompute) as pairs,
    ):
        eager = fn(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = fn(x)
        graph.replay()
        if not torch.equal(output.view(torch.uint8), eager.view(torch.uint8)):
            raise RuntimeError(f"graph output differs from eager {name}")
    torch.cuda.current_stream().wait_stream(stream)
    if stats is not None and (stats["cuda"] != 2 or stats["fallback"]):
        raise RuntimeError("native graph capture mismatch")

    def replay(_):
        graph.replay()
        return output

    replay.pairs = pairs
    return replay


def _run_round(name, order, result, fixed, encoded, x, ref, baseline, args, replay=None):
    native = name == "fixed_native"
    ctx = _native_context(fixed) if native else entropy_cuda.variant(name)
    fn = fixed if native else encoded
    if replay:
        fn, ctx = replay, nullcontext()
    backend = "cuda_fused" if x.shape[1] == 1 else "cuda_replay"
    with ctx as stats:
        y = fn(x)
        if not native and encoded.last_backend != backend:
            raise RuntimeError(f"unexpected dispatch to {encoded.last_backend}")
        matches = torch.equal(y.view(torch.uint8), baseline.view(torch.uint8))
        if not result["rounds"]:
            result["parity"] = _difference(y, ref, exact=not native and x.shape[1] > 1)
        result["exact_vs_baseline"] = result.get("exact_vs_baseline", True) and matches
        timing = _measure(lambda: fn(x), args.warmup, args.repeats)
        timing.update(order=order, clock_mhz=_clock_mhz(x))
    if stats is not None and (stats["cuda"] != args.repeats + args.warmup + 1 or stats["fallback"]):
        raise RuntimeError("native dispatch mismatch")
    result["rounds"].append(timing)


def _summarize(results):
    for name, data in results.items():
        medians = [r["median_ms"] for r in data["rounds"]]
        data["median_ms"] = statistics.median(medians)
        data["round_max_over_min"] = max(medians) / min(medians)
        data["passed"] = data["parity"]["passed"] and (
            name == "fixed_native" or data["exact_vs_baseline"]
        )
    for data in results.values():
        for base in ("baseline", "fixed_native", "previous"):
            if base in results:
                data[f"speedup_over_{base}"] = results[base]["median_ms"] / data["median_ms"]


def _timings(fixed, encoded, x, args):
    tokens = x.shape[1]
    backend = "cuda_fused" if tokens == 1 else "cuda_replay"
    ref = fixed(x)
    with entropy_cuda.variant("baseline"):
        baseline = encoded(x)
    if encoded.last_backend != backend:
        raise RuntimeError(f"expected {backend}, got {encoded.last_backend}")
    modes = _modes(args.variants, tokens, encoded.kind)
    results = {name: {"rounds": []} for name in modes}
    if set(modes).intersection(entropy_cuda.COMPACT) and not entropy_cuda._compact_eligible(
        encoded
    ):
        raise ValueError("compact sweep needs aligned scalar pages and a 256-entry table")
    graphs = {}
    if getattr(args, "cuda_graphs", False):
        if tokens != 1 or encoded.kind != "scalar":
            raise ValueError("graph sweep requires scalar projections and --tokens 1")
        for name in modes:
            before = torch.cuda.memory_allocated()
            graphs[name] = _capture_backend(name, fixed, encoded, x, args.precompute_pairs)
            results[name]["pair_table_bytes"] = entropy_cuda.pair_table_bytes(graphs[name].pairs)
            results[name]["graph_allocated_bytes"] = torch.cuda.memory_allocated() - before
    rng = random.Random(args.seed)

    before, primed = _prime(fixed, encoded, x, args.prime_ms)
    for _ in range(args.rounds):
        rng.shuffle(modes)
        for order, name in enumerate(modes):
            _run_round(
                name, order, results[name], fixed, encoded, x, ref, baseline, args, graphs.get(name)
            )
    _summarize(results)
    print(
        f"{encoded.kind} {encoded.out_features}x{encoded.in_features} {tokens} tokens (ms)",
        " ".join(
            f"{n}={d['median_ms']:.4f}{'' if d['passed'] else '!'}" for n, d in results.items()
        ),
        flush=True,
    )
    return {
        "tokens": tokens,
        "auto_variant": entropy_cuda._tuned_variant(
            encoded, x.dtype, torch.cuda.get_device_capability(x.device), tokens == 1
        )
        if x.is_cuda
        else None,
        "entropy_backend": backend,
        "clock_before_mhz": before,
        "clock_after_prime_mhz": primed,
        "backends": results,
    }


@torch.inference_mode()
def _probe(fixed, xs, args):
    fixed = fixed.cpu().eval()
    encoded = load_entropy(*dump_entropy(EntropyLinear.from_linear(fixed)))
    fixed_bytes = _check_exact(fixed, encoded)
    fixed.cuda()
    encoded.cuda()
    return {
        "restored_exact": True,
        "fixed_tensor_bytes": fixed_bytes,
        "entropy_tensor_bytes": encoded.nbytes,
        "entropy_storage": {k: v.nbytes for k, v in encoded.state_dict().items()},
        "results": [_timings(fixed, encoded, x, args) for x in xs],
    }


def _trial(name, args):
    torch.manual_seed(args.seed)
    source, identity = _projection(args.source, name)
    source = source.to(device="cuda", dtype=torch.float16).eval().requires_grad_(False)
    calibration = torch.randn(64, source.in_features, device="cuda", dtype=torch.float32)
    xs = [
        torch.randn(1, n, source.in_features, device="cuda", dtype=torch.float16)
        for n in args.tokens
    ]
    trials = {}
    if "trit" in args.kinds:
        trit = fit_entropy_qat(source, calibration, seed=args.seed, steps=args.steps)
        trials["ternary_qat"] = _probe(trit, xs, args)
        del trit
    if "scalar" in args.kinds:
        scalar = fit_rate_gptq(
            source, calibration, seed=args.seed, bits=args.bits, steps=args.steps
        )
        trials[f"w{args.bits}_rate_gptq"] = _probe(scalar, xs, args)
    return {"projection": identity, "shape": list(source.weight.shape), "trials": trials}


def _prior_layers(path, digest, names):
    """Verify once, then read only requested projections, including shared signs."""
    from safetensors import safe_open

    from rotquant import auto_prior, checkpoint
    from rotquant.linear import QuantLinear

    root = checkpoint.resolve_checkpoint_directory(path)
    if not digest:
        raise ValueError("a pinned prior manifest SHA256 is required")
    manifest = checkpoint.verify_checkpoint(root, expected_manifest_sha256=digest)
    if manifest["format_version"] != 3 or manifest["torch_dtype"] != "float16":
        raise ValueError("expected an FP16 v3 scalar prior")
    specs = {entry["name"]: entry for entry in manifest["quantized_modules"]}
    if len(specs) != len(manifest["quantized_modules"]):
        raise ValueError("ambiguous projection in prior")
    with (
        safe_open(root / manifest["model_state"], framework="pt", device="cpu") as state,
        safe_open(root / manifest["packed_state"], framework="pt", device="cpu") as packed,
    ):
        keys = auto_prior._rotation_keys(state, specs)
        for tensor in names:
            name = tensor.removesuffix(".weight")
            if name not in specs:
                raise ValueError(f"unknown prior projection {name}")
            spec = specs[name]
            width, rows = spec["in_features"], spec["out_features"]
            if not (0 < width <= 12288 and 0 < rows <= 12288 and width % 128 == 0):
                raise ValueError("expected a bounded prior projection with g128-aligned width")
            shape = torch.nn.Linear(width, rows, bias=spec["has_bias"], device="meta")
            request = auto_prior._request(spec, shape, digest)
            signs = state.get_tensor(keys[name])
            if signs.shape != (width,) or signs.dtype != torch.int8 or not (signs.abs() == 1).all():
                raise ValueError(f"invalid prior rotation for {name}")
            rotation = checkpoint._build_rotation(spec["rotation"])
            rotation.load_state_dict({"signs": signs})
            q = checkpoint._read_quantized_weight(packed, spec["qweight"])
            bias = state.get_tensor(name + ".bias") if spec["has_bias"] else None
            layer = QuantLinear(q, rotation, bias=bias, fallback_dtype=torch.float16)
            yield (
                layer.eval(),
                {
                    "type": "prior",
                    "manifest_sha256": digest,
                    "tensor": name,
                    "rotation_key": keys[name],
                    "bits": request["bits"],
                    "codebook": spec["qweight"]["codebook"]["name"],
                    "packed_sha256": hashlib.sha256(q.packed.data.numpy()).hexdigest(),
                },
            )


def _prior_trials(args):
    for layer, identity in _prior_layers(args.prior, args.prior_manifest_sha256, args.tensor):
        torch.manual_seed(args.seed)
        xs = [
            torch.randn(1, n, layer.in_features, device="cuda", dtype=torch.float16)
            for n in args.tokens
        ]
        key = f"w{identity['bits']}_prior"
        yield {
            "projection": identity,
            "shape": [layer.out_features, layer.in_features],
            "trials": {key: _probe(layer, xs, args)},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--prior", type=Path)
    parser.add_argument("--prior-manifest-sha256")
    parser.add_argument("--tensor", nargs="+", default=[None])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--prime-ms", type=int, default=500)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 32])
    parser.add_argument(
        "--kinds", nargs="+", choices=("trit", "scalar"), default=["trit", "scalar"]
    )
    parser.add_argument("--bits", type=int, choices=(3, 4, 5), default=4)
    names = tuple(entropy_cuda.VARIANTS)
    parser.add_argument("--variants", nargs="+", choices=names, default=["previous", "auto"])
    parser.add_argument(
        "--cuda-graphs", action="store_true", help="time captured single-token scalar replay"
    )
    parser.add_argument("--precompute-pairs", action="store_true")
    args = parser.parse_args()
    if args.precompute_pairs and not args.cuda_graphs:
        parser.error("--precompute-pairs requires --cuda-graphs")
    if args.prior and (not args.prior_manifest_sha256 or args.tensor == [None]):
        parser.error("--prior requires --prior-manifest-sha256 and --tensor")
    if args.prior_manifest_sha256 and not args.prior:
        parser.error("--prior-manifest-sha256 requires --prior")
    if args.output.exists() or args.output.is_symlink():
        parser.error("use a fresh output path")
    if (
        min(args.warmup, args.repeats, args.rounds, *args.tokens) < 1
        or min(args.steps, args.prime_ms) < 0
    ):
        parser.error("positive test counts and nonnegative training steps required")
    if not torch.cuda.is_available() or not torch.version.cuda or not entropy_cuda._nvcc():
        raise RuntimeError("requires Linux with NVIDIA CUDA and nvcc")
    torch.set_num_threads(2)
    trials = (
        list(_prior_trials(args)) if args.prior else [_trial(name, args) for name in args.tensor]
    )
    passed = all(
        data["passed"]
        for projection in trials
        for trial in projection["trials"].values()
        for row in trial["results"]
        for data in row["backends"].values()
    )
    report = {
        "protocol": "rotquant-paged-huffman-cuda-sweep-v2",
        "scope": "Seeded Gaussian activations. CUDA event timings exclude fitting and compilation. Interleaved rounds use the same encoded payload.",
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "kernel_sha256": hashlib.sha256(
            Path(entropy_cuda.__file__).with_suffix(".cu").read_bytes()
        ).hexdigest(),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "projections": trials,
        "all_parity_passed": passed,
    }
    with args.output.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise SystemExit("projection parity failed; diagnostic retained")


if __name__ == "__main__":
    main()
