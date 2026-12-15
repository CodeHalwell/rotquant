"""Bounded one-projection CUDA comparison with exact packed-weight checks.

Use --source <shard.safetensors> to read the first text MLP gate projection,
or leave it out for a seeded synthetic projection. Inputs are synthetic in
both cases. No model-level perplexity or generation measurement is implied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn

from rotquant import entropy_cuda
from rotquant.entropy_linear import EntropyLinear, dump_entropy, load_entropy
from rotquant.entropy_qat import fit_entropy_qat
from rotquant.rate_gptq import fit_rate_gptq
from rotquant.scalar_cuda import fused_scalar
from rotquant.trit_cuda import fused_trits
from rotquant.trits import TritLinear


def _projection(path, name):
    if path is None:
        if name:
            raise ValueError("--tensor requires --source")
        return nn.Linear(1024, 3072, bias=False), {"type": "synthetic"}
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        if not name:
            keys = sorted(
                k
                for k in f.keys()  # noqa: SIM118 - safetensors handles expose keys(), not iteration.
                if k.endswith("layers.0.mlp.gate_proj.weight")
                and not {"visual", "mtp"}.intersection(k.split("."))
            )
            if len(keys) != 1:
                raise ValueError("select a text projection with --tensor")
            name = keys[0]
        shape = f.get_slice(name).get_shape()
        if (
            len(shape) != 2
            or not 0 < shape[1] <= 4096
            or not 0 < shape[0] <= 12288
            or shape[1] % 128
        ):
            raise ValueError("expected a bounded projection with g128-aligned width")
        weight = f.get_tensor(name)
    if not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError("expected finite floating point weights")
    source = nn.Linear(shape[1], shape[0], bias=False, device="meta")
    source.weight = nn.Parameter(weight, requires_grad=False)
    return source, {
        "type": "safetensors",
        "file": path.name,
        "tensor": name,
        "dtype": str(weight.dtype),
        "tensor_sha256": hashlib.sha256(weight.view(torch.uint8).numpy()).hexdigest(),
    }


def _check_exact(layer, loaded):
    restored = loaded.restore()
    actual = dict(restored.state_dict())
    expected = dict(layer.state_dict())
    if not isinstance(layer, TritLinear):
        for target, module in ((actual, restored), (expected, layer)):
            q = module.qweight
            target.update(
                packed=q.packed.data,
                centroids=q.codebook.centroids,
                scales=q.scales,
                offsets=q.scale_offsets,
                steps=q.scale_steps,
            )
    expected = {k: v for k, v in expected.items() if v is not None}
    actual = {k: v for k, v in actual.items() if v is not None}
    if set(actual) != set(expected) or any(
        actual[k].dtype != v.dtype
        or actual[k].shape != v.shape
        or not torch.equal(actual[k].view(torch.uint8), v.view(torch.uint8))
        for k, v in expected.items()
    ):
        raise RuntimeError("lossless restoration failed")
    return sum(t.nbytes for t in expected.values())


def _measure(fn, warmup, repeats):
    # Same CUDA event and peak-allocation method as benchmark_trit_cuda.
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    pairs = []
    for _ in range(repeats):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        pairs.append((a, b))
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in pairs]
    if any(t <= 0 or not math.isfinite(t) for t in times):
        raise RuntimeError("invalid CUDA event timing")
    return {
        "median_ms": statistics.median(times),
        "samples_ms": times,
        "peak_extra_torch_bytes": torch.cuda.max_memory_allocated() - before,
    }


def _difference(actual, expected, exact):
    delta = (actual.float() - expected.float()).abs()
    if not torch.isfinite(delta).all():
        raise FloatingPointError("nonfinite output")
    tol = 0.0 if exact else 0.002
    return {
        "exact": torch.equal(actual, expected),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "rtol": tol,
        "atol": tol,
        "passed": torch.allclose(actual, expected, rtol=tol, atol=tol),
    }


def _native_context(fixed):
    if isinstance(fixed, TritLinear):
        return fused_trits(strict=True)
    return fused_scalar(strict=True, backend="cuda")


def _time_backend(mode, fixed, encoded, x, ref, args):
    context = _native_context(fixed) if mode == "fixed_native" else nullcontext()
    counters = {}

    def project():
        if mode.startswith("fixed"):
            result = fixed(x)
        else:
            result = encoded.forward_replay(x) if mode == "cuda_replay" else encoded(x)
            if encoded.last_backend != mode:
                raise RuntimeError(f"wrong dispatch: {mode} -> {encoded.last_backend}")
        counters[mode] = counters.get(mode, 0) + 1
        return result

    with context as native_stats:
        output = project()
        parity = _difference(output, ref, mode == "cuda_replay")
        del output
        timing = _measure(project, args.warmup, args.repeats)
    if native_stats is not None:
        if native_stats["cuda"] != counters[mode] or native_stats["fallback"]:
            raise RuntimeError("native dispatch mismatch")
        timing["native_stats"] = native_stats
    return {**timing, "parity": parity, "dispatch_counts": counters}


@torch.inference_mode()
def _probe(layer, xs, args):
    fixed = layer.cpu().eval()
    encoded = load_entropy(*dump_entropy(EntropyLinear.from_linear(fixed)))
    fixed_bytes = _check_exact(fixed, encoded)
    start = torch.cuda.memory_allocated()
    fixed.cuda()
    after_fixed = torch.cuda.memory_allocated()
    encoded.cuda()
    after_encoded = torch.cuda.memory_allocated()
    rows = []
    for x in xs:
        tokens = x.shape[1]
        ref = fixed(x)
        modes = ["fixed_pytorch", "fixed_native", "cuda_replay"]
        if tokens == 1:
            modes.append("cuda_fused")
        times = {}
        for mode in modes:
            times[mode] = _time_backend(mode, fixed, encoded, x, ref, args)
        for result in times.values():
            result["speedup_over_pytorch"] = (
                times["fixed_pytorch"]["median_ms"] / result["median_ms"]
            )
            result["speedup_over_native"] = times["fixed_native"]["median_ms"] / result["median_ms"]
        rows.append({"tokens": tokens, "backends": times})
    return {
        "kind": encoded.kind,
        "rotation": encoded.act_rotation.block,
        "code_bits": encoded.bits,
        "restored_exact": True,
        "fixed_tensor_bytes": fixed_bytes,
        "entropy_tensor_bytes": encoded.nbytes,
        "fixed_cuda_allocation_delta": after_fixed - start,
        "entropy_cuda_allocation_delta": after_encoded - after_fixed,
        "saved_bytes": fixed_bytes - encoded.nbytes,
        "entropy_storage": {k: v.nbytes for k, v in encoded.state_dict().items()},
        "qat": getattr(layer, "qat_report", None),
        "results": rows,
    }


def benchmark(args):
    if not torch.cuda.is_available() or not torch.version.cuda or not entropy_cuda._nvcc():
        raise RuntimeError("requires Linux with NVIDIA CUDA and nvcc")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    source, identity = _projection(args.source, args.tensor)
    source = source.to(device="cuda", dtype=torch.float16).eval().requires_grad_(False)
    calibration = torch.randn(64, source.in_features, device="cuda", dtype=torch.float32)
    xs = [
        torch.randn(1, n, source.in_features, device="cuda", dtype=torch.float16) for n in (1, 32)
    ]
    trials = {}
    trit = fit_entropy_qat(source, calibration, seed=args.seed, steps=2)
    trials["ternary_qat"] = _probe(trit, xs, args)
    del trit
    scalar = fit_rate_gptq(source, calibration, seed=args.seed, bits=4, steps=2)
    trials["w4_rate_gptq"] = _probe(scalar, xs, args)
    passed = all(
        data["parity"]["passed"]
        for trial in trials.values()
        for row in trial["results"]
        for data in row["backends"].values()
    )
    return {
        "protocol": "rotquant-paged-huffman-cuda-v1",
        "projection": identity,
        "scope": "One FP16 projection with seeded Gaussian calibration and test inputs. CUDA events exclude fitting, warm-up and compilation. All dispatch counts include one parity call plus warm-up and timed runs.",
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "kernel_sha256": hashlib.sha256(
            Path(entropy_cuda.__file__).with_suffix(".cu").read_bytes()
        ).hexdigest(),
        "shape": list(source.weight.shape),
        "seed": args.seed,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "trials": trials,
        "all_parity_passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--tensor")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("use a fresh output path")
    if min(args.warmup, args.repeats) < 1:
        parser.error("positive warm-up and repeat counts required")
    result = benchmark(args)
    body = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x") as f:
        f.write(body + "\n")
    print(body)
    if not result["all_parity_passed"]:
        raise SystemExit("projection parity failed; diagnostic retained")


if __name__ == "__main__":
    main()
