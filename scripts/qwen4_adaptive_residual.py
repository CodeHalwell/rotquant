"""Test a small teacher residual on routed outputs, independently of the IQ build.

The 96 fitting windows supply all regression targets. Select between input,
routed and identity on the eight calibration checks. Only store rounded factors.
"""

import argparse
import time
from pathlib import Path

import torch

from rotquant.qwen4_residual import RANK, predict
from scripts import qwen4_adaptive_build as build
from scripts import qwen4_adaptive_search as study
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr

DAMPING = 0.5


def fit(x, residual, rank, *, damping=DAMPING):
    """Solve reduced-rank ridge by projecting the whitened cross moment onto its top modes."""
    if (
        x.ndim != 2
        or x.shape != residual.shape
        or min(x.shape) < rank
        or rank <= 0
        or not 0 < damping <= 10
        or x.dtype != torch.float32
        or residual.dtype != torch.float32
        or not torch.isfinite(x).all()
        or not torch.isfinite(residual).all()
    ):
        raise ValueError("Invalid routed repair problem")
    gram = x.T @ x
    gram.diagonal().add_(damping * gram.diagonal().mean().clamp_min(1e-12))
    chol = torch.linalg.cholesky(gram)
    whitened = torch.linalg.solve_triangular(chol, x.T @ residual, upper=False)
    # Randomised subspace iteration keeps this deterministic without a full 2048 x 2048 SVD.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        u, s, v = torch.svd_lowrank(whitened, q=min(rank + 12, len(gram)), niter=3)
    pre = torch.linalg.solve_triangular(chol.T, u[:, :rank] * s[:rank], upper=True)
    post = v[:, :rank].T
    packed = torch.stack((pre.T, post)).half()
    if not torch.isfinite(packed).all():
        raise ValueError("Nonfinite rounded factors")
    return packed


def choose(x, y, pred, split, rank):
    """Use only the selection suffix to veto ineffective repairs. The baseline wins ties."""
    if not 0 < split < len(x):
        raise ValueError("Empty calibration split")
    residual = y[:split] - pred[:split]

    def error(z):
        return mixed.rec._error(z, y[split:])

    errors = {"identity": error(pred[split:])}
    payload = {}
    for name, design in (("input", x), ("routed", pred)):
        packed = fit(design[:split], residual, rank)
        errors[name] = error(pred[split:] + predict(design[split:], packed))
        payload[name] = packed
    best = min(errors, key=errors.get)
    return payload.get(best), {"choice": best, "nmse": errors}


def measure(cache, run, metadata, i, path, threads):
    x, ids, scores, trace_pin = build.load_trace(run, i)
    prefix = f"{tr.prep.PREFIX}{i}.mlp."

    def original(k):
        return tr.prep.tensor(cache, metadata["inventory"][prefix + k])

    def dispatch(gate, down):
        return mixed.gain.dispatch(x, ids, scores, gate, down).sum(1)

    target = dispatch(original(mixed.rec.GATE), original(mixed.rec.DOWN))
    bank = mixed.unpack(path, i, threads)
    pred = dispatch(bank[mixed.rec.GATE], bank[mixed.rec.DOWN])
    del bank
    value, row = choose(x, target, pred, build.N, RANK)
    if (
        abs(row["nmse"]["identity"] - min(tr._read(run / f"layer{i:02}.json")["nmse"].values()))
        > 1e-5
    ):
        raise ValueError("Different teacher or IQ outputs")
    return value, {"index": i, "trace": trace_pin, **row}


@torch.inference_mode()
def run_study(cache, run, output, threads=2):
    output.mkdir(parents=True)
    deadline = time.monotonic() + 6 * 3600
    m, plan_pin = study._setup(run, cache, deadline)
    metadata = tr._read(cache / "sources.json")
    rows, packed, traced, measurements = [], [], [], []
    weights = {}
    for i in range(40):
        path, row, pin, teacher = study._layer(run, i, plan_pin, deadline)
        rows.append(row)
        packed.append(pin)
        traced.append(teacher)
        start = time.monotonic()
        value, metric = measure(cache, run, metadata, i, path, threads)
        if value is not None:
            weights[str(i)] = value
        measurements.append(metric)
        trace.write(output / f"layer{i:02}.json", metric)
        print(i, round(time.monotonic() - start, 1), metric["choice"], metric["nmse"], flush=True)
    base = study._seal(run, m, plan_pin, rows, packed, traced, deadline)
    sha = trace.store(output, "factors", weights) if weights else None
    return trace.write(
        output / "report.json",
        {
            "format": "qwen4-adaptive-residual-v1",
            "source": tr.SOURCE,
            "manifest_sha256": base,
            "calibration_sha256": build.CONFIG,
            "rank": RANK,
            "ridge": DAMPING,
            "layers": measurements,
            "factors_sha256": sha,
            "bytes": (output / "factors.safetensors").stat().st_size if weights else 0,
            "promoted": False,
            "quality_passed": None,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "run", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    print(run_study(**vars(args)))
