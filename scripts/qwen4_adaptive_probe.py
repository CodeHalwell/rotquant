"""Compare block feedback and rounded IQ scale fits at matched bytes."""

import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from rotquant import qwen4_iq as iq
from rotquant import qwen4_iq_scales as scales
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_ablation as ab
from scripts import qwen4_matched_qat as qat
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr


def factors(x, damping):
    """Predict each 256-column block from later blocks, with ridge damping."""
    if (
        x.ndim != 2
        or x.shape[1] % 256
        or not len(x)
        or not torch.isfinite(x).all()
        or not x.is_floating_point()
        or x.shape[1] == 0
        or not math.isfinite(damping)
        or not damping > 0
    ):
        raise ValueError("Invalid calibration inputs")
    h = x.T @ x / len(x)
    h.diagonal().add_((h.diagonal().mean() * damping).clamp_min(1e-7))
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    matrices = []
    for start in range(0, x.shape[1] - 256, 256):
        end = start + 256
        matrices.append(
            -torch.linalg.solve_triangular(u[start:end, start:end], u[start:end, end:], upper=True)
        )
    return matrices


def feedback(weights, kind, importance, matrices, threads, *, fused=True):
    if weights.ndim != 3 or weights.shape[-1] != (len(matrices) + 1) * 256:
        raise ValueError("Incompatible block feedback")
    work = weights.to(dtype=torch.float32, copy=True)
    frames = []
    for i in range(len(matrices) + 1):
        start, end = i * 256, (i + 1) * 256
        block = work[..., start:end]
        raw = iq.quantize(block, kind, importance[..., start:end], threads=threads)
        frames.append(raw)
        if i < len(matrices):
            err = block - iq.dequantize(raw, kind, threads=threads)
            if fused:
                work.flatten(0, 1)[:, end:].addmm_(err.flatten(0, 1), matrices[i])
            else:
                # The original probe rounded the product before adding. Preserve
                # its receipt even where fused rounding crosses an IQ boundary.
                work[..., end:].add_(err @ matrices[i])
    return torch.cat(frames, -1)


def refit(pair, raw, kinds, x, ridge, *, common=None, down_only=False):
    """Use student hidden activations when fitting the down projection."""
    gate, down = pair
    gate_raw, down_raw = raw
    kg, kd = kinds
    if common is not None:
        x = torch.cat([x, common])
    if not len(x):
        return gate_raw, down_raw
    teacher = F.linear(x, gate.float())
    if not down_only:
        gate_raw = scales.fit_projection(gate_raw, kg, x, teacher, ridge=ridge)
    new_gate = iq.dequantize(gate_raw, kg, threads=1)
    a, b = teacher.chunk(2, -1)
    target = F.linear(F.silu(a) * b, down.float())
    out = scales.fit_projection(down_raw, kd, qat._hidden(x, new_gate), target, ridge=ridge)
    return gate_raw, out


@torch.inference_mode()
def trial(cache, previous, i, threads):
    signals, info = qat.trace(previous / "traces", i)
    selected = qat.sample(signals)[0]
    x, ids = [torch.cat([v[:768], v[1024:3072]]) for v in signals[:2]]
    dev = tuple(v[3072:5120] for v in signals)
    selected = selected[torch.isin(selected, dev[1])]
    teacher = qat._teacher(cache, tr._read(cache / "sources.json")["inventory"], i, selected)
    gate, down = teacher
    train = [x[(ids == e).any(1)] for e in selected]
    if not train or any(not len(v) for v in train):
        raise ValueError("Probe requires traffic on both fit and selection windows")
    moment = torch.stack([v.square().mean(0) for v in train])
    gx = torch.stack(
        [
            (len(v) * m + 64 * x.square().mean(0)) / (len(v) + 64)
            for v, m in zip(train, moment, strict=True)
        ]
    )
    dx = torch.stack([qat._hidden(v, g).square().mean(0) for v, g in zip(train, gate, strict=True)])
    kinds = list(mixed.kinds(i).values())
    reference, _ = ab._iq(previous, i, info["sha256"], selected, threads)
    out = {"prior": qat.score(dev, selected, teacher, reference)}
    raw_down = iq.quantize(down, kinds[1], dx, threads=threads)
    for name, damp in (("independent", None), ("feedback", 0.5), ("weak", 2.0), ("strong", 0.1)):
        raw_gate = (
            iq.quantize(gate, kinds[0], gx, threads=threads)
            if damp is None
            else feedback(gate, kinds[0], gx, factors(x, damp), threads, fused=False)
        )
        for ridge, extra in ((None, 0), (0.5, 0), (0.5, 64), (1.0, 128)):

            def adjust(j, ridge=ridge, extra=extra, raw_gate=raw_gate):
                raw = raw_gate[j], raw_down[j]
                if ridge is None:
                    return raw
                return refit(
                    (gate[j], down[j]), raw, kinds, train[j], ridge, common=x[::16][:extra]
                )

            pairs = [adjust(j) for j in range(len(train))]
            student = [
                iq.dequantize(torch.stack(w), k, threads=threads)
                for w, k in zip(zip(*pairs, strict=True), kinds, strict=True)
            ]
            out[f"{name}_{ridge}_{extra}"] = qat.score(dev, selected, teacher, student)
    return {"layer": i, "selected": selected.tolist(), "scores": out}


def aggregate(layers):
    sums = {
        k: {
            f: torch.tensor([l["scores"][k][f] for l in layers], dtype=torch.double).sum(0).tolist()
            for f in ("window_squared_error", "window_energy")
        }
        for k in layers[0]["scores"]
    }
    return {
        key: {
            "nmse": math.fsum(v["window_squared_error"]) / math.fsum(v["window_energy"]),
            "vs_independent": ab._paired(sums["independent_None_0"], v, documents=16),
        }
        for key, v in sums.items()
    }


def probe(cache, previous, output, threads=3):
    if tr.sha(cache / "sources.json") != tr.SOURCE:
        raise ValueError("Wrong source cache")
    output.mkdir(parents=True)
    start = time.monotonic()
    layers = []
    for i in qat.LAYERS:
        data = trial(cache, previous, i, threads)
        trace.write(output / f"layer{i:02}.json", data)
        layers.append(data)
        print(
            "Layer",
            i,
            round(time.monotonic() - start, 2),
            {k: round(v["nmse"], 5) for k, v in aggregate(layers).items()},
            flush=True,
        )
    return trace.write(
        output / "report.json",
        {
            "layers": layers,
            "aggregate": aggregate(layers),
            "fit_dev": [0, 16],
            "selection_dev": [16, 32],
            "promoted": False,
            "quality_passed": None,
        },
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "previous", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    print(probe(**vars(p.parse_args())))
