"""Compare matched-byte IQ down encoders on frozen, direct BF16 calibration routes.

Only the down matrix is changed. Validation measures the selected experts'
joint contribution on teacher routes, before gain profiles and sparse patches.
It is a local diagnostic, not a full model or confirmation evaluation.
"""

import argparse
import hashlib
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from rotquant import qwen4_iq as iq
from rotquant import qwen4_iq_scales as scales
from scripts import qwen4_adaptive_build as prior
from scripts import qwen4_adaptive_check as check
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_qat as qat
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_projection_build as build
from scripts import qwen4_projection_trace as capture
from scripts import qwen4_source_train as tr

MODEL = "5a20c403341cd7a671d8dba45029a555b09e1054f2fb34dcd2e47df89f4bdb76"
PRIOR = "274976dfcc805a52fe5756b7e5c40a56b23641c20c984805399229e6710358dd"
PROJECTION = "9d0792bcd6b158408eb3133afb0d010742d33ad99ee31710db4880b8640f03ca"
LAYERS = (0, 1, 2, 3, 12, 13)
ARMS = ("teacher", "student", "ridge")


def compensate(weight, teacher, student, ridge):
    """Fit the hidden-state discrepancy, anchored at the original down matrix.

    Solve on the 512 hidden columns, then apply the shared transform to
    all output rows. No inverse or samples-by-samples Gram is materialised.
    """
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected positive ridge")
    gram = student.T @ student
    diag = gram.diagonal()
    diag.add_(diag.mean().clamp_min(1e-20) * ridge)
    delta = torch.cholesky_solve(student.T @ (teacher - student), torch.linalg.cholesky(gram))
    result = torch.addmm(weight, weight, delta.T)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite compensated weights")
    return result


@torch.inference_mode()
def fit_down(weight, teacher_hidden, student_hidden, kind, *, arm="ridge", ridge=2.0, threads=1):
    """Encode a single [outputs, hidden] BF16 down projection using fit rows only.

    Return packed CPU uint8 bytes and diagnostics. Both hidden states must be
    computed on the same rows, including any shared calibration rows. The
    student gate/up must be the actual deployed decode, frozen across arms.
    """
    if (
        arm not in ARMS
        or kind not in ("IQ2_XXS", "IQ2_XS")
        or weight.ndim != 2
        or teacher_hidden.ndim != 2
        or not len(teacher_hidden)
        or teacher_hidden.shape[1] != weight.shape[1]
        or student_hidden.shape != teacher_hidden.shape
        or any(
            x.device.type != "cpu" or not x.is_floating_point() or not torch.isfinite(x).all()
            for x in (weight, teacher_hidden, student_hidden)
        )
    ):
        raise ValueError("Invalid IQ down inputs")
    w, h, x = weight.float(), teacher_hidden.float(), student_hidden.float()
    target = F.linear(h, w)
    importance = (h if arm == "teacher" else x).square().mean(0).clamp_min(1e-20)
    adjusted = compensate(w, h, x, ridge) if arm == "ridge" else w
    frame = iq.quantize(adjusted, kind, importance, threads=threads)
    packed = scales.fit_projection(frame, kind, x, target, ridge=prior.RIDGE)
    decoded = iq.dequantize(packed, kind, threads=1)
    residual = F.linear(x, decoded) - target
    return packed, {
        "fit_rows": len(x),
        "fit_nmse": float(residual.square().sum() / target.square().sum().clamp_min(1e-20)),
        "relative_shift": float((adjusted - w).norm() / w.norm().clamp_min(1e-20)),
        "bytes": packed.numel(),
        "sha256": hashlib.sha256(packed.numpy().tobytes()).hexdigest(),
    }


def _validation(base, run, i):
    # Projection x is sampled, but routes and scores cover every original
    # token. Gather all three in the same order before splitting by domain.
    old = prior.load_trace(base, i)
    x, ids, scores = capture.load(run / "traces", i, build.TRACE)
    rows = capture.sample_rows()
    code = (rows // capture.WIDTH >= capture.FIT) & ((rows // capture.WIDTH) % 4 == 2)
    return {
        "prior": (tuple(v[prior.N :] for v in old[:3]), prior.calibration.WIDTH),
        "code": ((x[code], ids[rows[code]], scores[rows[code]]), capture.SAMPLES),
    }


def _score(signals, width, selected, teacher, gate, candidates, kind):
    """Score rounded payloads with co-dispatched errors summed before squaring."""
    x, ids, scores = signals
    reference = torch.zeros(len(x), teacher[1].shape[1])
    results = {k: torch.zeros_like(reference) for k in candidates}
    diagnostics = {}
    for j, e in enumerate(selected):
        r, c = torch.where(ids == e)
        if not len(r):
            diagnostics[e] = {"dispatches": 0}
            continue
        coeff = scores[r, c, None]
        target = F.linear(qat._hidden(x[r], teacher[0][j]), teacher[1][j]) * coeff
        reference[r] += target
        hidden = qat._hidden(x[r], gate[j])
        error = {}
        for k, frames in candidates.items():
            weight = iq.dequantize(frames[j], kind, threads=1)
            pred = F.linear(hidden, weight) * coeff
            results[k][r] += pred
            error[k] = float((pred - target).square().sum())
        diagnostics[e] = {
            "dispatches": len(r),
            "energy": float(target.square().sum()),
            "sse": error,
        }
    energy = reference.double().square().view(-1, width, reference.shape[-1]).sum((1, 2))
    errors = {
        k: (v - reference).double().square().view(-1, width, reference.shape[-1]).sum((1, 2))
        for k, v in results.items()
    }
    if not torch.isfinite(torch.stack([energy, *errors.values()])).all():
        raise ValueError("Non-finite validation score")
    return {
        "experts": diagnostics,
        "window_energy": energy.tolist(),
        "arms": {
            k: {
                "nmse": float(v.sum() / energy.sum()) if energy.sum() > 0 else None,
                "sse": v.tolist(),
                "wins": int((v < errors["base"]).sum()),
            }
            for k, v in errors.items()
        },
    }


def _pin_traces(folder, pin, config, layers):
    check._pin(folder / "config.json", config)
    index = folder / "receipt.json"
    check._pin(index, pin)
    items = tr._read(index)
    if items["config"] != config:
        raise ValueError("Unexpected calibration configuration")
    for i in layers:
        check._pin(folder / f"layer{i:02}.json", items["layers"][i])


def _trial(base, run, cache, model, inventory, layer, i, top, ridge, threads, output):
    path = model / f"layer{i:02}.safetensors"
    mixed._validate(layer, path, i)
    raw = load_file(path)
    mixed._layout(raw, i)
    x, ids, _, pooled, families, _, pins = build.inputs(base, run, i)
    common = pooled.argsort(descending=True, stable=True)[:top].tolist()
    selected = sorted(set(common).union(families[2]))
    # As in the adaptive baseline, draw the common rows from prior fit only.
    extra = x[torch.randperm(prior.N, generator=torch.Generator().manual_seed(17))[: prior.COMMON]]
    teacher = qat._teacher(cache, inventory, i, selected)
    kinds = mixed.kinds(i)
    gate = iq.dequantize(raw["gate_up"][selected], kinds["gate_up"], threads=threads)
    frames = {k: [] for k in ARMS}
    detail = {}
    for j, e in enumerate(selected):
        routed = x[(ids == e).any(1)]
        if not len(routed):
            continue
        inputs = torch.cat([routed, extra])
        h = qat._hidden(inputs, teacher[0][j])
        student = qat._hidden(inputs, gate[j])
        detail[e] = {}
        for arm in ARMS:
            frame, info = fit_down(
                teacher[1][j], h, student, kinds["down"], arm=arm, ridge=ridge, threads=threads
            )
            frames[arm].append(frame)
            detail[e][arm] = info
    if not detail:
        raise ValueError("No sampled fit traffic")
    # Preserve the real base for any code specialist whose routes were
    # absent from sampled fitting rows. Never fit it on selection tokens.
    baseline = raw["down"][selected]
    replacements = {}
    active = [j for j, e in enumerate(selected) if e in detail]
    for arm in ARMS:
        replacements[arm] = baseline.clone()
        replacements[arm][active] = torch.stack(frames[arm])
    digest = None
    if output is not None:
        payload = {"ids": torch.tensor(selected), **replacements}
        digest = trace.store(output, f"layer{i:02}", payload)
        loaded = load_file(output / f"layer{i:02}.safetensors")
        if any(not torch.equal(loaded[k], v) for k, v in payload.items()):
            raise ValueError("Down payload changed on reload")
        replacements = {arm: loaded[arm] for arm in ARMS}
    candidates = {"base": baseline, **replacements}
    validation = {
        k: _score(signals, width, selected, teacher, gate, candidates, kinds["down"])
        for k, (signals, width) in _validation(base, run, i).items()
    }
    return {
        "index": i,
        "selected": selected,
        "code_shortlist": families[2],
        "inputs": pins,
        "frames_sha256": digest,
        "fit": detail,
        "validation": validation,
    }


@torch.inference_mode()
def probe(
    base, run, cache, output, *, layers=LAYERS, top=16, ridge=2.0, threads=3, save_frames=False
):
    if (
        not layers
        or len(set(layers)) != len(layers)
        or any(type(i) is not int or not 0 <= i < 40 for i in layers)
        or not 1 <= top <= 256
        or not 1 <= threads <= 64
        or not math.isfinite(ridge)
        or ridge <= 0
        or any(output.resolve().is_relative_to(p.resolve()) for p in (base, run, cache))
    ):
        raise ValueError("Invalid study settings or output inside inputs")
    model = base / "refined/study/frozen/model"
    check._pin(cache / "sources.json", tr.SOURCE)
    check._pin(model / "manifest.json", MODEL)
    manifest = tr._read(model / "manifest.json")
    prior.validate_metadata(manifest)
    inventory = tr._read(cache / "sources.json")["inventory"]
    _pin_traces(base / "traces", PRIOR, prior.CONFIG, layers)
    _pin_traces(run / "traces", PROJECTION, build.TRACE, layers)
    output.mkdir(parents=True)
    plan = {
        "format": "qwen4-down-probe-v1",
        "source": tr.SOURCE,
        "model": MODEL,
        "prior": PRIOR,
        "projection": PROJECTION,
        "layers": list(layers),
        "top": top,
        "fit_windows": {"prior": prior.calibration.FIT, "projection": capture.FIT},
        "validation_windows": {"prior": prior.calibration.SELECT, "code": capture.SELECT // 4},
        "common": prior.COMMON,
        "ridge": ridge,
        "scale_ridge": prior.RIDGE,
        "threads": threads,
        "save_frames": save_frames,
        "revision": iq.REVISION,
    }
    plan_pin = trace.write(output / "plan.json", plan)
    receipts = []
    summary = {}
    for i in layers:
        item = _trial(
            base,
            run,
            cache,
            model,
            inventory,
            manifest["layers"][i],
            i,
            top,
            ridge,
            threads,
            output if save_frames else None,
        )
        receipts.append(trace.write(output / f"layer{i:02}.json", item))
        summary[i] = {
            k: {arm: row["nmse"] for arm, row in v["arms"].items()}
            for k, v in item["validation"].items()
        }
        print("Layer", i, summary[i], flush=True)
    return trace.write(
        output / "report.json",
        {
            "plan": plan_pin,
            "layers": receipts,
            "sampled_mixture_nmse": summary,
            "quality_passed": None,
            "promoted": False,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "run", "cache", "output"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    cli.add_argument("--top", type=int, default=16)
    cli.add_argument("--ridge", type=float, default=2.0)
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--save-frames", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(probe(**vars(args)))
