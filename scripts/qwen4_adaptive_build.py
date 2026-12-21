"""Rebuild all direct Qwen4 expert frames from the lossless teacher and disjoint traces."""

import argparse
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts import qwen4_adaptive_body as body
from scripts import qwen4_adaptive_probe as probe
from scripts import qwen4_adaptive_trace as calibration
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_importance as prior
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr

FORMAT = "qwen4-adaptive-iq-v1"
CONFIG = "993a4c2dccc71a722af4b8a9236fd2c272fb08c32b0fa75fcc3351164217e3d8"
PROBE = "c17681da379bba9cae6b2f07a2f3937495081c63a1d7e47541d11c1f1f1e264e"
PLE = "8dd2137ea2c1170aee6f970ebe2134895f2621e84f54b1d21498ab76c86e5183"
N = calibration.ROWS
DAMPING = 2.0
RIDGE = 0.5
COMMON = 64


def plan():
    return {
        "format": FORMAT,
        "source": tr.SOURCE,
        "records": mixed.stream.RECORDS,
        "calibration_sha256": CONFIG,
        "probe_sha256": PROBE,
        "budget_bytes": mixed.CAP,
        "expert_bytes": mixed.EXPERT_BYTES,
        "body_bits": 4,
        "vocab_bits": 5,
        "overrides": body.overrides(),
        "mode": "trellis10",
        "group_size": 256,
        "layer_types": [mixed.kinds(i) for i in range(40)],
        "fit_windows": calibration.FIT,
        "selection_windows": calibration.SELECT,
        "importance": "routed-mean-square-with-pooled-gate-prior",
        "prior_samples": COMMON,
        "feedback_damping": DAMPING,
        "scale_ridge": RIDGE,
        "common_samples": COMMON,
        "common_seed": 17,
        "selection": "minimum-routed-mixture-nmse-per-layer",
    }


def validate_metadata(m):
    if (
        m["format"] != FORMAT
        or m["plan"] != plan()
        or m["body"]["overrides"] != body.overrides()
        or m["body"]["source_sha256"] != tr.SOURCE
        or m["body"]["artifact_bytes"] > body.LIMIT
        or m["ple"]["manifest_sha256"]
        != "c05806235378f63da203883082bd9286a6887ec5bebdfcc8befe9e064669f201"
    ):
        raise ValueError("Inconsistent adaptive IQ recipe")


def load_trace(run, i):
    key = f"layer{i:02}"
    folder = run / "traces"
    path = folder / (key + ".safetensors")
    rec = tr._read(folder / (key + ".json"))
    if (
        rec["config"] != CONFIG
        or rec["index"] != i
        or path.is_symlink()
        or tr.sha(path) != rec["sha256"]
    ):
        raise ValueError("Mismatched calibration trace")
    data = load_file(path)
    if (
        set(data) != {"x", "ids", "scores"}
        or data["x"].dtype != torch.bfloat16
        or data["x"].shape != (calibration.TOTAL, 2048)
        or not torch.isfinite(data["x"]).all()
        or data["ids"].dtype != torch.uint8
    ):
        raise ValueError("Invalid calibration tensors")
    x, ids, scores = data["x"].float(), data["ids"].long(), data["scores"]
    trace.check_routes(ids, calibration.TOTAL, scores)
    if torch.bincount(ids[:N].flatten(), minlength=256).tolist() != rec["fit_counts"]:
        raise ValueError("Calibration dispatches changed")
    return x, ids, scores, rec["sha256"]


def repair(teacher, raw, kinds, x, ids, counts):
    """Refit the stored FP16 scales on routed inputs plus a shared sample for cold experts."""
    frames = [torch.empty_like(v) for v in raw]
    sample = torch.randperm(len(x), generator=torch.Generator().manual_seed(17))[:COMMON]
    common = x[sample]
    order = ids.flatten().argsort(stable=True)
    for e, slots in enumerate(order.split(counts.tolist())):
        frames[0][e], frames[1][e] = probe.refit(
            (teacher[0][e], teacher[1][e]),
            (raw[0][e], raw[1][e]),
            kinds,
            x[slots // ids.shape[1]],
            RIDGE,
            common=common,
        )
    return frames


def select(teacher, raw, repaired, kinds, signals, threads):
    """Compare the two *rounded* frames at identical teacher dispatches on selection rows."""
    y = mixed.gain.dispatch(*signals, *teacher).sum(1)
    errors = {}
    for key, frames in (("raw", raw), ("refitted", repaired)):
        decoded = [
            mixed.iq.dequantize(v, kind, threads=threads)
            for v, kind in zip(frames, kinds, strict=True)
        ]
        pred = mixed.gain.dispatch(*signals, *decoded).sum(1)
        errors[key] = mixed.rec._error(pred, y)
        del decoded
    choice = min(errors, key=errors.get)
    return (repaired if choice == "refitted" else raw), {"selected": choice, "nmse": errors}


@torch.inference_mode()
def pack_one(cache, specs, i, run, plan_pin, threads):
    start = time.monotonic()
    key = f"layer{i:02}"
    dst = run / "model" / (key + ".safetensors")
    receipt = run / (key + ".json")
    x, ids, scores, trace_pin = load_trace(run, i)
    if receipt.exists():
        previous = tr._read(receipt)
        mixed._validate(previous["layer"], dst, i)
        if previous["trace"] != trace_pin or previous["plan"] != plan_pin:
            raise ValueError("Calibration trace or recipe changed")
        return previous["layer"]
    if dst.exists():
        raise FileExistsError(dst)
    prefix = f"{tr.prep.PREFIX}{i}.mlp."

    def original(k):
        return tr.prep.tensor(cache, specs[prefix + k])

    gate = original(mixed.rec.GATE)
    imp, counts = mixed.importance(x[:N], ids[:N], gate)
    gx = prior.shrink(imp["gate_up"], x[:N].square().mean(0), counts, COMMON).clamp_min(1e-20)
    kinds = mixed.kinds(i)
    gate_raw = probe.feedback(gate, kinds["gate_up"], gx, probe.factors(x[:N], DAMPING), threads)
    print("Gate", i, round(time.monotonic() - start, 1), flush=True)
    down = original(mixed.rec.DOWN)
    down_raw = mixed.iq.quantize(down, kinds["down"], imp["down"], threads=threads)
    print("Down", i, round(time.monotonic() - start, 1), flush=True)
    teacher, raw = (gate, down), (gate_raw, down_raw)
    repaired = repair(teacher, raw, list(kinds.values()), x[:N], ids[:N], counts)
    frames, info = select(
        teacher, raw, repaired, list(kinds.values()), (x[N:], ids[N:], scores[N:]), threads
    )
    tensors = {k: original(k) for k in tr.PROTECTED}
    tensors.update(zip(kinds, frames, strict=True))
    mixed._layout(tensors, i)
    digest = trace.store(run / "model", key, tensors)
    row = {
        "index": i,
        "kinds": kinds,
        "bytes": dst.stat().st_size,
        "experts": 256,
        "payload": sum(v.numel() for v in frames),
        "sha256": digest,
    }
    mixed._validate(row, dst, i)
    trace.write(
        receipt,
        {"layer": row, "plan": plan_pin, "trace": trace_pin, "counts": counts.tolist(), **info},
    )
    print("Packed", i, round(time.monotonic() - start, 1), info, flush=True)
    return row


def build(cache, parent, run, threads=8):
    model = run / "model"
    if (model / "manifest.json").exists():
        raise FileExistsError(model)
    for path, pin in (
        (cache / "sources.json", tr.SOURCE),
        (cache / "tokenizer.json", tr.prep.TOKENIZER),
        (parent / "ple.json", PLE),
        (run / "traces/config.json", CONFIG),
        (run / "probe/report.json", PROBE),
    ):
        if path.is_symlink() or tr.sha(path) != pin:
            raise ValueError(f"Incorrect experiment input {path.name}")
    cfg = run / "plan.json"
    if not cfg.exists():
        trace.write(cfg, plan())
    elif tr._read(cfg) != plan():
        raise ValueError("Changed adaptive plan")
    plan_pin = tr.sha(cfg)
    meta = tr._read(cache / "sources.json")
    m = {
        "format": FORMAT,
        "revision": tr.prep.REVISION,
        "source": tr.SOURCE,
        "budget": mixed.CAP,
        "config": meta["config"],
        "plan": plan(),
        "body": tr._read(run / "body.json"),
        "ple": tr._read(parent / "ple.json"),
    }
    validate_metadata(m)
    tr._verify_component(model / "body", m["body"])
    if not (model / "ple").exists():
        tr._verify_component(parent / "model/ple", m["ple"])
        shutil.copytree(parent / "model/ple", model / "ple", copy_function=runtime._clone_file)
    tr._verify_component(model / "ple", m["ple"])
    for src, dst, pin in (
        (parent / "ple.json", run / "ple.json", PLE),
        (cache / "tokenizer.json", model / "tokenizer.json", tr.prep.TOKENIZER),
    ):
        if not dst.exists():
            with trace.publish(dst) as tmp:
                shutil.copyfile(src, tmp)
        if dst.is_symlink() or tr.sha(dst) != pin:
            raise ValueError("Unexpected adaptive component")
    layers = []
    deadline = time.monotonic() + 6 * 3600
    for i in range(40):
        mixed.wait_for(run / "traces" / f"layer{i:02}.json", deadline)
        layers.append(pack_one(cache, meta["inventory"], i, run, plan_pin, threads))
    m["layers"] = layers
    pin = trace.write(model / "manifest.json", m)
    mixed.verify(model, pin)
    return trace.write(
        run / "model.json",
        {
            "manifest_sha256": pin,
            "artifact_bytes": tr._bytes(model),
            "source": tr.SOURCE,
            "quality_passed": None,
            "promoted": False,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "parent", "run"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=8)
    print(build(**vars(cli.parse_args())))
