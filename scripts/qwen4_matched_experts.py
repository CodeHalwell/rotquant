"""Diagnose published and direct Qwen4 experts at identical BF16 dispatches.

Read the twelve expert IDs from a pinned, completed ablation. Only development
windows 0 to 47 enter the comparison. This diagnostic cannot alter any choice
of expert, calibration, final-layer profile or model.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_ablation as ablation
from scripts import qwen4_matched_hybrid as hybrid
from scripts import qwen4_matched_qat as study
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr

DOCS = 48
ARMS = ("published", "iq", *ablation.CANDIDATES, "selected")
METRICS = ("gate", "up", "down", "output")


def _read(path, pin):
    if path.is_symlink() or tr.sha(path) != pin:
        raise ValueError(f"Unexpected digest for {path.name}")
    return tr._read(path)


def _inputs(records, run, recipe_pin):
    docs = _read(records, mixed.stream.RECORDS)[:DOCS]
    tokens = torch.tensor([row["ids"] for row in docs])
    if tokens.shape != (DOCS, 128) or tokens.dtype != torch.long:
        raise ValueError("Expected the first 48 development windows")
    folder = run / "ablation"
    recipe = _read(folder / "recipe.json", recipe_pin)
    report = _read(folder / "report.json", recipe["report_sha256"])
    if (
        recipe["format"] != "qwen4-matched-iq-recipe-v1"
        or report["format"] != "qwen4-matched-iq-ablation-v1"
        or report["dev_windows"] != [0, DOCS]
        or report["raw_iq_without_gains"] is not True
        or any(
            r["source"] != tr.SOURCE or r["records"] != mixed.stream.RECORDS
            for r in (report, recipe)
        )
        or [r["layer"] for r in report["layers"]] != list(study.LAYERS)
    ):
        raise ValueError("Expected the matched raw IQ ablation")
    return tokens, report["layers"], recipe["report_sha256"]


def _signals(path, pin):
    if path.is_symlink() or tr.sha(path) != pin:
        raise ValueError("Changed teacher trace")
    with safe_open(path, framework="pt", device="cpu") as reader:
        arrays = []
        for name, width in (("x", trace.HIDDEN), ("ids", 8), ("scores", 8)):
            data = reader.get_slice(name)
            if data.get_shape() != [72 * 128, width]:
                raise ValueError("Unexpected teacher trace layout")
            arrays.append(data[8 * 128 : (8 + DOCS) * 128])
    x, ids, scores = arrays
    trace.check_routes(ids, DOCS * 128, scores)
    if x.dtype != torch.float32 or not torch.isfinite(x).all():
        raise ValueError("Invalid BF16 teacher inputs")
    return x, ids, scores


def _published(src, i, ids):
    """Slice whole GGML expert blocks before dequantization. Preserve sample order."""
    projections, layout = {}, {}
    for role in ("gate", "up", "down"):
        tensor = src.tensors[f"blk.{i}.ffn_{role}_exps.weight"]
        shape = tuple(map(int, tensor.shape[::-1]))
        count, rows, width = mixed.DIMS["down" if role == "down" else "gate_up"]
        if role != "down":
            rows //= 2
        if (
            shape != (count, rows, width)
            or tensor.data.shape[:2] != (count, rows)
            or tensor.data.nbytes != tensor.n_bytes
            or tensor.data.dtype != np.uint8
        ):
            raise ValueError(f"Invalid GGUF expert axis in {tensor.name}")
        raw = np.ascontiguousarray(tensor.data[ids.numpy()])
        subset = tensor._replace(
            shape=np.asarray([width, rows, len(ids)], dtype=tensor.shape.dtype),
            n_elements=len(ids) * rows * width,
            n_bytes=raw.nbytes,
            data=raw,
        )
        w = src.decode(subset, device="cpu")
        if w.shape != (len(ids), rows, width) or w.dtype != torch.float32:
            raise ValueError("Unexpected published expert shape or dtype")
        projections[role] = w
        layout[role] = {"kind": tensor.tensor_type.name, "bytes_per_expert": raw.nbytes // len(ids)}
    gate_up = torch.cat([projections["gate"], projections["up"]], dim=1)
    return (gate_up, projections["down"]), layout


def _errors(signals, experts, teacher, student):
    """Measure down on the original hidden input and the whole pair end to end."""
    x, ids, probs = signals
    totals = torch.zeros((DOCS, len(METRICS), 2), dtype=torch.float64)
    per_expert = []
    for j, expert in enumerate(experts.tolist()):
        rows, slots = torch.where(ids == expert)
        if not len(rows):
            raise ValueError("Missing development dispatch")
        weight = probs[rows, slots].double().square()
        gate, up = F.linear(x[rows], teacher[0][j]).chunk(2, -1)
        hidden = F.silu(gate) * up
        target = F.linear(hidden, teacher[1][j])
        g, u = F.linear(x[rows], student[0][j]).chunk(2, -1)
        down = F.linear(hidden, student[1][j])
        output = F.linear(F.silu(g) * u, student[1][j])
        pairs = ((g, gate), (u, up), (down, target), (output, target))
        stats = torch.stack(
            [t.double().square().sum(1) * weight for pred, ref in pairs for t in (pred - ref, ref)],
            dim=1,
        ).reshape(len(rows), len(METRICS), 2)
        error, energy = stats.sum(0).T
        if not torch.isfinite(stats).all() or (energy <= 0).any():
            raise ValueError("Invalid expert projection energy")
        totals.index_add_(0, rows // 128, stats)
        per_expert.append(
            {
                "id": expert,
                "dispatches": len(rows),
                "nmse": dict(zip(METRICS, (error / energy).tolist(), strict=True)),
            }
        )
    return {
        "experts": per_expert,
        "windows": {
            name: {"window_squared_error": v[:, 0].tolist(), "window_energy": v[:, 1].tolist()}
            for name, v in zip(METRICS, totals.unbind(1), strict=True)
        },
    }


def _summary(scores):
    """Pool contributions within each window before the paired bootstrap."""
    summary = {k: {} for k in ARMS}
    for metric in METRICS:
        pooled = {}
        for arm in ARMS:
            pooled[arm] = {
                field: np.sum([s[arm]["windows"][metric][field] for s in scores], axis=0).tolist()
                for field in ("window_squared_error", "window_energy")
            }
            values = pooled[arm]
            summary[arm][metric] = {
                "nmse": math.fsum(values["window_squared_error"])
                / math.fsum(values["window_energy"]),
                "paired_vs_published": ablation._paired(pooled["published"], values),
            }
    return summary


def _layer(cache, run, inventory, src, evidence, threads):
    i = evidence["layer"]
    folder = run / "qat" / f"layer{i:02}"
    prior = _read(folder / "report.json", evidence["qat_report_sha256"])
    ids = torch.tensor(prior["expert_ids"])
    pin = evidence["trace_sha256"]
    choices = evidence["selector"]
    if (
        prior["trace"] != {"config": trace.config(), "index": i, "sha256": pin}
        or ids.dtype != torch.long
        or ids.shape != (4,)
        or len(ids.unique()) != 4
        or (ids < 0).any()
        or (ids >= tr.EXPERTS).any()
        or prior["seed"] != (i * tr.EXPERTS + ids).tolist()
        or [r["expert"] for r in choices] != ids.tolist()
        or [r["slot"] for r in choices] != list(range(4))
    ):
        raise ValueError("Unexpected sample or trace")
    signals = _signals(run / "traces" / f"layer{i:02}.safetensors", pin)
    prefix = f"{tr.prep.PREFIX}{i}.mlp.experts."
    teacher = [
        tr.prep.tensor(cache, inventory[prefix + role + "_proj"])[ids].float() for role in tr.ROLES
    ]
    published, layout = _published(src, i, ids)
    direct, receipt = ablation._iq(run, i, pin, ids, threads)
    if receipt["sha256"] != evidence["payload_sha256"]["iq"]:
        raise ValueError("Wrong direct IQ layer")
    balanced, down = study.plans(inventory)
    banks = {"published": published, "iq": direct}
    for arm in ablation.CANDIDATES:
        detail = prior["arms"][arm]
        if detail["frame_sha256"] != evidence["payload_sha256"][arm]:
            raise ValueError("Mismatched QAT payload")
        spec = balanced if arm == "balanced_fixed" else down
        banks[arm] = ablation._rqq(folder, arm, detail, spec, prior["seed"])
    # Only replay the choices already frozen in the ablation. Never rescore calibration.
    banks["selected"] = [
        torch.stack([banks[r["selected"]][k][r["slot"]] for r in choices]) for k in range(2)
    ]
    scores = {k: _errors(signals, ids, teacher, bank) for k, bank in banks.items()}
    for arm in ("iq", *ablation.CANDIDATES, "selected"):
        for key, row in scores[arm]["windows"]["output"].items():
            if not np.allclose(row, evidence["scores"][arm][key], rtol=1e-6, atol=0):
                raise ValueError("Could not reproduce the original ablation")
    return {
        "layer": i,
        "expert_ids": ids.tolist(),
        "trace_sha256": pin,
        "published": layout,
        "iq": receipt,
        "scores": scores,
        "summary": _summary([scores]),
    }


@torch.inference_mode()
def compare(cache, model, records, run, recipe_pin, output, threads=4):
    inputs = (cache, model, *(run / k for k in ("model", "traces", "qat", "ablation")))
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.suffix != ".json" or any(
        output.resolve().is_relative_to(p.resolve()) for p in inputs
    ):
        raise ValueError("Use a new JSON output file outside input directories")
    tokens, rows, pin = _inputs(records, run, recipe_pin)
    src = hybrid._source(cache, model, tokens)
    inventory = tr.budgeter.inventory(cache=cache)
    layers = [_layer(cache, run, inventory, src, row, threads) for row in rows]
    return trace.write(
        output,
        {
            "format": "qwen4-published-expert-diagnostic-v1",
            "source": tr.SOURCE,
            "records": mixed.stream.RECORDS,
            "split": "development",
            "windows": [0, DOCS],
            "experts": 12,
            "published_manifest_sha256": hybrid.PIN,
            "recipe_sha256": recipe_pin,
            "ablation_sha256": pin,
            "library_sha256": tr.sha(Path(mixed.iq._library()._name)),
            "measurement": "Squared BF16 teacher route weights, raw experts, no gains or output head",
            "bootstrap": {"unit": "paired window", "seed": 17, "draws": 5000},
            "layers": layers,
            "summary": _summary([r["scores"] for r in layers]),
            "quality_passed": None,
            "promoted": False,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "model", "records", "run", "output"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--recipe-pin", required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(compare(**vars(args)))
