"""Matched-size RQQ1 teacher fits on a sample of BF16 Qwen4 experts.

Choose experts only by calibration traffic. Score each dispatch separately,
weighted by its squared routing probability. This measures reconstruction of
sampled contributions, not mixture error or language-model perplexity.
"""

import argparse
import copy
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from rotquant import qwen4_qat as qat
from rotquant import qwen4_refine as refine
from scripts import qwen4_source_allocate as allocation
from scripts import qwen4_source_stream as stream
from scripts import qwen4_source_train as tr

CAP = 11_994_454_509
LAYERS = (0, 24, 39)
RANKS = (0, 25, 64, 127)
STEPS = 16
PLE = "7507a9ccb46ceab15023aa7d46a2dd4b313fa4124f3da0baffbbc01ecd70f337"


def plans(inventory):
    down = tr.budgeter.plan(inventory, budget=CAP, group_size=64, mode="trellis10")
    equal = copy.deepcopy(down)
    # Four down rows carry the same number of codes as one gate/up row.
    for role, rows in zip(tr.ROLES, (917, 1836), strict=True):
        spec = equal["roles"][role]
        fraction = rows / spec["shape"][0]
        spec.update(
            ternary_rows=rows,
            ternary_fraction=fraction,
            frame_bytes=qat.packed_nbytes(*spec["shape"], ternary_fraction=fraction, group_size=64),
        )
    for p in (equal, down):
        size = sum(r["frame_bytes"] for r in p["roles"].values())
        if size * p["experts"] != p["routed_bytes"] or p["projected_bytes"] > CAP:
            raise ValueError("Expected equal packed budgets below the package cap")
    return equal, down


def trace(folder, layer):
    stem = folder / f"layer{layer:02}"
    path = stem.with_suffix(".safetensors")
    info = tr._read(stem.with_suffix(".json"))
    config = {
        "format": "qwen4-matched-trace-v1",
        "source": tr.SOURCE,
        "records": stream.RECORDS,
        "ple": PLE,
        "fit": [0, 6],
        "selection": [6, 8],
        "development": [8, 56],
        "check": [56, 72],
    }
    if info != {"index": layer, "sha256": tr.sha(path), "config": config}:
        raise ValueError("Teacher trace or data split changed")
    with safe_open(path, framework="pt", device="cpu") as data:
        x, ids, scores = (data.get_slice(k)[: 56 * 128] for k in ("x", "ids", "scores"))
    if (
        x.shape != (56 * 128, 2048)
        or ids.shape != (56 * 128, 8)
        or scores.shape != ids.shape
        or ids.dtype != torch.long
        or x.dtype != torch.float32
        or scores.dtype != torch.float32
        or not torch.isfinite(x).all()
        or (ids < 0).any()
        or (ids >= 256).any()
        or (ids.sort(1).values.diff(dim=1) == 0).any()
        or (scores < 0).any()
        or not torch.allclose(scores.sum(1), torch.ones(len(scores)))
    ):
        raise ValueError("Invalid teacher dispatch")
    return (x, ids, scores), info


def sample(signals):
    train, tc = tr.routed_examples(*(v[:768] for v in signals), 32)
    dev, dc = tr.routed_examples(*(v[768:1024] for v in signals), 16)
    selected = tc.argsort(descending=True, stable=True)[list(RANKS)]
    return selected, train[selected], dev[selected], tc[selected], dc[selected]


def _reload(path, bank, plan):
    """Round-trip serialized frame bytes and verify each in-band checksum."""
    saved = {}
    for role, frames in zip(tr.ROLES, bank[:2], strict=True):
        spec = plan["roles"][role]
        shape = (*spec["shape"], plan["group_size"], spec["ternary_rows"])
        if not frames or any(
            qat._verify(f) != shape or len(f) != spec["frame_bytes"] for f in frames
        ):
            raise ValueError("Unexpected expert frame")
        saved[role] = torch.frombuffer(bytearray(b"".join(frames)), dtype=torch.uint8).view(
            len(frames), -1
        )
    save_file(saved, path)
    loaded = load_file(path)
    decoded = []
    for role, frames in zip(tr.ROLES, bank[:2], strict=True):
        if not torch.equal(loaded[role], saved[role]):
            raise ValueError("Frame bytes changed on disk")
        reloaded = [item.numpy().tobytes() for item in loaded[role]]
        w = qat.decode_batch(reloaded)
        if not torch.equal(w, qat.decode_batch(frames)):
            raise ValueError("Weights changed on reload")
        decoded.append(w)
    return decoded


def _hidden(x, gate_up):
    gate, up = F.linear(x, gate_up.float()).chunk(2, -1)
    return F.silu(gate) * up


@torch.no_grad()
def score(signals, selected, teacher, student):
    x, ids, probabilities = signals
    # Keep document pairing and all selected routes, including co-dispatches.
    totals = torch.zeros((len(x) // 128, 3), dtype=torch.float64)
    experts = []
    for j, expert in enumerate(selected.tolist()):
        rows, slots = torch.where(ids == expert)
        if not len(rows):
            raise ValueError("No development dispatch for sampled expert")
        p = probabilities[rows, slots].double().square()
        h = _hidden(x[rows], teacher[0][j])
        y = F.linear(h, teacher[1][j].float())
        quant = F.linear(_hidden(x[rows], student[0][j]), student[1][j])
        down = F.linear(h, student[1][j])
        values = torch.stack(
            [v.double().square().sum(1) * p for v in (quant - y, down - y, y)], dim=1
        )
        totals.index_add_(0, rows // 128, values)
        error, isolated, energy = values.sum(0)
        if not torch.isfinite(values).all() or energy <= 0:
            raise ValueError("Invalid dispatch energy")
        experts.append(
            {
                "id": expert,
                "dispatches": len(rows),
                "nmse": float(error / energy),
                "down_with_teacher_hidden_nmse": float(isolated / energy),
            }
        )
    error, isolated, energy = totals.sum(0)
    return {
        "weighted_nmse": float(error / energy),
        "down_with_teacher_hidden_nmse": float(isolated / energy),
        "experts": experts,
        "window_squared_error": totals[:, 0].tolist(),
        "window_energy": totals[:, 2].tolist(),
    }


def _fits(teacher, train, dev, seeds, equal, down):
    args = (*teacher, train)

    def fit(plan, learn, steps=STEPS):
        return qat.fit_pair(
            *args,
            dev_x=dev,
            steps=steps,
            seed=seeds,
            learn_rotation=learn,
            group_size=plan["group_size"],
            gate_fraction=plan["roles"]["gate_up"]["ternary_fraction"],
            down_fraction=plan["roles"]["down"]["ternary_fraction"],
        )

    yield "balanced_fixed", equal, fit(equal, False)
    yield "down_ptq", down, fit(down, False, 0)
    fixed = fit(down, False)
    yield "down_fixed", down, fixed
    yield "down_learned", down, fit(down, True)
    for label, angle in (("down_discrete", False), ("down_discrete_angle", True)):
        yield (
            label,
            down,
            refine._from_control(
                *args,
                dev,
                fixed[0],
                fixed[1],
                copy.deepcopy(fixed[2]),
                steps=STEPS,
                rounds=2,
                moves=8,
                damping=4.0,
                learn_rotation=angle,
            ),
        )


def _teacher(cache, metadata, layer, selected):
    full = cache / "sources.json"
    if full.is_symlink() or (full.exists() and tr.sha(full) != tr.SOURCE):
        raise ValueError("Unexpected full source cache")
    source = cache if full.is_file() else cache / "source"
    teacher = []
    for role in tr.ROLES:
        key = f"{tr.prep.PREFIX}{layer}.mlp.experts.{role}_proj"
        weights = stream._tensor(source, key, metadata[key], download=False)
        teacher.append(weights[selected].float())
        del weights
    return teacher


def _old_frames(base, name, layer, selected):
    if base is None:
        return
    if tr.sha(base / "manifest.json") != allocation.MANIFEST:
        raise ValueError("Expected the direct trial11 checkpoint")
    original = tr._read(base / "manifest.json")
    path = base / (name + ".safetensors")
    tr._verified(path, original["layers"][layer])
    saved = load_file(path)
    baseline = tuple([r.numpy().tobytes() for r in saved[role][selected]] for role in tr.ROLES)
    del saved
    yield "trial11", original["plan"], baseline


def run(cache, metadata, traces, base, output, layer):
    if layer not in LAYERS or tr.sha(metadata) != tr.SOURCE:
        raise ValueError("Expected pinned Qwen4 metadata and a sampled layer")
    inventory = tr._read(metadata)["inventory"]
    equal, down = plans(inventory)
    signals, info = trace(traces, layer)
    selected, train, dev, tc, dc = sample(signals)
    final = tuple(v[1024:] for v in signals)
    name = f"layer{layer:02}"
    dst = output / name
    if any(
        dst.resolve().is_relative_to(p.resolve()) for p in (base, cache, traces) if p is not None
    ):
        raise ValueError("Choose an independent output directory")
    dst.mkdir(parents=True)
    seeds = (selected + layer * 256).tolist()
    report = {
        "format": "qwen4-matched-qat-v1",
        "trace": info,
        "baseline": allocation.MANIFEST if base is not None else None,
        "development_only": True,
        "quality_passed": None,
        "promoted": False,
        "plans": {"balanced": equal, "down": down},
        "steps": STEPS,
        "seed": seeds,
        "code": {
            p.name: tr.sha(p)
            for p in map(Path, (__file__, qat.__file__, refine.__file__, tr.__file__))
        },
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "expert_ids": selected.tolist(),
        "traffic_rank_zero_based": list(RANKS),
        "fit_counts": tc.tolist(),
        "selection_counts": dc.tolist(),
        "arms": {},
    }
    tr.write(dst / "settings.json", report)
    print(name, selected.tolist(), tc.tolist(), dc.tolist(), flush=True)
    teacher = _teacher(cache, inventory, layer, selected)

    def arms():
        yield from _old_frames(base, name, layer, selected)
        yield from _fits(teacher, train, dev, seeds, equal, down)

    start = time.monotonic()
    for label, plan, bank in arms():
        frame = dst / (label + ".safetensors")
        restored = _reload(frame, bank, plan)
        result = score(final, selected, teacher, restored)
        result.update(
            frame_sha256=tr.sha(frame),
            exact_reload=True,
            bytes_per_expert=sum(len(frames[0]) for frames in bank[:2]),
            elapsed_seconds=time.monotonic() - start,
        )
        if len(bank) == 3:
            result["fit_sha256"] = tr.write(dst / (label + "-fit.json"), bank[2])
            result["refined"] = sum(m.get("refined", False) for m in bank[2])
            result["rotated"] = sum(
                m[k]["angle_rms"] > 0 for m in bank[2] for k in ("gate", "down")
            )
        tr.write(dst / (label + ".json"), result)
        report["arms"][label] = result
        print(name, label, result["weighted_nmse"], round(result["elapsed_seconds"], 2), flush=True)
        start = time.monotonic()
    return tr.write(dst / "report.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "metadata", "traces", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--base", type=Path, help="Optional direct trial11 comparison arm")
    cli.add_argument("--layer", type=int, choices=LAYERS, required=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    print(run(**vars(cli.parse_args())))
