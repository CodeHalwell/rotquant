"""Replace whole expert corrections with selected SwiGLU rows, only on local validation wins."""

import argparse
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from rotquant import qwen4_neuron_alloc as alloc
from scripts import qwen4_adaptive_build as prior
from scripts import qwen4_adaptive_check as check
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_projection as proj
from scripts import qwen4_projection_build as build
from scripts import qwen4_projection_neurons as codec
from scripts import qwen4_source_train as tr
from scripts import qwen4_tier as tier

PLAN = {
    "common": 64,
    "max_samples": 256,
    "seed": 442,
    "reserved": 64,
    "min_gain": 0.005,
    "min_wins": 5,
    "objective": "diagonal SwiGLU neuron output SSE",
    "source": tr.SOURCE,
    "original": tier.BASE,
}


def choose(inputs, scores, rows, rng):
    """Stratified dispatch sample with known inclusion probabilities in each corpus."""
    pieces = []
    coeff = []
    for k in range(5):
        mask = (
            rows[:, 0] < prior.N
            if k == 0
            else (
                (rows[:, 0] >= prior.N)
                & (((rows[:, 0] - prior.N) // build.capture.SAMPLES) % 4 == k - 1)
            )
        )
        slots = rows[mask]
        if not len(slots):
            continue
        take = PLAN["max_samples"] // (2 if k == 0 else 8)
        sampled = slots[torch.randperm(len(slots), generator=rng)[:take]]
        idx, c = sampled.T
        rate = 0.6 / prior.N if k == 0 else 0.4 / (build.capture.FIT * build.capture.SAMPLES)
        pieces.append(inputs[idx])
        coeff.append(scores[idx, c].square() * (rate * len(slots) / len(sampled)))
    return torch.cat(pieces), torch.cat(coeff)


def by_role(pair, j):
    return (*pair[0][j].chunk(2, 0), pair[1][j])


def evaluate(x, scores, roles):
    gate, up, down = roles
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down) * scores[:, None]


def allocate_rows(costs, limit, forced, *, repair, down_index=None):
    """Reserve all 512 down columns, then price gate/up conditional on corrected down."""
    if down_index is not None:
        if type(down_index) is not int or not 0 <= down_index < len(costs):
            raise ValueError("Missing code specialist")
        if limit < alloc.NEURONS:
            raise ValueError("Insufficient capacity for a complete down projection")
        # Conditional cost for mask m is loss[m | 4]. Paying for down a second
        # time is dominated by the same gate/up subset without the extra bit.
        costs = costs.clone()
        costs[down_index, :, :4] = costs[down_index, :, 4:]
        limit -= alloc.NEURONS
        forced = forced - {down_index}
    selected = alloc.allocate(costs, limit, forced, reserve=PLAN["reserved"], repair=repair)
    if down_index is not None:
        if (selected[down_index] & 4).any():
            raise ValueError("Down column was charged twice")
        selected[down_index] |= 4
    return selected


def trial(
    i,
    group,
    actual,
    quant,
    fit,
    limit,
    forced,
    validation,
    original,
    *,
    repair=False,
    code_down=None,
    parent_down=None,
):
    x, ids, scores = fit
    rng = torch.Generator().manual_seed(PLAN["seed"] + i)
    costs = []
    signs = []
    scales = []
    for j, e in enumerate(group):
        xt, weight = choose(x, scores, (ids == e).nonzero(), rng)
        t, q = by_role(actual, j), by_role(quant, j)
        delta = torch.stack(
            [a - b if k < 2 else (a - b).T for k, (a, b) in enumerate(zip(t, q, strict=True))]
        )
        s, c = proj.bits.encode(delta)
        u = proj.bits.decode(s, c)
        corrected = (q[0] + u[0], q[1] + u[1], q[2] + u[2].T)
        costs.append(alloc.losses(xt, weight, t, q, corrected))
        signs.append(s)
        scales.append(c)
    # Reproduce the original trial's price search and greedy tail fill.
    selected = allocate_rows(
        torch.stack(costs),
        limit,
        {group.index(e) for e in forced},
        repair=repair,
        down_index=group.index(code_down) if code_down is not None else None,
    )
    indices = torch.tensor(group)[:, None] * 512 + torch.arange(512)
    signs = torch.stack(signs)
    scales = torch.stack(scales)
    changes = {}
    for k, name in enumerate(proj.ROLES):
        mask = (selected & (1 << k)) != 0
        if mask.any():
            changes[name] = (
                indices[mask],
                signs[:, k][mask].unsqueeze(0),
                scales[:, k][mask].unsqueeze(0),
            )
    x, ids, scores = validation
    sums = torch.zeros(3, len(x), x.shape[-1])
    for j, e in enumerate(group):
        rows = (ids == e).nonzero()
        if not len(rows):
            continue
        r, c = rows.T
        t, q = by_role(actual, j), by_role(quant, j)
        parent = list(q)
        # An IQ refit changes the proposed base. The parent and its residuals
        # must still reconstruct the unmodified fallback package.
        if parent_down is not None:
            parent[2] = parent_down[j]
        candidate = []
        for k, name in enumerate(proj.ROLES):
            if e in original[name]:
                parent[k] = parent[k] + proj.bits.decode(*original[name][e])[0]
            take = (selected[j] & (1 << k)) != 0
            corrected = q[k].clone()
            if take.any():
                v = proj.bits.decode(signs[j, k, take][None], scales[j, k, take][None])[0]
                if k == 2:
                    corrected[:, take] += v.T
                else:
                    corrected[take] += v
            candidate.append(corrected)
        for p, roles in enumerate((t, parent, candidate)):
            sums[p, r] += evaluate(x[r], scores[r, c], roles)
    errors = (sums[1:] - sums[0]).square().sum(-1).view(2, 8, -1).sum(-1)
    if not torch.isfinite(errors).all() or not (errors > 0).all():
        raise ValueError("Invalid mixture comparison")
    wins = int((errors[1] < errors[0]).sum())
    ratio = float(errors[1].sum() / errors[0].sum())
    use = wins >= PLAN["min_wins"] and ratio < 1 - PLAN["min_gain"]
    return changes, {
        "use": use,
        "ratio": ratio,
        "wins": wins,
        "sse": errors.tolist(),
        "counts": {k: len(v[0]) for k, v in changes.items()},
        "upgraded_experts": int((selected != 0).any(1).sum()),
    }


def free_space(folder, required):
    """Leave room for the CPU evaluation and its swap while writing new IQ streams."""
    if shutil.disk_usage(folder).free < (16 << 30) + required:
        raise OSError("Paused before writing an entropy layer to preserve 16 GiB free")


def write_entropy(src, dst, i, packed, changes, streams, size, *, down=None):
    aux = codec.encode(i, packed, changes, size=size)
    free_space(dst.parent, src.stat().st_size)
    with trace.publish(dst) as tmp:
        save_file({**streams, "aux": torch.frombuffer(aux, dtype=torch.uint8)}, tmp)
        restored, bank, decoded, _, count = proj._components(load_file(tmp), i)
        old = load_file(src)
        if down is not None:
            old["down"] = down
        if (
            tmp.stat().st_size > src.stat().st_size
            or any(not torch.equal(old[k], restored[k]) for k in tr.ROLES)
            or any(
                not torch.equal(old[k].view(torch.uint8), bank[k].view(torch.uint8))
                for k in tr.PROTECTED
            )
            or codec.encode(i, packed, decoded, size=size) != aux
        ):
            raise ValueError("Entropy layer mismatch")
    return {"index": i, "bytes": dst.stat().st_size, "sha256": tr.sha(dst), "corrections": count}


def pack(base, run, model, cache, inventory, parent, m, output, i, threads, plan):
    key = f"layer{i:02}"
    file = key + ".safetensors"
    src = model / file
    row = tr._read(run / "patches" / (key + ".json"))
    if m["layers"][i] != row["layer"]:
        raise ValueError("Inconsistent earlier allocation")
    header, packed = proj.raw_header(src)
    size = proj.AUX
    x, ids, scores, pooled, families, _, stats = build.inputs(base, run, i)
    if stats != row["input"]:
        raise ValueError("Fitting inputs changed")
    group = sorted(
        set(pooled.argsort(descending=True, stable=True)[: plan["common"]].tolist()).union(
            *families
        )
    )
    group = [e for e in group if (ids == e).any()]
    actual, quant = [], []
    raw = load_file(src)
    for role, k in zip((mixed.rec.GATE, mixed.rec.DOWN), tr.ROLES, strict=True):
        name = f"{tr.prep.PREFIX}{i}.mlp.{role}"
        actual.append(tr.prep.tensor(cache, inventory[name])[group].float())
        quant.append(mixed.iq.dequantize(raw[k][group], mixed.kinds(i)[k], threads=threads))
    down = parent_down = None
    if plan.get("ridge_top"):
        from scripts import qwen4_down_refit as refit

        ranked = pooled.argsort(descending=True, stable=True)[: plan["ridge_top"]].tolist()
        selected = set(group).intersection(ranked + families[2])
        down, fitted = refit.fit_layer(
            i, group, selected, actual, quant, raw["down"], x, ids, threads
        )
        parent_down = quant[1]
        quant[1] = mixed.iq.dequantize(down[group], mixed.kinds(i)["down"], threads=threads)
    if plan.get("entropy"):
        from scripts import qwen4_projection_iq as iq

        free_space(output, src.stat().st_size)
        streams = iq.compress(src, i, down=down)
        # Hold out 1 KiB for the safetensors header. Validate the actual file length too.
        size = src.stat().st_size - 1024 - sum(v.numel() for v in streams.values())
    limit = codec.capacity(packed, size=size)
    code_down = None
    if plan.get("code_down"):
        if families != row["families"]:
            raise ValueError("Specialist ranking changed")
        # build.inputs sorts by descending code-only fit mass, ties by expert id.
        if families[2] and limit >= alloc.NEURONS:
            code_down = families[2][0]
            if code_down not in group:
                raise ValueError("Top code specialist missing from sampled fit")
    control = prior.load_trace(base, i)
    validation = tuple(t[prior.N :] for t in control[:3])
    if len(validation[0]) != 8 * 128:
        raise ValueError("Expected the original eight selection windows")
    del control
    original = proj.decode(load_file(parent / file)["aux"], i)[1]
    if not set().union(*original.values()).issubset(group):
        raise ValueError("Missing a prior corrected expert")
    changes, details = trial(
        i,
        group,
        actual,
        quant,
        (x, ids, scores),
        limit,
        row["protected"],
        validation,
        original,
        repair=plan.get("entropy", False),
        code_down=code_down,
        parent_down=parent_down,
    )
    del actual, quant
    if down is not None:
        details["ridge_fit"] = {**fitted, "selected": sorted(selected)}
    if plan.get("code_down"):
        details["code_down"] = code_down
        if code_down is not None:
            addresses = changes["down"][0]
            protected = addresses[addresses // alloc.NEURONS == code_down] % alloc.NEURONS
            if not torch.equal(protected, torch.arange(alloc.NEURONS)):
                raise ValueError("Incomplete code down projection")
        if sum(details["counts"].values()) > limit:
            raise ValueError("Correction capacity exceeded")
    if details["use"] and plan.get("entropy"):
        frame = write_entropy(src, output / file, i, packed, changes, streams, size, down=down)
        details["iq_savings"] = sum(raw[k].numel() for k in tr.ROLES) - sum(
            v.numel() for v in streams.values()
        )
    elif details["use"]:
        frame = codec.write_layer(src, output / file, i, header, packed, changes)
    else:
        runtime._clone_file(parent / file, output / file)
        frame = m["layers"][i]
    return {**details, "fit": stats, "layer": frame, "capacity": limit, "group": group}


@torch.inference_mode()
def build_model(
    base,
    run,
    cache,
    output,
    pin,
    threads,
    entropy=False,
    calibration_pin=None,
    code_down=False,
    ridge_top=0,
):
    start = time.monotonic()
    if any(
        output.resolve().is_relative_to(p.resolve())
        for p in (base, cache, run / "distill", run / "patches", run / "output")
    ):
        raise ValueError("Use a new output outside the inputs")
    check._pin(cache / "sources.json", tr.SOURCE)
    check._pin(run / "traces/config.json", build.TRACE)
    inventory = tr._read(cache / "sources.json")["inventory"]
    parent = run / "distill/frozen"
    m = proj.load(parent, pin)
    model = runtime.load(base / "refined/study/frozen", tier.BASE)[0]
    plan = {**PLAN, "parent": pin, "format": "qwen4-neuron-allocation-v1"}
    if entropy:
        plan.update(entropy=True, common=112)
    if type(ridge_top) is not int or not 0 <= ridge_top <= plan["common"]:
        raise ValueError("Invalid number of recurrent down fits")
    if ridge_top:
        if not entropy or not calibration_pin:
            raise ValueError("Down refit needs a calibrated entropy parent")
        plan.update(ridge_top=ridge_top, ridge=2.0, validation_parent="unmodified-iq-v1")
    if code_down:
        if not entropy or not calibration_pin:
            raise ValueError("Code specialist comparison requires calibrated entropy control")
        plan["code_down"] = "v1"
    if calibration_pin:
        calibrated = proj.load(run / "output/frozen", calibration_pin)
        if calibrated["parent"] != pin or "calibration" not in calibrated:
            raise ValueError("Calibration parent mismatch")
        plan["calibration_pin"] = calibration_pin
    output.mkdir(exist_ok=True, parents=True)
    if code_down or ridge_top:
        free_space(output, tr._bytes(parent))
    folder = output / "frozen"
    folder.mkdir(exist_ok=True)
    recipe = output / "plan.json"
    if not recipe.exists():
        trace.write(recipe, plan)
    if tr._read(recipe) != plan:
        raise ValueError("Changed sparse recipe")
    if calibration_pin:
        dst = folder / "calibration.safetensors"
        if not dst.exists():
            runtime._clone_file(run / "output/frozen/calibration.safetensors", dst)
        check._pin(dst, calibrated["calibration"])
    for name in ("body", "ple", "tokenizer.json"):
        src = parent / name
        if (folder / name).exists():
            continue
        if src.is_dir():
            shutil.copytree(src, folder / name, copy_function=runtime._clone_file)
        else:
            runtime._clone_file(src, folder / name)
    rows = []
    for i in range(40):
        p = output / f"layer{i:02}.json"
        if not p.exists():
            data = pack(base, run, model, cache, inventory, parent, m, folder, i, threads, plan)
            trace.write(p, {**data, "plan": tr.sha(recipe)})
        row = tr._read(p)
        if row["plan"] != tr.sha(recipe) or row["layer"]["index"] != i:
            raise ValueError("Mismatched sparse stage")
        tr._verified(folder / f"layer{i:02}.safetensors", row["layer"])
        rows.append(row)
        print(
            "Neuron",
            i,
            row["use"],
            round(row["ratio"], 4),
            row["wins"],
            row["counts"],
            round(time.monotonic() - start, 2),
            flush=True,
        )
    chosen = [i for i, r in enumerate(rows) if r["use"]]
    if not chosen:
        raise ValueError("No improvement on local validation")
    spec = {
        **m,
        "parent": pin,
        "variant": "neuron-rans" if entropy else "neuron-mixed",
        "sparse_layers": chosen,
        "selection": tr.sha(recipe),
        "layers": [r["layer"] for r in rows],
    }
    if calibration_pin:
        spec["calibration"] = calibrated["calibration"]
    new_pin = trace.write(folder / "manifest.json", spec)
    proj.load(folder, new_pin)
    result = {
        "manifest_sha256": new_pin,
        "artifact_bytes": tr._bytes(folder),
        "layers": chosen,
        "neuron_corrections": sum(rows[i]["layer"]["corrections"] for i in chosen),
        "whole_corrections": sum(r["layer"]["corrections"] for r in rows if not r["use"]),
        "quality_passed": None,
        "promoted": False,
    }
    if entropy:
        result["iq_savings"] = sum(r.get("iq_savings", 0) for r in rows)
    if ridge_top:
        result["refitted_down"] = sum(rows[i]["ridge_fit"]["repaired"] for i in chosen)
    if code_down:
        result["protected_down"] = {
            str(i): rows[i]["code_down"] for i in chosen if rows[i]["code_down"] is not None
        }
    print(result, flush=True)
    return trace.write(output / "result.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "run", "cache", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--entropy", action="store_true")
    cli.add_argument("--calibration-pin")
    cli.add_argument("--code-down", action="store_true")
    cli.add_argument("--ridge-top", type=int, default=0)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(build_model(**vars(args)))
