"""Allocate Qwen4 ternary rows across layers using only development observations.

The offline path is an extrapolation from a single measured precision. Supply
--cache to measure PTQ sensitivity on the original BF16 calibration trajectory.
Both paths preserve the uniform reference plan and the runtime's rectangular
expert frames. Neither reads confirmation files or claims a perplexity win.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from scripts import qwen4_source_budget as b
from scripts.optimise_qwen4_prefix import write

FORMAT = "rotquant-qwen4-source-allocation-v1"
MANIFEST = "1b0494075aef2d959d3e6b0ae648b386870fde5caa684c9768b0a71bb115b931"
# SHA-256 of the concatenated trial11/layer00..39.json bytes, then of the
# reduced four-fold observations. A model manifest alone does not pin sidecars.
OBSERVATIONS = "c0e562e33ed916111ac79e19bdb7cb43efa781e7d95c130420d27c62a3fd92d3"
FOLDS = "43a583db766fc7ee72ee29fae4a75758f3ac1fd72f262977ba5a53ae85e80d8d"
REFERENCE = "7e923a3c536de8e84e751376c9a5e1a8bb87189adbaa532961880efab777d444"
LIMIT = 11_000_000_000
LAYERS = 40
EXPERTS = 256


def _read(path, digest=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError("Expected a small regular JSON file")
    data = path.read_bytes()
    if digest is not None and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected file digest")
    return json.loads(data, object_pairs_hook=b.audit_model._unique), data


def _history(run, manifest_sha256):
    if manifest_sha256 != MANIFEST:
        raise ValueError("Expected the original trial11 manifest pin")
    manifest, _ = _read(run / "model" / "manifest.json", manifest_sha256)
    folds = []
    checksum = hashlib.sha256()
    for i, layer in enumerate(manifest["layers"]):
        row, data = _read(run / f"layer{i:02}.json")
        checksum.update(data)
        errors = [record["best_nmse"] for record in row["measurements"]]
        if (
            len(errors) != EXPERTS
            or not all(math.isfinite(x) and x >= 0 for x in errors)
            or any(row[k] != v for k, v in layer.items())
            or not math.isclose(math.fsum(errors) / EXPERTS, layer["selected_nmse"], rel_tol=1e-12)
        ):
            raise ValueError("Inconsistent development observations")
        folds.append([math.fsum(errors[j::4]) / (EXPERTS // 4) for j in range(4)])
    if checksum.hexdigest() != OBSERVATIONS or b._digest(folds) != FOLDS:
        raise ValueError("Development observations changed")
    return manifest["plan"], folds


def _uniform(plan, budget):
    if type(budget) is not int or not 10_000_000_000 <= budget <= LIMIT:
        raise ValueError("Expected a decimal budget between 10 GB and 11 GB")
    remaining = budget - sum(plan["fixed_bytes"].values())
    routed, roles = b._allocation(remaining, plan["group_size"], 0.25)
    return dict(
        plan,
        budget_bytes=budget,
        roles=roles,
        projected_bytes=budget - remaining + routed,
        slack_bytes=remaining - routed,
        routed_bytes=routed,
        routed_bpw=8 * routed / b.ROUTED,
        max_routed_bpw=8 * remaining / b.ROUTED,
    )


def _choices(plan):
    """Trade 80 gate/up and 160 down rows at once. Both shift by 7.8125pp."""
    result = []
    for step in (0, -1, 1):
        roles = {}
        for name, (rows, width) in b.ROLES.items():
            count = plan["roles"][name]["ternary_rows"] + step * (rows * 5 // 64)
            fraction = count / rows
            roles[name] = {
                "shape": [rows, width],
                "ternary_rows": count,
                "ternary_fraction": fraction,
                "frame_bytes": b.packed_nbytes(
                    rows, width, ternary_fraction=fraction, group_size=plan["group_size"]
                ),
            }
        result.append(roles)
    return result


def _cost(roles):
    return EXPERTS * sum(spec["frame_bytes"] for spec in roles.values())


def _solve(costs, changes, cap):
    """Exact multiple-choice knapsack. Minimise sum of worst paired layer changes.

    The first option is the equal-rate control. Costs are exact integral bytes.
    Only a few distinct totals exist on this grid. Prefer fewer changes on ties.
    """
    states = {0: (0.0, 0, ())}
    for layer in changes:
        updated = {}
        for spent, (loss, count, path) in states.items():
            for j, (price, change) in enumerate(zip(costs, layer, strict=True)):
                total = spent + price
                if total > cap:
                    continue
                item = (loss + max(change), count + (j != 0), path + (j,))
                if total not in updated or item < updated[total]:
                    updated[total] = item
        states = updated
    if not states:
        raise ValueError("Infeasible allocation")
    return min(states.values())


def _paired(scores):
    if type(scores) is not list or len(scores) != LAYERS:
        raise ValueError("Expected complete routed development scores")
    changes = []
    for layer in scores:
        if (
            type(layer) is not list
            or len(layer) != 3
            or any(type(pair) is not list or len(pair) != 2 for pair in layer)
            or any(
                type(x) is not float or not math.isfinite(x) or x < 0
                for pair in layer
                for x in pair
            )
        ):
            raise ValueError("Invalid routed development scores")
        changes.append([[x - y for x, y in zip(pair, layer[0], strict=True)] for pair in layer])
    return changes


def _crosscheck(costs, changes, cap):
    """Fit without one expert fold (or routed window), then score that group."""
    result = []
    for k in range(len(changes[0][0])):
        other = [[v[:k] + v[k + 1 :] for v in layer] for layer in changes]
        _, _, path = _solve(costs, other, cap)
        result.append(math.fsum(changes[i][j][k] for i, j in enumerate(path)) / LAYERS)
    return result


def _proposal(plan, folds, scores):
    cap = plan["budget_bytes"]
    if (
        b._digest(_uniform(plan, LIMIT)) != REFERENCE
        or b._digest(_uniform(plan, cap)) != b._digest(plan)
        or b._digest(folds) != FOLDS
    ):
        raise ValueError("Expected trial11 sign-table settings and pinned development folds")
    choices = _choices(plan)
    costs = list(map(_cost, choices))
    fixed = sum(plan["fixed_bytes"].values())
    # One point cannot identify a slope. Show this as a rate-distortion proxy
    # only. A measured run replaces the slope assumption with actual deltas.
    log_slopes = [-2 * 8 * (x - costs[0]) * LAYERS / b.ROUTED for x in costs]
    proxy = [[[v * (2**s - 1) for v in fold] for s in log_slopes] for fold in folds]
    changes = proxy if scores is None else _paired(scores)
    loss, count, path = _solve(costs, changes, cap - fixed)
    layers = [
        {"index": i, "roles": {k: v.copy() for k, v in choices[j].items()}}
        for i, j in enumerate(path)
    ]
    routed = sum(_cost(layer["roles"]) for layer in layers)
    deltas = [changes[i][j] for i, j in enumerate(path)]
    if routed + fixed > cap or loss > 0 or len(path) != LAYERS:
        raise ValueError("Allocation worse than uniform or exceeds budget")
    return {
        "format": FORMAT,
        "split": "calibration",
        "status": "proposal",
        "manifest_sha256": MANIFEST,
        "observations_sha256": OBSERVATIONS,
        "uniform_plan_sha256": b._digest(plan),
        "budget_bytes": cap,
        "projected_bytes": routed + fixed,
        "routed_bytes": routed,
        "artifact_bytes": None,
        "quality_passed": None,
        "promoted": False,
        "criterion": "expert_nmse_proxy" if scores is None else "routed_ptq_nmse",
        "expert_folds": folds,
        "routed_scores": scores,
        "changed_layers": count,
        "worst_mean_delta": loss / LAYERS,
        "leave_one_group_out_mean_delta": _crosscheck(costs, changes, cap - fixed),
        "historical_proxy_worst_mean_delta": math.fsum(max(proxy[i][j]) for i, j in enumerate(path))
        / LAYERS,
        "mean_delta_by_scenario": [math.fsum(row) / LAYERS for row in zip(*deltas, strict=True)],
        "layers": layers,
    }


def validate(allocation, plan):
    """Re-solve against the trainer's independently computed reference plan."""
    if not isinstance(allocation, dict) or allocation.get("format") != FORMAT:
        raise ValueError("Invalid allocation format")
    expected = _proposal(plan, allocation.get("expert_folds"), allocation.get("routed_scores"))
    if b._digest(allocation) != b._digest(expected):
        raise ValueError("Invalid allocation or budget mismatch")
    return allocation


def load(path, digest, plan):
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("Allocation digest required")
    allocation, raw = _read(Path(path), digest)
    # The trainer embeds this document and checks its byte digest on reload.
    if raw != (json.dumps(allocation, indent=2, allow_nan=False) + "\n").encode():
        raise ValueError("Use the original allocation file without reformatting")
    return validate(allocation, plan)


def _packed(mlp, train, index, roles, group_size):
    from scripts import qwen4_source_train as tr

    frames = {"gate_up": [], "down": []}
    for start in range(0, EXPERTS, 8):
        group = slice(start, start + 8)
        gate, down, _ = tr.qat.fit_pair(
            mlp["experts.gate_up_proj"][group],
            mlp["experts.down_proj"][group],
            train[group],
            # No rounding-state search at step zero. Keep even the codec's
            # self-check entirely within fitting data.
            dev_x=train[group, :1],
            steps=0,
            seed=index * EXPERTS + start,
            learn_rotation=False,
            group_size=group_size,
            gate_fraction=roles["gate_up"]["ternary_fraction"],
            down_fraction=roles["down"]["ternary_fraction"],
        )
        frames["gate_up"].extend(gate)
        frames["down"].extend(down)
    decoded = {}
    for role, records in frames.items():
        spec = roles[role]
        stack = tr._stack(records, spec["frame_bytes"])
        decoded[f"experts.{role}_proj"] = tr._restore(stack, spec, group_size, device=train.device)
    return tr.batched._DeviceOriginal(decoded, train.device)


@torch.no_grad()
def _measure(mlp, x, ids, scores, index, choices, group_size):
    from scripts import qwen4_source_train as tr

    if (
        x.ndim != 2
        or len(x) != 1024
        or ids.shape != (1024, 8)
        or scores.shape != ids.shape
        or ids.dtype != torch.long
        or (ids < 0).any()
        or (ids >= EXPERTS).any()
        or (ids.sort(dim=1).values.diff(dim=1) == 0).any()
        or (scores < 0).any()
        or not torch.allclose(scores.sum(1), torch.ones_like(scores[:, 0]), atol=1e-5)
    ):
        raise ValueError("Invalid calibration routing trace")
    train, _ = tr.routed_examples(x[:768], ids[:768], scores[:768], 32)
    # Compare the *sum* of all eight routed expert outputs, preserving
    # normalised teacher weights and interactions between expert errors.
    args = x[768:], ids[768:], scores[768:]
    target = tr.batched._DeviceOriginal(mlp, x.device)(*args).double()
    energy = target.reshape(2, -1).square().sum(1)
    if not torch.isfinite(energy).all() or (energy <= 0).any():
        raise ValueError("Missing teacher output energy")
    measured = []
    for roles in choices:
        result = _packed(mlp, train, index, roles, group_size)(*args)
        errors = (result - target).reshape(2, -1).square().sum(1) / energy
        if not torch.isfinite(errors).all():
            raise ValueError("Invalid routed calibration error")
        measured.append(errors.tolist())
    return measured


def _probe(cache, plan):
    from scripts import qwen4_source_train as tr

    source = tr.Source(cache)
    if source.digest != tr.SOURCE or source.layers != LAYERS:
        raise ValueError("Expected the pinned Qwen4 BF16 calibration cache")
    docs, hidden = source.inputs("calibration")
    if len(docs) != 8 or any(len(doc) != 128 for doc in docs):
        raise ValueError("Expected eight 128-token calibration windows")
    scores = []
    choices = _choices(plan)
    for index in range(LAYERS):
        layer, mlp = source.load(index)
        with torch.no_grad():
            hidden, (x, ids, weights, _) = tr.advance(
                layer, docs, hidden, *tr.protected(mlp), tr.Original(mlp)
            )
        del layer
        result = _measure(mlp, x, ids, weights, index, choices, plan["group_size"])
        scores.append(result)
        print("Measured routed block", index, result, flush=True)
        del mlp
    return scores


def allocate(run, *, manifest_sha256, budget=LIMIT, cache=None):
    original, folds = _history(Path(run), manifest_sha256)
    plan = _uniform(original, budget)
    scores = None if cache is None else _probe(Path(cache), plan)
    return validate(_proposal(plan, folds, scores), plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--cache", type=Path, help="Optional complete BF16 cache on a CUDA host")
    parser.add_argument("--budget", type=int, default=LIMIT)
    parser.add_argument("--output", type=Path, required=True)
    options = vars(parser.parse_args())
    output = options.pop("output")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if any(
        output.resolve().is_relative_to(path.resolve())
        for path in (options["run"], options["cache"])
        if path
    ):
        raise ValueError("Keep the allocation outside the reference and BF16 folders")
    print(write(output, allocate(**options)))
