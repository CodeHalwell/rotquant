"""Compare equal-byte expert fits on the first decoder block, using calibration only."""

import argparse
import gc
from pathlib import Path

import torch

from rotquant import qwen4_qat as qat
from scripts import qwen4_source_train as tr

# Keep the eighth window independent of both fitting and rounding-state selection.
TRIALS = (
    ("ptq", 0, False, False),
    ("fixed_qat", 4, False, False),
    ("learned_qat", 4, True, False),
    ("routed_qat", 4, True, True),
    ("longer_qat", 16, True, False),
)
EXTENDED = (
    ("fixed_16", 16, False, False),
    ("fixed_32", 32, False, False),
    ("learned_32", 32, True, False),
)


def examples(x, ids, scores, size, *, cycle):
    values, counts = tr.routed_examples(x, ids, scores, size)
    if cycle:
        # For cold experts with no dispatches, retain the common fallback.
        # For active ones, cycle real examples in routing-score order.
        length = torch.where(counts > 0, counts, size).clamp_max(size)
        idx = torch.arange(size, device=x.device)[None] % length[:, None]
        values = values.gather(1, idx[..., None].expand_as(values))
    return values, int(counts.clamp_max(size).sum()), int((counts == 0).sum())


def compare(mlp, plan, signals, steps, learn, cycle):
    x, ids, scores = signals
    train, dispatched, cold = examples(x[:768], ids[:768], scores[:768], 32, cycle=cycle)
    dev, selected, unobserved = examples(x[768:896], ids[768:896], scores[768:896], 16, cycle=cycle)
    gates, downs = [], []
    group = plan["group_size"]
    roles = plan["roles"]
    for i in range(0, 256, 8):
        s = slice(i, i + 8)
        g, d, _ = qat.fit_pair(
            mlp["experts.gate_up_proj"][s],
            mlp["experts.down_proj"][s],
            train[s],
            dev_x=dev[s],
            steps=steps,
            seed=i,
            learn_rotation=learn,
            gate_fraction=roles["gate_up"]["ternary_fraction"],
            down_fraction=roles["down"]["ternary_fraction"],
            group_size=group,
        )
        gates.extend(g)
        downs.extend(d)
    weights = {}
    for role, frames in zip(tr.ROLES, (gates, downs), strict=True):
        spec = roles[role]
        stack = tr._stack(frames, spec["frame_bytes"])
        weights["experts." + role + "_proj"] = tr._restore(stack, spec, group)
    with torch.no_grad():
        y = tr.Original(weights)(x[896:], ids[896:], scores[896:])
    return y, {
        "steps": steps,
        "learned_rotation": learn,
        "cycle_routes": cycle,
        "expert_bytes": sum(map(len, gates)) + sum(map(len, downs)),
        "train_distinct_routed_slots": dispatched,
        "selection_distinct_routed_slots": selected,
        "no_train_routes": cold,
        "no_selection_routes": unobserved,
    }


def run(cache, output, *, extended=False):
    source = tr.Source(cache)
    if source.digest != tr.SOURCE:
        raise ValueError("Unexpected Qwen4 source")
    plan = tr.budgeter.plan(tr.budgeter.inventory(cache=cache), budget=11_000_000_000, mode="sign")
    docs, hidden = source.inputs("calibration")
    if len(docs) != 8 or any(len(doc) != 128 for doc in docs):
        raise ValueError("Expected eight original calibration documents")
    output.mkdir(parents=True)
    with torch.no_grad():
        layer, mlp = source.load(0)
        router, fixed = tr.protected(mlp)
        _, signals = tr.advance(layer, docs, hidden, router)
        target = tr.Original(mlp)(*(x[896:] for x in signals))
    del layer, hidden, router, fixed
    runs = {}
    trials = EXTENDED if extended else TRIALS
    for label, steps, learn, cycle in trials:
        y, detail = compare(mlp, plan, signals, steps, learn, cycle)
        if detail["expert_bytes"] * 40 != plan["routed_bytes"]:
            raise ValueError("Unequal code budget")
        error = (y - target).double().square().sum() / target.double().square().sum()
        runs[label] = {**detail, "routed_output_nmse": float(error)}
        tr.write(output / (label + ".json"), runs[label])
        print(label, runs[label], flush=True)
        del y
        gc.collect()
    return tr.write(
        output / "report.json",
        {
            "format": "rotquant-qwen4-routed-development-v1",
            "source_sha256": source.digest,
            "layer_index": 0,
            "experts": 256,
            "split": "calibration",
            "windows": {"fit": 6, "selection": 1, "comparison": 1},
            "device": torch.cuda.get_device_name(),
            "trials": runs,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--extended", action="store_true", help="Compare 16 and 32 steps")
    print(run(**vars(p.parse_args())))
