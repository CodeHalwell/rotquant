"""Fixed-byte IQ calibration study on 12 experts, isolated from model selection.

The 22-window arm appends only dev 0:16 to the original six calibration
windows. Compare all arms on dev 16:48 at the original teacher dispatches.
Never change existing weights, the frozen profile or its evaluation.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_ablation as ablation
from scripts import qwen4_matched_experts as expert
from scripts import qwen4_matched_qat as qat
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_source_train as tr

COUNT = 32


def partition(signals):
    if len(signals) != 3 or any(len(v) != 56 * 128 for v in signals):
        raise ValueError("Expected eight calibration and 48 development windows")
    fit = tuple(torch.cat((v[:768], v[1024 : 24 * 128])) for v in signals[:2])
    return fit, tuple(v[24 * 128 :] for v in signals)


def shrink(moment, prior, counts, strength=64):
    """Use a common input distribution as a prior for rarely dispatched channels."""
    if (
        moment.ndim != 2
        or prior.shape != moment.shape[1:]
        or counts.shape != moment.shape[:1]
        or not strength > 0
        or (counts < 0).any()
        or (moment < 0).any()
        or (prior < 0).any()
        or not torch.isfinite(prior).all()
        or not torch.isfinite(moment).all()
        or not torch.isfinite(counts).all()
        or prior.sum() <= 0
    ):
        raise ValueError("Invalid second moments or counts")
    return torch.lerp(prior.expand_as(moment), moment, (counts / (counts + strength))[:, None])


def _layer(cache, run, row, inventory, threads):
    i = row["layer"]
    signals, info = qat.trace(run / "traces", i)
    sample = qat.sample(signals)[0]
    if info["sha256"] != row["trace_sha256"] or sample.tolist() != row["expert_ids"]:
        raise ValueError("Mismatched diagnostic sample")
    (x, ids), test = partition(signals)
    prefix = f"{tr.prep.PREFIX}{i}.mlp.experts."
    full = tr.prep.tensor(cache, inventory[prefix + "gate_up_proj"])
    teacher = [full[sample].float()]
    six, _ = mixed.importance(signals[0][:768], signals[1][:768], full)
    more, counts = mixed.importance(x, ids, full)
    del full
    teacher.append(tr.prep.tensor(cache, inventory[prefix + "down_proj"])[sample].float())
    prior = x.square().mean(0)
    active = torch.isin(sample, test[1])
    if not active.any():
        raise ValueError("No development traffic")

    def score(bank):
        return qat.score(
            test, sample[active], [v[active] for v in teacher], [v[active] for v in bank]
        )

    def encode(moment):
        out = []
        for k, w in zip(tr.ROLES, teacher, strict=True):
            fmt = mixed.kinds(i)[k]
            raw = mixed.iq.quantize(w, fmt, moment[k][sample], threads=threads)
            if raw.shape[1:] != mixed.shapes(i)[k][1:]:
                raise ValueError("Unexpected encoded size")
            out.append(mixed.iq.dequantize(raw, fmt, threads=threads))
        return out

    direct, _ = ablation._iq(run, i, info["sha256"], sample, threads)
    reproduced = encode(six)
    if not all(torch.equal(a, b) for a, b in zip(direct, reproduced, strict=True)):
        raise ValueError("Six-window control failed to reproduce original IQ weights")
    wider = encode(more)
    shrunk = encode({"gate_up": shrink(more["gate_up"], prior, counts), "down": more["down"]})
    banks = {
        "six": direct,
        "uniform": encode({k: torch.ones_like(v) for k, v in six.items()}),
        "22": wider,
        "22_gate_only": (wider[0], direct[1]),
        "22_down_only": (direct[0], wider[1]),
        "22_shrink_gate": shrunk,
    }
    results = {key: score(bank) for key, bank in banks.items()}
    for key in ("iq", "published"):
        original = row["scores"][key]["windows"]["output"]
        tail = {k: v[16:] for k, v in original.items()}
        if key == "iq":
            for k, v in tail.items():
                if not np.allclose(results["six"][k], v, rtol=1e-6, atol=0):
                    raise ValueError("Six-window dispatch score changed")
        else:
            results[key] = tail
    return {
        "layer": i,
        "expert_ids": sample.tolist(),
        "seen": sample[active].tolist(),
        "fit_dispatches_22": counts[sample].tolist(),
        "scores": results,
    }


def summary(layers):
    totals = {
        arm: {
            k: np.sum([v["scores"][arm][k] for v in layers], axis=0).tolist()
            for k in ("window_squared_error", "window_energy")
        }
        for arm in layers[0]["scores"]
    }
    return {
        arm: {
            "nmse": math.fsum(row["window_squared_error"]) / math.fsum(row["window_energy"]),
            "vs_six": ablation._paired(totals["six"], row, documents=COUNT),
            "vs_published": ablation._paired(totals["published"], row, documents=COUNT),
        }
        for arm, row in totals.items()
    }


@torch.inference_mode()
def compare(cache, run, expert_pin, output, threads=4):
    if output.exists() or output.is_symlink() or output.resolve().parent != run.resolve():
        raise ValueError("Choose a new file in the study folder")
    previous = expert._read(run / "published-experts.json", expert_pin)
    if (
        previous["source"] != tr.SOURCE
        or previous["records"] != mixed.stream.RECORDS
        or previous["split"] != "development"
        or previous["windows"] != [0, 48]
        or previous["published_manifest_sha256"] != expert.hybrid.PIN
        or [r["layer"] for r in previous["layers"]] != list(qat.LAYERS)
        or tr.sha(cache / "sources.json") != tr.SOURCE
    ):
        raise ValueError("Unexpected development protocol")
    inventory = mixed.budget.inventory(cache=cache)
    layers = []
    for row in previous["layers"]:
        layer = _layer(cache, run, row, inventory, threads)
        layers.append(layer)
        print(
            "Layer", row["layer"], {k: v["nmse"] for k, v in summary([layer]).items()}, flush=True
        )
    return trace.write(
        output,
        {
            "format": "qwen4-matched-importance-v1",
            "source": tr.SOURCE,
            "published_control_sha256": expert_pin,
            "split": "development",
            "fit_calibration": [0, 6],
            "extra_fit_dev": [0, 16],
            "score_dev": [16, 48],
            "paired_windows": COUNT,
            "bootstrap": {"draws": 5000, "seed": 17},
            "shrinkage_prior_count": 64,
            "all_six_window_controls_reproduced": True,
            "layers": layers,
            "summary": summary(layers),
            "quality_passed": None,
            "promoted": False,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "run", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--expert-pin", required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(compare(**vars(args)))
