"""Local assignment and scale recovery for selected Qwen3.5-4B projections.

Use the original FP16 layer's input and output as the teacher. Never expose
the document selection set or the held-out text to this optimiser.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

from rotquant.ternary import TernaryConfig, TernaryLinear
from rotquant.trits import TritLinear
from scripts.qwen35_hybrid import EMBED, provenance, rank, require, runtime
from scripts.qwen35_mixed_budget import digest, read
from scripts.qwen35_mixed_eval import forward_layer, prepare_layer
from scripts.run_qwen35_mixed import DATA, DATA_HASH, SOURCE_HASH, write


def fit(module, train, valid, *, steps=8, blocks=(128, 512), seed=0):
    if train.ndim != 2 or valid.ndim != 2 or not len(train) or not len(valid) or steps <= 0:
        raise ValueError("expected nonempty recovery and validation inputs and positive step count")
    device = train.device
    with torch.no_grad():
        y = module(train).float()
        z = module(valid).float()
        train, valid = train.float(), valid.float()

    def nmse(predicted, target):
        return F.mse_loss(predicted, target) / target.square().mean().clamp_min(1e-12)

    choices = []
    for block in dict.fromkeys(math.gcd(b, module.in_features) for b in blocks):
        for sign in (seed, seed + 1):
            student = TernaryLinear(module, TernaryConfig(rotation_block=block, seed=sign))
            with torch.no_grad():
                score = nmse(student(valid), z).item()
            choices.append((score, block, sign))
            del student
    original, block, sign = min(choices)
    student = TernaryLinear(module, TernaryConfig(rotation_block=block, seed=sign))
    opt = torch.optim.Adam(
        [
            {"params": [student.latent_weight], "lr": 0.00012},
            {"params": [student.log_scales], "lr": 0.006},
        ],
        foreach=False,
    )
    best_step = 0
    best = original
    trace = [original]
    with torch.no_grad():
        best_model = student.to_quant_linear().cpu()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        idx = torch.arange((step - 1) * 256, step * 256, device=device) % len(train)
        loss = nmse(student(train[idx]), y[idx])
        if not torch.isfinite(loss):
            raise ValueError("non-finite teacher loss")
        loss.backward()
        opt.step()
        with torch.no_grad():
            val = nmse(student(valid), z).item()
            trace.append(val)
            if val < best:
                best_step, best = step, val
                best_model = student.to_quant_linear().cpu()
    compact = TritLinear.from_quant_linear(best_model, dtype=module.weight.dtype)
    with torch.no_grad():
        actual = nmse(compact(valid.cpu()), z.cpu()).item()
        if not math.isfinite(actual) or abs(actual - best) > 1e-4:
            raise ValueError("repacked student did not reproduce validation loss")
    return compact, {
        "initial": original,
        "selected": best,
        "step": best_step,
        "block": block,
        "seed": sign,
        "options": choices,
        "trace": trace,
        "reloaded": actual,
    }


def run(args):
    torch.set_num_threads(4)
    require(args.root / DATA, DATA_HASH)
    require(args.source, SOURCE_HASH)
    docs = json.loads(read(args.root / DATA))["documents"]
    s = json.loads(read(args.selection))
    inputs = provenance(args.source)
    indexed = json.loads(read(args.selection.parent / "screen-index.json"))
    require(args.selection, indexed[args.selection.name])
    if s["inputs"] != inputs or s["winner"] != rank(s["scores"], s["plans"], docs["selection"])[0]:
        raise ValueError("invalid selection for recovery")
    sources = s["plans"][s["winner"]]["sources"]
    targets = {name for name, donor in sources.items() if donor in ("bits", "random")}
    if not targets:
        raise ValueError("no candidate projection found")
    config = Qwen3_5TextConfig(
        **json.loads(read(args.source.parent / "config.json"))["text_config"]
    )
    config._attn_implementation = "sdpa"
    args.output.mkdir(exist_ok=False, parents=True)
    report = {
        "source": SOURCE_HASH,
        "inputs": inputs,
        "runtime": runtime(args.device),
        "train_rows": [x["source_row"] for x in docs["recovery_train"][:2]],
        "validation_rows": [x["source_row"] for x in docs["recovery_validation"][:1]],
        "data": DATA_HASH,
        "selection": digest(args.selection),
        "train": "recovery_train",
        "validation": "recovery_validation",
        "steps": args.steps,
        "layers": {},
    }
    with safe_open(args.source, framework="pt") as fh:
        ids = torch.tensor(
            [x["input_ids"] for x in docs["recovery_train"][:2] + docs["recovery_validation"][:1]]
        )
        x = fh.get_tensor(EMBED)[ids].to(args.device)
        rotary = Qwen3_5TextRotaryEmbedding(config).to(args.device)
        for i in range(config.num_hidden_layers):
            prefix = f"model.language_model.layers.{i}."
            names = sorted(n for n in targets if n.startswith(prefix))
            layer = prepare_layer(config, i, fh.get_tensor, {}, args.device)
            states = {}
            handles = []
            for name in names:

                def capture(mod, inputs, name=name, states=states):
                    states[name] = inputs[0].detach().reshape(len(ids), ids.shape[1], -1).clone()

                handles.append(
                    layer.get_submodule(name[len(prefix) :]).register_forward_pre_hook(capture)
                )
            with torch.no_grad():
                x = forward_layer(layer, rotary, x, len(x))
            for handle in handles:
                handle.remove()
            for name in names:
                module = layer.get_submodule(name[len(prefix) :])
                compact, stats = fit(
                    module, states[name][:-1].flatten(0, 1), states[name][-1], steps=args.steps
                )
                out = args.output / (name + ".safetensors")
                save_file(compact.state_dict(), out)
                report["layers"][name] = dict(
                    stats, bytes=compact.blocks.nbytes, sha256=digest(out), width=module.in_features
                )
                print(name, stats["initial"], stats["selected"], stats["step"], flush=True)
            del layer
    if set(report["layers"]) != targets:
        raise ValueError("incomplete ternary recovery")
    write(args.output / "recovery.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "selection", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    run(p.parse_args())
