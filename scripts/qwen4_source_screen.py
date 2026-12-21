"""Development-only CPU sensitivity screen for direct Qwen4 checkpoints.

Vary the gain of the routed branch alone, and the final logit scale. All
arms keep the same shared FFN and use independent, endogenous top-eight routes.
The model on disk is never modified. These are diagnostic interventions.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from rotquant.moe_cuda import route, shared
from scripts import qwen4_batched as batched
from scripts import qwen4_recovery_blind as blind
from scripts import qwen4_source_train as tr
from scripts.qwen4_full_context import finish


def windows(records, start=16, count=16):
    rows = json.loads(Path(records).read_bytes())
    blind._data()._validate(rows, "dev")
    if start < 16 or count < 1 or start + count > len(rows):
        raise ValueError("Select only the final 48 development windows")
    return torch.tensor([r["ids"] for r in rows[start : start + count]])


def body_and_table(model, m, tokens):
    body = tr.budgeter.load_body(model / "body", m["body"]["manifest_sha256"], device="cpu")
    table = tr.ple.load_table(model / "ple", m["ple"]["manifest_sha256"])
    prefix = "layers.1."
    buffers = {
        k.removeprefix(prefix): w
        for k, w in body.items()
        if k.startswith(prefix + "ple.") and w.dtype == torch.long
    }
    ids = tr.prep.ple_rows(m["config"], 1, buffers, tokens.tolist())
    return body, {"ple_row_ids": ids, "ple_row_weights": table(ids)}


def unpack(model, m, index, *, native_threads=None):
    """Read one verified layer, optionally using the native CPU decoder."""
    frames = load_file(model / f"layer{index:02}.safetensors")
    if set(frames) != set(tr.PROTECTED + tr.ROLES) or any(
        frames[k].dtype != torch.bfloat16 for k in tr.PROTECTED
    ):
        raise ValueError("Missing Qwen4 weights")
    roles = tr._roles(m["plan"], m.get("allocation"), index)
    result = {key: frames[key] for key in tr.PROTECTED}
    for role in tr.ROLES:
        args = frames[role], roles[role], m["plan"]["group_size"]
        if native_threads is None:
            projection = tr._restore(*args, device="cpu")
        else:
            from rotquant import qwen4_cpu

            projection = qwen4_cpu.restore(*args, threads=native_threads)
        result[f"experts.{role}_proj"] = projection
    return result


def layer_state(body, index, table):
    prefix = f"layers.{index}."
    state = {k.removeprefix(prefix): w for k, w in body.items() if k.startswith(prefix)}
    if index == 1:
        state.update(table)
    return state


def final_state(body):
    return {
        k: w.float()
        for k, w in body.items()
        if k.startswith("hyper_connection_mixer.") or k == "lm_head.weight"
    }


def advance(layer, mlp, tokens, hidden, gain=1.0, *, batch=8):
    router = mlp["gate.weight"].float()
    fixed = [mlp[key].float() for key in tr.SHARED]
    experts = batched._DeviceOriginal(mlp, "cpu")
    routes, weights = [], []

    def callback(x):
        ids, scores = route(x, router)
        routes.append(ids)
        weights.append(scores)
        return experts(x, ids, scores) * gain + shared(x, fixed)

    outputs = [
        layer(h, t, callback) for h, t in zip(hidden.split(batch), tokens.split(batch), strict=True)
    ]
    out = torch.cat(outputs)
    ids, scores = torch.cat(routes), torch.cat(weights)
    if (
        not torch.isfinite(out).all()
        or ids.shape != (tokens.numel(), 8)
        or not torch.isfinite(scores).all()
    ):
        raise ValueError("Invalid replay")
    return out, (ids, scores)


@torch.inference_mode()
def screen(model, manifest_sha256, records, output, *, start=16, count=16):
    tokens = windows(records, start, count)
    m = tr.verify(model, manifest_sha256)
    cfg = m["config"]
    output.mkdir(parents=True)
    t = time.monotonic()
    body, table = body_and_table(model, m, tokens)
    first = body.pop("embed_tokens.weight")[tokens].float().repeat(1, 1, cfg["hc_count"])
    states = {g: first for g in (1.0, 0.9, 1.1, 1.2, 1.35)}
    print("body", round(time.monotonic() - t, 2), flush=True)
    for i in range(40):
        layer = batched.make_layer(cfg, i, layer_state(body, i, table), device="cpu")
        mlp = unpack(model, m, i)
        for g, h in states.items():
            states[g], _ = advance(layer, mlp, tokens, h, g)
        del layer, mlp
        print(i, round(time.monotonic() - t, 2), flush=True)
    tail = final_state(body)
    results = {}
    scales = (0.8, 0.9, 1.0, 1.1, 1.2)
    for g, h in states.items():
        losses = []
        for doc, x in zip(tokens, h, strict=True):
            z = finish(cfg, tail, x, device="cpu")[:-1]
            losses.append(
                torch.stack([F.cross_entropy(z * k, doc[1:], reduction="none") for k in scales])
            )
        loss = torch.stack(losses)
        if not torch.isfinite(loss).all():
            raise ValueError("Invalid logit scale comparison")
        save_file({"nll": loss, "tokens": tokens}, output / f"gain{g}.safetensors")
        results[str(g)] = {
            str(s): math.exp(nll)
            for s, nll in zip(scales, loss.double().mean((0, 2)).tolist(), strict=True)
        }
        print(g, results[str(g)], flush=True)
    return tr.write(
        output / "summary.json",
        {
            "manifest_sha256": manifest_sha256,
            "dev_sha256": blind.RECORDS["dev"],
            "start": start,
            "documents": count,
            "ppl_by_routed_gain_then_logit_gain": results,
            "quality_passed": None,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "records", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--start", type=int, default=16)
    p.add_argument("--count", type=int, default=16)
    print(screen(**vars(p.parse_args())))
