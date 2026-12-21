"""Stream the pinned FP32 teacher, keeping training traces separate from every scored window."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_confirm as confirm
from scripts import qwen4_fresh as fresh
from scripts.optimise_qwen4_full import _state
from scripts.optimise_qwen4_prefix import Original, Source, advance, protected, sha, write
from scripts.qwen4_full_context import finish
from scripts.qwen4_windows import SOURCE

TRAIN = 20
WIDTH = 128
LAYERS = 40
PROBES = (869, 883)


def records(folder):
    original = json.loads((folder / "records.json").read_bytes())
    extra = json.loads((folder / "extra.json").read_bytes())
    confirm._validate(original, extra)
    new = fresh.load(folder / "fresh.json")
    fresh.validate(new, original + extra)
    fitting = original[:8] + new[:16]
    scoring = original[8:] + extra + new[16:]
    if any(d["split"] != "calibration" for d in fitting) or any(
        d["split"] != "test" for d in scoring
    ):
        raise ValueError("Unexpected calibration/test split")
    return fitting, scoring


def expanded_source(cache, rows, *, verify_ple=False):
    source = Source(cache)
    if source.digest != SOURCE:
        raise ValueError("Expected the previous Qwen4 text source")
    inventory = source.metadata["inventory"]
    prefix = prep.PREFIX + "1."
    buffers = {
        name.removeprefix(prefix): prep.tensor(cache, spec)
        for name, spec in inventory.items()
        if name.startswith(prefix + "ple.") and spec["dtype"] == "I64"
    }
    docs = [r["ids"] for r in rows]
    ids = torch.tensor(docs).unique(sorted=True)
    ple = prep.ple_rows(source.config, 1, buffers, docs)
    source.records = rows
    source.rows = {
        "ids": ids,
        "embeddings": prep.tensor(cache, inventory[prep.EMBED])[ids],
        "ple_row_ids": ple,
        "ple_row_weights": prep._rows(cache, inventory, ple, verify=verify_ple),
    }
    return source


def sensitivity(contributions, scores, downstream):
    """Proxy for the change in centred next-router logits if one choice vanished.

    It measures the direct residual path only. It does not differentiate the
    intervening attention, hyper-connections or normalisation.
    """
    if downstream is None:
        return torch.zeros_like(scores)
    logits = F.linear(contributions, downstream)
    return logits.var(dim=-1, correction=0) * scores.square()


class TracedOriginal(Original):
    """Keep the original grouped FP32 accumulation order and sample only fitting rows."""

    def __init__(self, mlp, downstream):
        super().__init__(mlp)
        self.downstream = downstream
        self.effects = []

    def __call__(self, x, ids, scores):
        if len(self.effects) == TRAIN:
            return super().__call__(x, ids, scores)
        order = ids.flatten().argsort(stable=True)
        counts = torch.bincount(ids.flatten(), minlength=len(self.down)).tolist()
        result = x.new_empty((ids.numel(), x.shape[-1]))
        for e, slots in enumerate(order.split(counts)):
            if not slots.numel():
                continue
            gate, up = F.linear(x[slots // ids.shape[1]], self.gate_up[e]).chunk(2, -1)
            result[slots] = F.linear(F.silu(gate) * up, self.down[e])
        choices = result.view(*ids.shape, -1)
        self.effects.append(sensitivity(choices, scores, self.downstream))
        return (choices * scores[..., None]).sum(1)


def stats(i, ids, scores, effects):
    if ids.shape != (TRAIN * WIDTH, 8) or scores.shape != ids.shape or effects.shape != ids.shape:
        raise ValueError("Only fitting rows may influence the allocation")
    keys = ids.flatten().cpu()
    mass = scores.cpu().double().flatten().square()
    effect = effects.cpu().double().flatten()
    if not effect.isfinite().all() or not mass.isfinite().all() or effect.min() < 0:
        raise ValueError("Invalid source routing observations")
    return {
        "layer": i,
        "split": "calibration",
        "counts": torch.bincount(keys, minlength=256).tolist(),
        "mass": torch.bincount(keys, mass, minlength=256).tolist(),
        "sensitivity": torch.bincount(keys, effect, minlength=256).tolist(),
    }


def _step(source, i, docs, hidden, dest):
    layer, mlp = source.load(i)
    downstream = None
    if i + 1 < LAYERS:
        name = f"{prep.PREFIX}{i + 1}.mlp.gate.weight"
        spec = source.metadata["inventory"][name]
        downstream = prep.tensor(source.root, spec).to("cuda", torch.float32)
    teacher = TracedOriginal(mlp, downstream)
    hidden, (x, ids, scores, y) = advance(layer, docs, hidden, *protected(mlp), teacher)
    end = TRAIN * WIDTH
    subset = {"x": x[:end], "ids": ids[:end], "scores": scores[:end], "output": y[:end]}
    path = dest / f"fit{i:02}.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in subset.items()}, path)
    row = stats(i, ids[:end], scores[:end], torch.cat(teacher.effects))
    row["trace_sha256"] = sha(path)
    write(dest / f"fit{i:02}.json", row)
    return hidden, row, ids[end:].cpu(), scores[end:].cpu()


def margin(logits, doc):
    """Teacher or candidate ranks, top two IDs and signed true-token margin."""
    rows = logits[:-1]
    target = rows.gather(1, doc[1:, None])
    values, top = rows.topk(2, dim=-1)
    competitor = values.gather(1, (top[:, :1] == doc[1:, None]).long())
    return {
        "rank": ((rows > target).sum(1) + 1).tolist(),
        "margin": (target - competitor).flatten().tolist(),
        "top": top.tolist(),
    }


def _losses(source, hidden, docs, records, *, observe=None):
    final = _state(source.root, source.metadata["inventory"], final=True)
    state = {name: value.to("cuda", torch.float32) for name, value in final}
    losses, probes = [], {}
    for h, doc, record in zip(hidden, docs, records, strict=True):
        logits = finish(source.config, state, h)
        losses.append(F.cross_entropy(logits[:-1], doc[1:], reduction="none").cpu())
        if observe is not None:
            observe(logits[:-1])
        if record["row"] in PROBES:
            probes[str(record["row"])] = margin(logits, doc)
        del logits
    return torch.stack(losses), probes


def _save(dest, rows, scores, probes, allocation):
    if not scores["nll"].isfinite().all() or len(rows) != 56 or len(allocation) != LAYERS:
        raise ValueError("Incomplete teacher")
    path = dest / "reference.safetensors"
    save_file({k: v.contiguous() for k, v in scores.items()}, path)
    result = {
        "scores_sha256": sha(path),
        "source_sha256": SOURCE,
        "records_sha256": write(dest / "records.json", rows),
        "fit_sha256": write(dest / "routing.json", allocation),
        "probes": probes,
        "old_ppl": math.exp(scores["nll"][:24].double().mean().item()),
        "fresh_ppl": math.exp(scores["nll"][24:].double().mean().item()),
    }
    print("reference", write(dest / "reference.json", result), result["old_ppl"], flush=True)


@torch.inference_mode()
def run(cache, inputs, output):
    output.mkdir(parents=True)
    fitting, scoring = records(inputs)
    write(output / "training.json", fitting[:TRAIN])
    write(output / "validation.json", fitting[TRAIN:])
    source = expanded_source(cache, fitting + scoring)
    a, b = source.inputs("calibration"), source.inputs("test")
    docs, hidden = a[0] + b[0], a[1] + b[1]
    del a, b
    start = time.monotonic()
    rows, ids, probabilities = [], [], []
    for i in range(LAYERS):
        hidden, row, idx, p = _step(source, i, docs, hidden, output)
        rows.append(row)
        ids.append(idx)
        probabilities.append(p)
        print("teacher", i + 1, round(time.monotonic() - start, 2), flush=True)
    loss, probes = _losses(source, hidden[TRAIN:], docs[TRAIN:], fitting[TRAIN:] + scoring)
    skip = len(fitting) - TRAIN
    combined = {
        "ids": torch.stack(ids)[:, skip * WIDTH :],
        "scores": torch.stack(probabilities)[:, skip * WIDTH :],
        "input_ids": torch.stack(docs[len(fitting) :]).cpu(),
        "nll": loss[skip:],
    }
    save_file({"nll": loss[:skip].contiguous()}, output / "validation.safetensors")
    _save(output, scoring, combined, probes, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "inputs", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
