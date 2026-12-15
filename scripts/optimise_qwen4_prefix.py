"""Calibrate complete Qwen4 MoE branches from the original decoder's hidden states."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from rotquant.checkpoint import _sha256 as sha
from rotquant.moe_cuda import route, shared
from scripts import prepare_qwen4_prefix as prep
from scripts.audit_qwen4_moe import DIGEST, MODEL, REVISION
from scripts.qwen4_layer_context import make_layer
from scripts.qwen4_layer_pack import SHARED, optimise

POLICIES = ("gain", "traffic")


def write(path, report):
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with path.open("x") as stream:
        stream.write(text)
    return sha(path)


class Source:
    """Read one block at a time. Only token embeddings and requested PLE rows persist."""

    def __init__(self, cache):
        self.root = Path(cache)
        source = self.root / "sources.json"
        self.digest = sha(source)
        self.metadata = data = json.loads(source.read_bytes())
        self.layers = data["layers"]
        if data["revision"] != REVISION or data["audit_sha256"] != DIGEST:
            raise ValueError("Invalid input revision")
        self.config = data["config"]
        if not self.config.get("norm_topk_prob", True) or self.config["num_experts_per_tok"] != 8:
            raise ValueError("Expected a normalised top-8 router")
        self.records = data["records"]
        prep.validate(self.records)
        path = self.root / "rows.safetensors"
        if sha(path) != data["rows"]["sha256"]:
            raise ValueError("Invalid compact embedding rows")
        self.rows = load_file(path)

    def inputs(self, split):
        docs, hidden = [], []
        for record in self.records:
            if record["split"] != split:
                continue
            ids = torch.tensor(record["ids"])
            index = torch.searchsorted(self.rows["ids"], ids)
            if not torch.equal(self.rows["ids"][index], ids):
                raise ValueError("Missing embedding row")
            docs.append(ids.cuda())
            hidden.append(
                self.rows["embeddings"][index]
                .to("cuda", torch.float32)
                .repeat(1, self.config["hc_count"])
            )
        if not docs:
            raise ValueError("Empty split")
        return docs, hidden

    def load(self, index, *, context_only=False):
        prefix = f"{prep.PREFIX}{index}."
        state, mlp = {}, {}
        for key, spec in self.metadata["inventory"].items():
            if not key.startswith(prefix):
                continue
            name = key.removeprefix(prefix)
            if name.startswith(prep.TABLE) or (context_only and name.startswith("mlp.")):
                continue
            weight = prep.tensor(self.root, spec)
            if name.startswith("mlp."):
                mlp[name[4:]] = weight
            else:
                state[name] = weight
        if index + 1 in self.config["ple_layer_ids"]:
            for key in ("ple_row_ids", "ple_row_weights"):
                state[key] = self.rows[key]
        return make_layer(self.config, index, state), mlp


class Original:
    """Compute in FP32, grouping the original BF16 weights by routed expert."""

    def __init__(self, mlp):
        self.gate_up = mlp["experts.gate_up_proj"].to("cuda", torch.float32)
        self.down = mlp["experts.down_proj"].to("cuda", torch.float32)

    def __call__(self, x, ids, scores):
        # One host-side dispatch for the reference only. Accumulate in slot order.
        order = ids.flatten().argsort(stable=True)
        counts = torch.bincount(ids.flatten(), minlength=len(self.down)).tolist()
        result = x.new_empty((ids.numel(), x.shape[-1]))
        for e, slots in enumerate(order.split(counts)):
            if not slots.numel():
                continue
            gate, up = F.linear(x[slots // ids.shape[1]], self.gate_up[e]).chunk(2, -1)
            result[slots] = F.linear(F.silu(gate) * up, self.down[e])
        return (result.view(*ids.shape, -1) * scores[..., None]).sum(1)


def protected(mlp):
    return mlp["gate.weight"].to("cuda", torch.float32), [
        mlp[k].to("cuda", torch.float32) for k in SHARED
    ]


def advance(layer, docs, hidden, router, fixed=None, experts=None):
    """Apply a true decoder layer per document and record pre-router inputs in order."""
    calls = []

    def callback(x):
        ids, scores = route(x, router)
        if experts is None:
            calls.append((x, ids, scores))
            return torch.zeros_like(x)
        y = experts(x, ids, scores) + shared(x, fixed)
        calls.append((x, ids, scores, y))
        return y

    outputs = [layer(h, doc, callback) for h, doc in zip(hidden, docs, strict=True)]
    if len(calls) != len(docs):
        raise RuntimeError("Expected one router call per document")
    values = tuple(torch.cat(v) for v in zip(*calls, strict=True))
    if not torch.isfinite(torch.cat(outputs)).all() or not torch.isfinite(values[2]).all():
        raise RuntimeError("Non-finite block output")
    return outputs, values


def fit_layer(source, index, docs, hidden, output):
    layer, mlp = source.load(index)
    router, fixed = protected(mlp)
    hidden, (x, _, _, _) = advance(layer, docs, hidden, router, fixed, Original(mlp))
    report = optimise(index, mlp, x, output / "gain", traffic_output=output / "traffic")
    report["bf16_bytes"] = sum(t.nbytes for t in mlp.values())
    if report["tensor_bytes"] != report["traffic"]["tensor_bytes"]:
        raise ValueError("Unmatched control tensor bytes")
    digest = write(output / "fit.json", report)
    return hidden, digest, report


@torch.inference_mode()
def fit(cache, output):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the decoder prefix")
    source = Source(cache)
    output.mkdir(parents=True)
    docs, hidden = source.inputs("calibration")
    locks = []
    for i in range(source.layers):
        started = time.monotonic()
        print("fitting", i, flush=True)
        hidden, digest, r = fit_layer(source, i, docs, hidden, output / f"layer{i:02}")
        locks.append(digest)
        print(
            i,
            "w4",
            r["w4"],
            "bytes",
            r["artifact_bytes"],
            "elapsed",
            round(time.monotonic() - started, 2),
            flush=True,
        )
    lock = {
        "model": MODEL,
        "revision": REVISION,
        "layers": source.layers,
        "sources_sha256": source.digest,
        "fit_sha256": locks,
        "policies": POLICIES,
        "calibration_rows": [r["row"] for r in source.records if r["split"] == "calibration"],
    }
    print("lock", write(output / "lock.json", lock), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    fit(**vars(parser.parse_args()))
