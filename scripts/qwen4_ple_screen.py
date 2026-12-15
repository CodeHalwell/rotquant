"""Fit n-gram corrections on training IDs and select with a separate validation split."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from scripts import qwen4_ple_hot as hot
from scripts import qwen4_ple_recover as recover
from scripts import qwen4_route_select as validation
from scripts.optimise_qwen4_prefix import sha, write
from scripts.optimise_qwen4_small import load_model
from scripts.qwen4_full_metrics import _score
from scripts.qwen4_route_fit import SOURCE, read
from scripts.qwen4_route_patch import seal
from scripts.qwen4_route_teacher import TRAIN, expanded_source, records

FILE = "ple_recovery.safetensors"
GRID = {"global": (1, 0), "heads": (16, 0), "frequent": (0, 7000), "hybrid": (16, 5000)}


def _check(data, method):
    groups, limit = GRID[method]
    keys = set()
    if groups:
        keys.add("matrices")
        m = data["matrices"]
        if m.shape != (groups, 128, 128) or m.dtype != torch.float16 or not m.isfinite().all():
            raise ValueError("Invalid n-gram recovery map")
    if limit:
        keys.update(("ids", "weights"))
        rows, weights = data["ids"], data["weights"]
        if rows.dtype != torch.long or rows.ndim != 1 or not 0 < len(rows) <= limit:
            raise ValueError("Invalid exception rows")
        if rows[0] < 0 or rows[-1] >= 160003584 or (rows.diff() <= 0).any():
            raise ValueError("Out-of-range or unordered exception rows")
        if (
            weights.shape != (len(rows), 128)
            or weights.dtype != torch.bfloat16
            or not weights.isfinite().all()
        ):
            raise ValueError("Invalid exception weights")
    if keys != data.keys():
        raise ValueError("Unexpected n-gram correction keys")


class RecoveredTable(nn.Module):
    """Keep the base row cache intact. Apply the fitted map before exact exceptions."""

    def __init__(self, table, data, method):
        super().__init__()
        _check(data, method)
        self.table = table
        self.num_embeddings = table.num_embeddings
        self.embedding_dim = table.embedding_dim
        self.host_nbytes = table.host_nbytes
        for k, v in data.items():
            self.register_buffer(
                k,
                v.to(table.weight.device, torch.float32 if k == "matrices" else v.dtype),
                persistent=False,
            )
        self.nbytes = table.nbytes + sum(v.nbytes for v in self._buffers.values())

    @property
    def weight(self):
        return self.table.weight

    @property
    def counters(self):
        return self.table.counters

    def forward(self, ids):
        values = self.table(ids)
        if hasattr(self, "matrices"):
            values = recover.apply(ids, values, self.matrices)
        if hasattr(self, "ids"):
            values = hot.apply(ids.long(), values, {"ids": self.ids, "weights": self.weights})
        return values


def install(root, table, spec):
    path = root / FILE
    if path.is_symlink() or path.stat().st_size != spec["bytes"] or sha(path) != spec["sha256"]:
        raise ValueError("Wrong n-gram correction file")
    data = load_file(path)
    if "bits" in spec:
        from scripts.qwen4_route_joint import decode

        if spec["bits"] != 7 or spec["method"] != "heads":
            raise ValueError("Unsupported table correction")
        data = {"matrices": decode(data)}
    return RecoveredTable(table, data, spec["method"]).eval()


def _rows(work, training):
    path = work / "training-rows.safetensors"
    if not path.exists():
        source = expanded_source(work / "cache", training)
        return source.rows["ple_row_ids"], source.rows["ple_row_weights"]
    with safe_open(path, framework="pt", device="cpu") as f:
        expected = {"training_sha256": sha(work / "reference/training.json"), "source": SOURCE}
        if f.metadata() != expected:
            raise ValueError("Original n-gram rows came from a different calibration split")
        return f.get_tensor("ple_row_ids"), f.get_tensor("ple_row_weights")


def _candidates(work, training, table):
    row_ids, source = _rows(work, training)
    counts = hot.frequencies(work / "cache", training, row_ids)
    packed = table(row_ids.to(table.weight.device)).cpu()
    args = (row_ids, packed, source)
    data = {}
    for name, (groups, limit) in GRID.items():
        entry = {}
        if groups:
            entry["matrices"] = recover.fit(*args, groups=groups)
        if limit:
            entry.update(hot.fit(*args, counts, limit=limit))
        data[name] = entry
    return data, {
        "unique": len(row_ids),
        "calls": int(counts.sum()),
        "repeated": int((counts > 1).sum()),
    }


def _validate(model, branches, docs, candidates, original):
    embedding = model.text.layers[1].ple.ple_embedding.ngram_embedding
    parent = embedding.lookup
    results = []
    try:
        for name, data in [("unchanged", {}), *candidates.items()]:
            if data:
                embedding.lookup = RecoveredTable(parent, data, name).eval()
            scored, _ = _score(model, docs, branches)
            losses = scored["nll"]
            if not data and not torch.allclose(
                losses, torch.tensor(original["nll"]), atol=5e-5, rtol=1e-5
            ):
                raise ValueError("Parent replay mismatch")
            ppl = validation._ppl(losses)
            print(name, ppl, flush=True)
            results.append(
                {"method": name, "ppl": ppl, "document_nll": losses.double().mean(1).tolist()}
            )
    finally:
        embedding.lookup = parent
    return results


@torch.inference_mode()
def run(work, inputs):
    decision = validation.select(work, inputs)
    if decision != read(work / "selection.json"):
        raise ValueError("Parent selection changed")
    name = decision["selected"]
    evidence = decision["trials"][name]
    parent = work / name
    pin = evidence["lock_sha256"]
    lock = read(parent / "lock.json", pin)
    original = read(work / "measured" / name / "validation.json", evidence["validation_sha256"])
    screen = read(work / "residual/screen.json")
    if screen["spec"]["parent_lock"] != pin:
        raise ValueError("Correction comparisons have different parents")
    incumbent = min([original["ppl"], *[x["ppl"] for x in screen["validation"]]])
    dest = work / "table_screen"
    dest.mkdir()
    model, branches, table = load_model(parent / "model", lock["manifest_sha256"])
    fitting, _ = records(inputs)
    data, coverage = _candidates(work, fitting[:TRAIN], table)
    docs = [torch.tensor(r["ids"], device="cuda") for r in fitting[TRAIN:]]
    trials = _validate(model, branches, docs, data, original)
    best = min(trials, key=lambda x: x["ppl"])
    spec = {
        "parent": name,
        "parent_lock": pin,
        "training_sha256": sha(work / "reference/training.json"),
        "method": best["method"],
    }
    digest = None
    if best["ppl"] < incumbent and best["method"] != "unchanged":
        path = dest / FILE
        save_file(data[best["method"]], path)
        spec.update(bytes=path.stat().st_size, sha256=sha(path))
        digest = seal(parent, pin, work / "recovered_table", path, spec, ple=True)
    summary = {
        "spec": spec,
        "coverage": coverage,
        "incumbent_ppl": incumbent,
        "validation": trials,
        "lock_sha256": digest,
    }
    print("n-gram selection", write(dest / "screen.json", summary), digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "inputs"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
