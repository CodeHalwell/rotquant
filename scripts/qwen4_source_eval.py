"""Paired measurements of the BF16 teacher and a packed RotQuant Qwen4 model.

The caller owns split selection, freezing and holdout accounting. This module
cannot certify freshness. It scores every supplied document in the same order
on both paths. Full vocabulary logits are live for one document at a time.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_batched as batched
from scripts import qwen4_fidelity as fidelity
from scripts import qwen4_full_metrics as metrics
from scripts import qwen4_route_teacher as original
from scripts.optimise_qwen4_full import _state
from scripts.optimise_qwen4_prefix import sha, write
from scripts.qwen4_full_context import finish


def _tokens(rows):
    if not 1 <= len(rows) <= 512:
        raise ValueError("Expected 1 to 512 paired documents")
    docs = [torch.as_tensor(r["ids"], device="cpu") for r in rows]
    if any(d.shape != (original.WIDTH,) or d.dtype != torch.long for d in docs):
        raise ValueError("Every document needs exactly 128 int64 tokens")
    ids = torch.stack(docs)
    if ids.min() < 0 or ids.max() >= fidelity.stock.VOCAB:
        raise ValueError("Token ID outside the Qwen4 vocabulary")
    return ids


def _records(rows):
    # Source.inputs selects records by string label. Feed it every requested
    # sequence, without changing any of the caller's split annotations.
    return [dict(r, split="test", ids=d.tolist()) for r, d in zip(rows, _tokens(rows), strict=True)]


class Teacher:
    """Stream the same pinned cache as the full teacher, with batched decoder blocks."""

    def __init__(self, cache, rows):
        cache = Path(cache)
        if sha(cache / "sources.json") != original.SOURCE:
            raise ValueError("Wrong BF16 source digest")
        self.source = source = original.expanded_source(cache, _records(rows), verify_ple=True)
        if source.digest != original.SOURCE or source.layers != original.LAYERS:
            raise ValueError("Incomplete or mismatched BF16 source")
        self.config = source.config
        self.layers = source.layers
        self.inventory = source.metadata["inventory"]

    def inputs(self, split):
        return self.source.inputs(split)

    def load(self, index):
        prefix = f"{prep.PREFIX}{index}."
        state, mlp = {}, {}
        for name, spec in self.inventory.items():
            if not name.startswith(prefix):
                continue
            key = name.removeprefix(prefix)
            if key.startswith(prep.TABLE):
                continue
            weight = prep.tensor(self.source.root, spec)
            if key.startswith("mlp."):
                mlp[key[4:]] = weight
            else:
                state[key] = weight
        if index + 1 in self.config["ple_layer_ids"]:
            for k in ("ple_row_ids", "ple_row_weights"):
                state[k] = self.source.rows[k]
        return batched.make_layer(self.config, index, state), mlp

    def final(self):
        return {
            key: x.to("cuda", torch.float32)
            for key, x in _state(self.source.root, self.inventory, final=True)
        }


@torch.inference_mode()
def score(source, rows, *, batch_size=8, teacher=None):
    """Return (NLL, routing, reference sketch or comparison) for one source."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive batch size")
    ids = _tokens(rows)
    if source.config["num_hidden_layers"] != original.LAYERS:
        raise ValueError("Expected all Qwen4 decoder layers")
    observer = fidelity.Reference() if teacher is None else fidelity.Comparison(teacher, ids)
    docs, hidden = source.inputs("test")
    if len(docs) != len(ids) or not torch.equal(ids, torch.stack(docs).cpu()):
        raise ValueError("Source and requested document order or token IDs differ")
    shape = (original.LAYERS, ids.numel(), 8)
    routes = {
        "ids": torch.empty(shape, dtype=torch.long, device="cpu"),
        "scores": torch.empty(shape, dtype=torch.float32, device="cpu"),
    }
    for index in range(original.LAYERS):
        layer, mlp = source.load(index)
        hidden, choices, weights = batched.advance(
            layer, mlp, docs, hidden, batch_size, return_scores=True
        )
        del layer, mlp
        routes["ids"][index].copy_(choices.reshape(ids.numel(), 8))
        routes["scores"][index].copy_(weights.reshape(ids.numel(), 8))
        print("teacher" if teacher is None else "student", "layer", index + 1, flush=True)

    device = hidden[0].device
    state = {k: v.to(device, torch.float32) for k, v in source.final().items()}
    losses = []
    for doc, h in zip(docs, hidden, strict=True):
        logits = finish(source.config, state, h, device=device)[:-1]
        losses.append(F.cross_entropy(logits, doc[1:].to(device), reduction="none").cpu())
        observer.observe(logits)
        del logits
    nll = torch.stack(losses)
    if teacher is None:
        return nll, routes, observer.finish(ids, nll)
    quality = observer.finish(nll)
    # An interval from a development slice cannot grant holdout confirmation.
    quality["numeric_rule_below_2_percent"] = quality.pop("confirmed_below_2_percent")
    return nll, routes, quality


def reference(cache, rows, *, batch_size=8):
    """Return (teacher sketch, routing) reusable on this ordered document set."""
    _, routes, sketch = score(Teacher(cache, rows), rows, batch_size=batch_size)
    return sketch, routes


def load_reference(path, digest, rows):
    """Recover exactly the pinned teacher measurements, bound to the supplied IDs."""
    path = Path(path)
    if sha(path) != digest:
        raise ValueError("Wrong teacher measurements digest")
    tokens = _tokens(rows)
    sketch = load_file(path, device="cpu")
    choices = sketch.pop("route_ids", None)
    weights = sketch.pop("route_scores", None)
    shape = (original.LAYERS, tokens.numel(), 8)
    if (
        choices is None
        or weights is None
        or choices.shape != shape
        or choices.dtype != torch.uint8
        or weights.shape != shape
        or weights.dtype != torch.float32
    ):
        raise ValueError("Missing or incomplete teacher routes")
    fidelity.validate(sketch, tokens)
    for ids, scores in zip(choices, weights, strict=True):
        if (
            (ids.sort(-1).values.diff(dim=-1) == 0).any()
            or (scores < 0).any()
            or not torch.allclose(scores.sum(-1), torch.ones_like(scores[:, 0]))
        ):
            raise ValueError("Invalid teacher routing measurements")
    return sketch, {"ids": choices.long(), "scores": weights}


def _student(model, manifest_sha256, rows):
    from scripts.qwen4_source_train import Student

    return Student(model, manifest_sha256, _records(rows))


def _save(path, data, routes):
    ids = routes["ids"]
    if ids.min() < 0 or ids.max() > 255:
        raise ValueError("Invalid routed expert ID")
    save_file({**data, "route_ids": ids.byte(), "route_scores": routes["scores"]}, path)
    return sha(path)


@torch.inference_mode()
def evaluate(cache, model, manifest_sha256, rows, output, *, batch_size=8):
    """Save paired per-token losses, teacher sketch, routing traces and report."""
    cache, model, output = map(Path, (cache, model, output))
    if any(output.resolve().is_relative_to(p.resolve()) for p in (cache, model)):
        raise ValueError("Use an output outside both source folders")
    if sha(model / "manifest.json") != manifest_sha256:
        raise ValueError("Wrong student manifest digest")
    ids = _tokens(rows)
    output.mkdir(parents=True, exist_ok=False)
    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    sketch, before = reference(cache, rows, batch_size=batch_size)
    teacher_time = time.monotonic() - start
    teacher_pin = _save(output / "teacher.safetensors", sketch, before)
    start = time.monotonic()
    nll, after, quality = score(
        _student(model, manifest_sha256, rows), rows, batch_size=batch_size, teacher=sketch
    )
    student_time = time.monotonic() - start
    routing = metrics._drift(before, after)
    student_pin = _save(output / "student.safetensors", {"nll": nll}, after)
    report = {
        "format": "rotquant-qwen4-source-measurements-v1",
        "source_sha256": original.SOURCE,
        "manifest_sha256": manifest_sha256,
        "input_ids_sha256": hashlib.sha256(ids.numpy().astype("<i8").tobytes()).hexdigest(),
        "teacher_scores_sha256": teacher_pin,
        "student_scores_sha256": student_pin,
        "device": torch.cuda.get_device_name() if gpu else "cpu",
        "batch_size": batch_size,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if gpu else None,
        "teacher_seconds": teacher_time,
        "student_seconds": student_time,
        "quality": quality,
        "routing": routing,
    }
    write(output / "report.json", report)
    return report
