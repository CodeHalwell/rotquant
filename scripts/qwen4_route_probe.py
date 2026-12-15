"""Post-evaluation Qwen4 diagnostics on four old test windows. Never used for fitting."""

from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from rotquant import moe_cuda
from scripts import qwen4_route_teacher as teacher
from scripts.prepare_qwen4_full import HEAD
from scripts.qwen4_layer_context import _SparseRows

ROWS = (869, 883, 861, 872)
LAYERS, DOCS, WIDTH = 40, 56, 128
HEAD_CHUNK = 4096


def _selected(records, reference):
    if len(records) != DOCS or any(r["split"] != "test" for r in records):
        raise ValueError("Expected only the 56 scored test documents")
    indices = {row["row"]: i for i, row in enumerate(records)}
    if len(indices) != DOCS or not set(ROWS).issubset(indices):
        raise ValueError("Expected unique rows including the four diagnostic documents")
    shape = (LAYERS, DOCS * WIDTH, 8)
    for key, size, dtype in (
        ("input_ids", (DOCS, WIDTH), torch.long),
        ("ids", shape, torch.long),
        ("scores", shape, torch.float32),
        ("nll", (DOCS, WIDTH - 1), torch.float32),
    ):
        value = reference[key]
        if value.shape != size or value.dtype != dtype or value.device.type != "cpu":
            raise ValueError(f"Unexpected reference {key}")
    if not torch.equal(reference["input_ids"], torch.tensor([r["ids"] for r in records])):
        raise ValueError("Teacher document tokens differ from the supplied records")
    return [indices[row] for row in ROWS]


def _routes(reference, index, device):
    region = slice(index * WIDTH, (index + 1) * WIDTH)
    ids = reference["ids"][:, region]
    scores = reference["scores"][:, region]
    if ids.min() < 0 or ids.max() >= 256 or (ids.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Invalid teacher expert IDs")
    totals = scores.sum(-1)
    if (scores < 0).any() or not torch.allclose(totals, torch.ones_like(totals)):
        raise ValueError("Invalid teacher routing scores")
    return ids.contiguous().to(device), scores.contiguous().to(device)


class _Forced(nn.Module):
    """Keep the candidate's activations, quantized experts and protected shared path."""

    def __init__(self, branch, ids, scores):
        super().__init__()
        self.branch = branch
        self.ids, self.scores = ids, scores
        self.calls = 0

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        if flat.shape[0] != self.ids.shape[0] or self.calls:
            raise RuntimeError("Expected one complete uncached document per forced layer")
        self.calls += 1
        routed = self.branch.experts(flat, self.ids, self.scores)
        return (routed + moe_cuda.shared(flat, self.branch.fixed)).reshape_as(x)


@contextmanager
def _force(model, branches, routes, layers):
    ids, scores = routes
    active = []
    with ExitStack() as stack:
        for i in layers:
            layer = model.text.layers[i]
            stack.callback(setattr, layer, "mlp", layer.mlp)
            layer.mlp = _Forced(branches[i], ids[i], scores[i])
            active.append(layer.mlp)
        yield
        if any(m.calls != 1 for m in active):
            raise RuntimeError("Forced expert call was skipped")


@contextmanager
def _source_ple(model, rows):
    embedding = model.text.layers[1].ple.ple_embedding.ngram_embedding
    packed = embedding.lookup
    shape = (packed.num_embeddings, packed.embedding_dim)
    source = _SparseRows(rows["ple_row_ids"], rows["ple_row_weights"].float(), shape)
    try:
        embedding.lookup = source.to(packed.weight.device)
        yield
    finally:
        embedding.lookup = packed


def _metrics(logits, doc):
    if logits.ndim != 2 or logits.size(0) != WIDTH or logits.dtype != torch.float32:
        raise ValueError("Expected FP32 logits for one document")
    nll = F.cross_entropy(logits[:-1], doc[1:], reduction="none").cpu()
    if not torch.isfinite(nll).all():
        raise ValueError("Nonfinite diagnostic loss")
    result = {"nll": nll.tolist(), "mean_nll": nll.double().mean().item(), "rank": [], "margin": []}
    # Bound the transient full-vocabulary comparison masks and rank reductions.
    for start in range(0, WIDTH - 1, 32):
        part = slice(start, start + 33)
        values = teacher.margin(logits[part], doc[part])
        result["rank"].extend(values["rank"])
        result["margin"].extend(values["margin"])
    if not all(map(math.isfinite, result["margin"])):
        raise ValueError("Nonfinite diagnostic margin")
    return result


def _run(model, doc):
    logits, cache = model(doc[None], use_cache=False)
    if cache is not None or logits.size(0) != 1:
        raise RuntimeError("Expected a single uncached model output")
    return _metrics(logits[0], doc)


def _normal(model, doc):
    captured = []

    def capture(_, args):
        captured.append(args[0].detach().clone())

    with model.lm_head.register_forward_pre_hook(capture):
        result = _run(model, doc)
    if len(captured) != 1 or captured[0].shape[:2] != (1, WIDTH):
        raise RuntimeError("Missing final hidden states")
    return result, captured[0][0]


def _source_head(hidden, weight, doc):
    if weight.device.type != "cpu" or weight.dtype != torch.bfloat16:
        raise ValueError("Expected CPU BF16 source vocabulary head")
    logits = hidden.new_empty((len(doc), len(weight)), dtype=torch.float32)
    for start in range(0, len(weight), HEAD_CHUNK):
        sl = slice(start, start + HEAD_CHUNK)
        # Never expand the ~2 GB FP32 head on device.
        logits[:, sl] = F.linear(hidden.float(), weight[sl].to(hidden.device).float())
    return _metrics(logits, doc)


def _document(model, branches, source, head, reference, index, early):
    device = model.lm_head.weight.device
    doc = reference["input_ids"][index].to(device)
    baseline = reference["nll"][index].double()
    if not torch.isfinite(baseline).all() or (baseline < 0).any():
        raise ValueError("Invalid reference losses")
    routes = _routes(reference, index, device)
    normal, hidden = _normal(model, doc)
    controls = {"normal": normal, "source_head": _source_head(hidden, head, doc)}
    for key, layers in (
        ("teacher_all", range(LAYERS)),
        ("teacher_early", range(early)),
        ("teacher_late", range(early, LAYERS)),
    ):
        with _force(model, branches, routes, layers):
            controls[key] = _run(model, doc)
    with _source_ple(model, source.rows):
        controls["source_ple"] = _run(model, doc)
    teacher_mean = baseline.mean().item()
    for values in controls.values():
        values["delta_vs_teacher"] = values["mean_nll"] - teacher_mean
        values["delta_vs_normal"] = values["mean_nll"] - normal["mean_nll"]
    return {
        "index": index,
        "target_ids": doc[1:].tolist(),
        "teacher_nll": baseline.tolist(),
        "teacher_mean_nll": teacher_mean,
        "controls": controls,
    }


@torch.inference_mode()
def probe(model, branches, cache: Path, records, reference, *, early_layers=20):
    """Isolate teacher routing, original PLE rows and original head after scoring.

    Deltas are mean next-token NLL differences in nats. Rank is one plus
    the number of strictly better logits. Margin is the target logit minus
    the best competing logit. The teacher reference supplies NLL and routes.
    """
    if model.training or len(branches) != LAYERS or len(model.text.layers) != LAYERS:
        raise ValueError("Expected a complete evaluation model")
    if type(early_layers) is not int or not 0 < early_layers < LAYERS:
        raise ValueError("Invalid early/late layer boundary")
    chosen = _selected(records, reference)
    source = teacher.expanded_source(Path(cache), [records[i] for i in chosen])
    head = teacher.prep.tensor(source.root, source.metadata["inventory"][HEAD])
    if head.shape != model.lm_head.weight.shape:
        raise ValueError("Mismatched vocabulary heads")
    with torch.autocast(model.lm_head.weight.device.type, enabled=False):
        rows = {
            str(row): _document(model, branches, source, head, reference, i, early_layers)
            for row, i in zip(ROWS, chosen, strict=True)
        }
    return {
        "diagnostic_only": True,
        "early_layers": early_layers,
        "layers": LAYERS,
        "source_sha256": source.digest,
        "rows": rows,
    }
