"""Keep a bounded set of frequently accessed Qwen4 PLE rows in source precision."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_layer_context as context

WIDTH = 128


def _rows(row_ids):
    if row_ids.ndim != 1 or row_ids.dtype != torch.long:
        raise ValueError("Expected int64 row IDs")
    rows = row_ids.detach().cpu().contiguous()
    if (rows < 0).any() or (rows[1:] <= rows[:-1]).any():
        raise ValueError("Expected sorted unique nonnegative row IDs")
    return rows


def _hash(cache):
    """Use the same official hash as ple_rows, before the unique reduction."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

    data = json.loads((cache / "sources.json").read_bytes())
    if data["revision"] != prep.REVISION or data["audit_sha256"] != prep.DIGEST:
        raise ValueError("Unexpected Qwen4 source")
    cfg = context._config(data["config"], 1)
    with torch.device("meta"):
        layer = Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, 1, cfg.ple_layer_ids.index(2))
    layer.ngram_embedding = nn.Identity()
    layer.ngram_embedding.register_buffer("weight", torch.empty(0), persistent=False)
    prefix = prep.PREFIX + "1." + context._PLE
    state = {
        name: prep.tensor(cache, data["inventory"][prefix + name]) for name in layer.state_dict()
    }
    if any(t.dtype != torch.long for t in state.values()):
        raise ValueError("Expected int64 PLE hash buffers")
    layer.load_state_dict(state, strict=True, assign=True)
    return layer, cfg


@torch.inference_mode()
def frequencies(cache: Path, training: list[dict], row_ids):
    """Count each access, resetting n-gram history at every calibration document."""
    rows = _rows(row_ids)
    if not training or any(r.get("split", "calibration") != "calibration" for r in training):
        raise ValueError("Expected calibration records only")
    layer, cfg = _hash(Path(cache))
    accesses = [layer(context._ids(r["ids"], cfg, "cpu"), cache=None).flatten() for r in training]
    observed, counts = torch.cat(accesses).unique(sorted=True, return_counts=True)
    lookup = torch.searchsorted(observed, rows).clamp_max_(len(observed) - 1)
    return torch.where(observed[lookup] == rows, counts[lookup], 0)


def _inputs(packed, teacher, counts, length):
    if packed.shape != (length, WIDTH) or teacher.shape != packed.shape:
        raise ValueError("Expected matching [rows, 128] PLE tensors")
    if teacher.dtype != torch.bfloat16 or not packed.is_floating_point():
        raise ValueError("Expected original BF16 and decoded floating-point rows")
    if counts.shape != (length,) or counts.dtype != torch.long or (counts < 0).any():
        raise ValueError("Expected nonnegative int64 access counts")
    if not torch.isfinite(packed).all() or not torch.isfinite(teacher).all():
        raise ValueError("Nonfinite PLE rows")


@torch.no_grad()
def fit(row_ids, packed, teacher, counts, *, limit=7000):
    """Rank by access count, then squared error, then smaller global row ID."""
    if type(limit) is not int or limit < 0:
        raise ValueError("Expected a nonnegative row limit")
    rows = _rows(row_ids)
    _inputs(packed, teacher, counts, len(rows))
    original = teacher.cpu()
    hits = counts.cpu()
    error = (original.float() - packed.cpu().float()).square().sum(-1)
    order = error.argsort(descending=True, stable=True)
    order = order[hits[order] > 0]
    ranked = order[hits[order].argsort(descending=True, stable=True)]
    chosen = ranked[:limit].sort().values
    return {"ids": rows[chosen], "weights": original[chosen]}


def apply(ids, packed, hot):
    """Patch arbitrary-shaped lookups on device without host reads or dynamic-size selects."""
    rows, weights = hot["ids"], hot["weights"]
    if packed.shape != (*ids.shape, WIDTH) or packed.dtype != torch.float32:
        raise ValueError("Expected FP32 decoded PLE vectors")
    if ids.dtype != torch.long or rows.dtype != torch.long or rows.ndim != 1:
        raise ValueError("Expected int64 lookup IDs and an int64 override vector")
    if weights.shape != (len(rows), WIDTH) or weights.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 exception rows")
    if not (ids.device == packed.device == rows.device == weights.device):
        raise ValueError("Keep the exceptions and lookup on the same device")
    if not len(rows):
        return packed
    flat = ids.contiguous().view(-1)
    index = torch.searchsorted(rows, flat).clamp_max_(len(rows) - 1)
    matched = rows.index_select(0, index) == flat
    exact = weights.index_select(0, index).float()
    return torch.where(matched[:, None], exact, packed.reshape(-1, WIDTH)).view_as(packed)
