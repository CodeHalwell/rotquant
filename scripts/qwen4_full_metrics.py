"""Frozen Qwen4 text-model evaluation. Timing uses a separate calibration prompt."""

from __future__ import annotations

import math
import statistics
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from rotquant.eval.statistics import bootstrap_mean_interval
from scripts.audit_qwen4_moe import MODEL, REVISION
from scripts.evaluate_qwen4_prefix import routing
from scripts.optimise_qwen4_prefix import sha, write

_LAYERS, _DOCS, _WIDTH, _VOCAB = 40, 8, 128, 248320
_TAIL, _UPDATES = 8, 32


class _Tap(nn.Module):
    """Observe the actual expert dispatch, without rerunning a router."""

    def __init__(self, target):
        super().__init__()
        self.target = target

    def forward(self, x, ids, scores):
        return self.target(x, ids, scores)


@contextmanager
def _capture(branches):
    if len(branches) != _LAYERS or len({id(b) for b in branches}) != _LAYERS:
        raise ValueError("Expected one distinct packed branch per decoder layer")
    calls = []
    with ExitStack() as stack:
        for i, branch in enumerate(branches):
            tap = _Tap(branch.experts)

            def record(_module, args, index=i):
                _, ids, scores = args
                if (
                    index != len(calls)
                    or ids.shape != (_WIDTH, 8)
                    or scores.shape != ids.shape
                    or ids.dtype != torch.long
                    or scores.dtype != torch.float32
                ):
                    raise RuntimeError(f"Unexpected routing call at layer {index}")
                calls.append((ids.detach().clone(), scores.detach().clone()))

            stack.callback(tap.register_forward_pre_hook(record).remove)
            stack.callback(setattr, branch, "experts", branch.experts)
            branch.experts = tap
        yield calls


def _validate(docs, baseline, prompt):
    if len(docs) != _DOCS or any(
        t.shape != (_WIDTH,) or t.dtype != torch.long or t.device != prompt.device
        for t in [*docs, prompt]
    ):
        raise ValueError("Expected separate fixed-length integer token rows")
    rows = torch.stack([*docs, prompt]).cpu()
    if rows.min() < 0 or rows.max() >= _VOCAB or len(rows.unique(dim=0)) != _DOCS + 1:
        raise ValueError("Invalid vocabulary ID or repeated held-out/prompt window")
    shape = (_LAYERS, _DOCS * _WIDTH, 8)
    for k, expected, dtype in (
        ("ids", shape, torch.long),
        ("scores", shape, torch.float32),
        ("nll", (_DOCS, _WIDTH - 1), torch.float32),
    ):
        t = baseline[k]
        if t.shape != expected or t.device.type != "cpu" or t.dtype != dtype:
            raise ValueError(f"Incompatible teacher {k}")
    if "input_ids" in baseline and not torch.equal(baseline["input_ids"], rows[:-1]):
        raise ValueError("Teacher document tokens differ")
    return rows


def _forward(model, ids, cache=None, use_cache=False):
    logits, updated = model(ids[None], cache=cache, use_cache=use_cache)
    if (
        logits.shape != (1, len(ids), _VOCAB)
        or logits.dtype != torch.float32
        or logits.device != ids.device
    ):
        raise ValueError("Expected one FP32 next-token distribution per input")
    if use_cache != (updated is not None) or (cache is not None and cache is not updated):
        raise RuntimeError("Missing, unexpected or replaced model cache")
    return logits[0], updated


def _score(model, docs, branches):
    pieces, losses = [], []
    with _capture(branches) as calls:
        for i, doc in enumerate(docs):
            logits, _ = _forward(model, doc)
            if len(calls) != _LAYERS:
                raise RuntimeError("Incomplete routing observation")
            pieces.append(tuple(torch.stack(v).cpu() for v in zip(*calls, strict=True)))
            calls.clear()
            losses.append(F.cross_entropy(logits[:-1], doc[1:], reduction="none").cpu())
            if i == 0:
                # Include the preceding logit for the first cached target.
                tail = logits[-(_TAIL + 1) :].to("cpu", copy=True)
            del logits
    ids, scores = (torch.cat(v, dim=1) for v in zip(*pieces, strict=True))
    return {"ids": ids, "scores": scores, "nll": torch.stack(losses)}, tail


def _paired(source, candidate):
    if (
        source.ndim != 2
        or candidate.shape != source.shape
        or not source.numel()
        or any(not torch.isfinite(x).all() or (x < 0).any() for x in (source, candidate))
    ):
        raise ValueError("Invalid paired next-token losses")
    before, after = source.double().mean(1), candidate.double().mean(1)
    delta = after - before
    lo, hi = bootstrap_mean_interval(delta, draws=2000, seed=17)
    mean = delta.mean().item()
    return {
        "documents": len(source),
        "targets": source.numel(),
        "teacher_document_nll": before.tolist(),
        "document_nll": after.tolist(),
        "teacher_nll": before.mean().item(),
        "nll": after.mean().item(),
        "delta_nll": mean,
        "teacher_ppl": math.exp(before.mean().item()),
        "ppl": math.exp(after.mean().item()),
        "ppl_change_percent": 100 * math.expm1(mean),
        "paired_bootstrap": {
            "unit": "document",
            "draws": 2000,
            "seed": 17,
            "delta_nll_ci95": [lo, hi],
            "ppl_change_percent_ci95": [100 * math.expm1(v) for v in (lo, hi)],
        },
    }


def _drift(teacher, candidate):
    layers = []
    for i in range(_LAYERS):
        ref = (teacher["ids"][i], teacher["scores"][i])
        trial = (candidate["ids"][i], candidate["scores"][i])
        layers.append({"index": i, **routing(ref, trial)})
    means = (
        "top1_agreement",
        "unchanged_set",
        "top8_overlap",
        "retained_source_mass",
        "mean_total_variation",
    )
    return {
        "layers": layers,
        "decisions": sum(row["decisions"] for row in layers),
        "retained": sum(row["retained"] for row in layers),
        **{k: statistics.mean(row[k] for row in layers) for k in means},
    }


def _attention_cache(layer, index, length):
    kv = (layer.keys, layer.values)
    if any(t.ndim != 4 or t.shape[0] != 1 or t.shape[-2] != length for t in kv):
        raise RuntimeError(f"Invalid cached KV at layer {index}")
    if not layer.compressed_states:
        raise RuntimeError("Missing attention indexer state")
    return kv, (*layer.compressed_states.values(), *layer.compression_tails.values())


def _check_cache(cache, consumed):
    """Inspect live Transformers DynamicCache storage outside timed regions."""
    length = len(consumed)
    if len(cache.layers) != _LAYERS or int(cache.get_seq_length()) != length:
        raise RuntimeError("Incorrect cache length or layer count")
    kv, states, compressed = [], [], []
    for i, layer in enumerate(cache.layers):
        if int(layer.get_seq_length()) != length:
            raise RuntimeError(f"Cache did not advance at layer {i}")
        if (i + 1) % 4 == 0:
            tensors, indexer = _attention_cache(layer, i, length)
            kv.extend(tensors)
            compressed.extend(indexer)
        else:
            states.extend((layer.conv_states[0], layer.recurrent_states[0]))
    history = cache.layers[1].conv_states[2]
    if history.shape != (1, 2) or not torch.equal(history[0], consumed[-2:]):
        raise RuntimeError("PLE token history did not advance")
    states.extend((history, cache.layers[1].conv_states[1]))
    for t in (*kv, *states, *compressed):
        if not isinstance(t, torch.Tensor) or t.device != consumed.device or not t.numel():
            raise RuntimeError("Missing or misplaced live cache state")
    return {
        "length": length,
        "kv_layers": len(kv) // 2,
        "recurrent_layers": _LAYERS - len(kv) // 2,
        "kv_tensor_bytes": sum(t.nbytes for t in kv),
        "indexer_tensor_bytes": sum(t.nbytes for t in compressed),
        "recurrent_and_ple_tensor_bytes": sum(t.nbytes for t in states),
    }


def _parity(model, doc, full):
    prefix = doc[:-_TAIL]
    logits, cache = _forward(model, prefix, use_cache=True)
    _check_cache(cache, prefix)
    pieces = [logits[-1].cpu()]
    del logits
    for index in range(len(prefix), len(doc)):
        logits, cache = _forward(model, doc[index : index + 1], cache, use_cache=True)
        if int(cache.get_seq_length()) != index + 1:
            raise RuntimeError("Incorrect cached continuation length")
        pieces.append(logits[-1].cpu())
    cached = torch.stack(pieces)
    target = doc[-_TAIL:].cpu()
    ref, actual = full[1:].double(), cached[1:].double()
    diff = actual - ref
    if not torch.isfinite(diff).all() or ref.norm() <= 0:
        raise RuntimeError("Invalid cached logits")
    losses = [F.cross_entropy(t[:-1], target, reduction="none") for t in (full, cached)]
    if any(not torch.isfinite(v).all() for v in losses):
        raise RuntimeError("Nonfinite cached NLL")
    return {
        "document": 0,
        "prefix_tokens": len(prefix),
        "updates": _TAIL,
        "cache": _check_cache(cache, doc),
        "bitwise_equal": torch.equal(full[1:].view(torch.int32), cached[1:].view(torch.int32)),
        "argmax_matches": int((ref.argmax(1) == actual.argmax(1)).sum()),
        "relative_rmse": (diff.norm() / ref.norm()).item(),
        "max_abs": diff.abs().max().item(),
        "mean_kl_full_to_cached": F.kl_div(
            actual.log_softmax(-1), ref.log_softmax(-1), reduction="batchmean", log_target=True
        ).item(),
        "full_tail_nll": losses[0].double().mean().item(),
        "cached_tail_nll": losses[1].double().mean().item(),
    }


def _generate(model, prompt):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tokens = []
    start = time.perf_counter()
    logits, cache = _forward(model, prompt, use_cache=True)
    torch.cuda.synchronize()
    split = time.perf_counter()
    for _ in range(_UPDATES):
        token = logits[-1].argmax().reshape(1)
        tokens.append(token)
        del logits
        logits, cache = _forward(model, token, cache, use_cache=True)
    torch.cuda.synchronize()
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated()
    if not torch.isfinite(logits).all():
        raise RuntimeError("Nonfinite generation output")
    generated = torch.cat(tokens)
    return {
        "prefill_seconds": split - start,
        "decode_seconds": end - split,
        "prefill_tokens_per_second": len(prompt) / (split - start),
        "decode_tokens_per_second": _UPDATES / (end - split),
        "generated_ids": generated.tolist(),
        "peak_allocated_bytes": peak,
        "cache": _check_cache(cache, torch.cat([prompt, generated])),
    }


def _timing(model, prompt):
    warm = _generate(model, prompt)
    rounds = [_generate(model, prompt) for _ in range(3)]
    return {
        "scope": "Batch one, separate calibration prompt, fresh KV per request. "
        "Decode counts greedy argmax and a one-token forward per update, ignoring EOS.",
        "prompt_tokens": len(prompt),
        "updates": _UPDATES,
        "warmup_requests": 1,
        "identical_tokens": all(row["generated_ids"] == warm["generated_ids"] for row in rounds),
        "rounds": rounds,
        **{
            f"median_{phase}_tokens_per_second": statistics.median(
                run[f"{phase}_tokens_per_second"] for run in rounds
            )
            for phase in ("prefill", "decode")
        },
    }


@torch.inference_mode()
def compare_ngram(model, docs, branches, output, rows, baseline):
    """Hold every expert fixed and replace only the active n-gram rows."""
    from scripts.qwen4_layer_context import _SparseRows

    embedding = model.text.layers[1].ple.ple_embedding.ngram_embedding
    packed = embedding.lookup
    shape = (packed.num_embeddings, packed.embedding_dim)
    source = _SparseRows(rows["ple_row_ids"], rows["ple_row_weights"].float(), shape)
    trial = load_file(output / "routes.safetensors")
    if not torch.equal(trial["input_ids"], torch.stack(docs).cpu()):
        raise ValueError("N-gram comparison requires the same held-out documents")
    try:
        embedding.lookup = source.to(packed.weight.device)
        control, _ = _score(model, docs, branches)
    finally:
        embedding.lookup = packed
    result = {
        "source_to_original_table": _paired(baseline["nll"], control["nll"]),
        "original_table_to_packed": _paired(control["nll"], trial["nll"]),
        "source_routing": _drift(baseline, control),
        "table_only_routing": _drift(control, trial),
    }
    path = output / "ngram-control.safetensors"
    save_file(control, path)
    result["sha256"] = sha(path)
    return write(output / "ngram-control.json", result)


@torch.inference_mode()
def evaluate(model, docs, baseline, branches, output, prompt):
    """Score one frozen model on disjoint C4 documents, then time separate greedy generation."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not prompt.is_cuda or getattr(model, "training", False):
        raise ValueError("Use an evaluation model and CUDA token IDs")
    rows = _validate(docs, baseline, prompt)
    output.mkdir(parents=True)
    with torch.cuda.device(prompt.device), torch.autocast("cuda", enabled=False):
        trial, reference_tail = _score(model, docs, branches)
        quality = _paired(baseline["nll"], trial["nll"])
        drift = _drift(baseline, trial)
        route_path = output / "routes.safetensors"
        save_file(
            {
                **trial,
                "input_ids": rows[:-1].clone(),
                "prompt": rows[-1].clone(),
                **{"teacher_" + k: baseline[k].contiguous() for k in ("ids", "scores", "nll")},
            },
            route_path,
        )
        report = {
            "model": MODEL,
            "revision": REVISION,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "routes_sha256": sha(route_path),
            "held_out_tokens": _DOCS * _WIDTH,
            "quality": quality,
            "routing": drift,
        }
        write(output / "quality.json", report)
        report["cache_parity"] = _parity(model, docs[0], reference_tail)
        report["timing"] = _timing(model, prompt)
        write(output / "report.json", report)
    return report
