"""Measure full-checkpoint CUDA serving with fixed seed-zero C4 continuations."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import statistics
import time
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import torch

from rotquant import entropy_cuda
from rotquant.checkpoint import MANIFEST_NAME, _sha256, load_packed_model
from rotquant.entropy_linear import EntropyLinear
from rotquant.eval.kv_cache import _decode_parameters, _output_cache
from rotquant.inference import packed_inference
from scripts.optimise_joint_4b import DATA, REVISION

PROMPT, UPDATES = 128, 8
MODES = ("baseline", "tuned", "replay")


def _inputs(path):
    if _sha256(path) != DATA:
        raise ValueError("expected frozen seed-zero C4 data")
    data = json.loads(path.read_bytes())
    row = data["documents"]["selection"][0]
    tokens = row["input_ids"][: PROMPT + UPDATES]
    if data["model_revision"] != REVISION or len(tokens) != PROMPT + UPDATES:
        raise ValueError("unexpected tokenizer revision or short selection document")
    return torch.tensor([tokens], dtype=torch.long), row["source_row"]


def _difference(candidate, reference):
    if candidate.dtype != reference.dtype or candidate.shape != reference.shape:
        raise ValueError("misaligned continuation logits")
    delta = (candidate.float() - reference.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("non-finite continuation logits")
    return {
        "bitwise_equal": torch.equal(
            candidate.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8)
        ),
        "top1_agreement": (candidate.argmax(-1) == reference.argmax(-1)).double().mean().item(),
        "max_abs": delta.max().item(),
        "mean_abs": delta.double().mean().item(),
    }


def _compare(candidate, reference):
    # [repeat, 1 prompt prediction + 8 post-update predictions, vocabulary]
    return {
        "all": _difference(candidate, reference),
        "prefill": _difference(candidate[:, :1], reference[:, :1]),
        "decode": _difference(candidate[:, 1:], reference[:, 1:]),
    }


def _state(layer):
    """Storage updated in place by a single-token Qwen3.5 linear-attention step."""
    if layer.record_past or layer.number_of_states != 1 or not layer.has_previous_state[0]:
        raise RuntimeError("expected one live recurrent state after prefill")
    tensors = layer.conv_states[0], layer.recurrent_states[0]
    # Transformers 5.20 tracks length on the full-attention cache only.
    if hasattr(layer, "cumulative_length_linear"):
        return (*tensors, layer.cumulative_length_linear)
    return tensors


class _GraphPart:
    """One fixed decoder block or MLP. Only batch-one single-token calls replay."""

    def __init__(self, module, recurrent_index=None):
        self.module = module
        self.eager = module.forward
        self.index = recurrent_index
        self.cache_keyword = _decode_parameters(module)[0] if recurrent_index is not None else None
        self.request_cache = None
        self.graph = self.state = None
        self.replays = 0

    def _bind(self, cache):
        # Prefill creates a fresh cache. Copy the live state tensors once
        # per request and give the cache the storage updated by the graph.
        layer = cache.layers[self.index]
        self.request_cache = cache
        if self.state is None:
            self.state = layer
            self.storage = _state(layer)
        elif layer is not self.state:
            for dst, src in zip(self.storage, _state(layer), strict=True):
                if dst.shape != src.shape or dst.device != src.device or dst.dtype != src.dtype:
                    raise RuntimeError("incompatible recurrent cache")
                dst.copy_(src)
            cache.layers[self.index] = self.state

    def _forward(self, x, cache):
        if self.index is None:
            return self.eager(x)
        # Linear attention never consumes rotary positions or a growing
        # attention mask. Do not capture any ephemeral request tensors.
        return self.eager(x, position_embeddings=None, **{self.cache_keyword: cache})

    def _capture(self, x, cache):
        self.input = x.clone()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.output = self._forward(self.input, cache)
        if self.state is not None and any(
            a is not b for a, b in zip(self.storage, _state(self.state), strict=True)
        ):
            raise RuntimeError("recurrent state was rebound during graph capture")

    def __call__(self, x, **kwargs):
        if x.shape[:2] != (1, 1):
            return self.eager(x, **kwargs)
        cache = None
        if self.index is not None:
            cache = kwargs.get(self.cache_keyword)
            if cache is None or kwargs.get("attention_mask") is not None:
                raise RuntimeError("graph replay requires unmasked cached single-token decode")
            self._bind(cache)
        if self.graph is None:
            self._capture(x, cache)
        else:
            self.input.copy_(x)
        self.graph.replay()
        self.replays += 1
        return self.output


class _DecoderGraphs:
    """Leave growing KV, RoPE, attention scores, embedding lookup and the head eager."""

    def __init__(self, model, *, projections=False, precompute_pairs=False):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

        self.vocabulary_cache = None
        self.parts = []
        self.precompute_pairs = precompute_pairs
        for layer in model.modules():
            if not isinstance(layer, Qwen3_5DecoderLayer):
                continue
            if layer.block_type == "linear_attention":
                self.parts.append(_GraphPart(layer, layer.linear_attn.layer_idx))
            else:
                if projections:
                    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        self.parts.append(_GraphPart(getattr(layer.self_attn, name)))
                self.parts.append(_GraphPart(layer.mlp))
        if not self.parts:
            raise ValueError("--cuda-graphs requires a Qwen3.5 decoder")

    @contextmanager
    def active(self):
        with ExitStack() as stack:
            if self.vocabulary_cache is not None:
                stack.enter_context(self.vocabulary_cache.active())
            for part in self.parts:
                module = part.module
                if "forward" in vars(module):
                    stack.callback(setattr, module, "forward", module.forward)
                else:
                    stack.callback(delattr, module, "forward")
                module.forward = part
                part.replays = 0
                if part.index is not None:
                    stack.callback(setattr, part, "request_cache", None)
            yield

    def check(self, prompt=PROMPT, updates=UPDATES):
        if any(part.replays != updates for part in self.parts):
            raise RuntimeError("incomplete CUDA graph replay")
        lengths = []
        for part in self.parts:
            if part.state is None:
                continue
            if len(part.storage) == 3:
                lengths.append(part.storage[-1])
            elif part.request_cache is None or part.request_cache.get_seq_length() != prompt + updates:
                raise RuntimeError("hybrid cache did not advance through every token")
        if lengths and not (torch.stack(lengths) == prompt + updates).all():
            raise RuntimeError("recurrent cache did not advance through every token")
        return sum(part.replays for part in self.parts)


def _continuation(model, ids, session, hooks, layers, greedy_updates=0):
    """Synchronise at the prompt boundary and after the last cache update."""
    keyword, has_positions = _decode_parameters(model)
    updates = greedy_updates or UPDATES
    mask = ids.new_ones((1, PROMPT + updates))
    positions = torch.arange(PROMPT + updates, device=ids.device)[None, :]
    options = {"use_cache": True}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        options["logits_to_keep"] = 1
    entropy = {"prefill": Counter(), "decode": Counter()}
    phase = "prefill"

    def record(layer, _inputs, _outputs):
        entropy[phase][layer.last_backend] += 1

    for layer in layers:
        hooks.callback(layer.register_forward_hook(record).remove)
    cache = session.cache
    logits = []
    start = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    for stop in range(PROMPT, PROMPT + updates + 1):
        if cache is not None:
            options[keyword] = cache
        if has_positions:
            options["position_ids"] = positions[:, start:stop]
        if start and greedy_updates:
            tokens = logits[-1].argmax().reshape(1, 1)
        else:
            tokens = ids[:, start:stop]
        out = model(input_ids=tokens, attention_mask=mask[:, :stop], **options)
        cache = _output_cache(out)
        if session.cache is not None and cache is not session.cache:
            raise RuntimeError("model replaced the selected packed cache")
        logits.append(out.logits[0, -1].detach())
        del out
        start = stop
        if stop == PROMPT:
            torch.cuda.synchronize()
            split = time.perf_counter()
            phase = "decode"
    torch.cuda.synchronize()
    end = time.perf_counter()
    if hasattr(cache, "get_seq_length") and cache.get_seq_length() != PROMPT + updates:
        raise RuntimeError("KV cache did not advance through every token")
    measured = {
        "prefill_seconds": split - begin,
        "decode_seconds": end - split,
        "prefill_tokens_per_second": PROMPT / (split - begin),
        "decode_tokens_per_second": updates / (end - split),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scalar": dict(session.scalar),
        "kv": dict(session.kv),
    }
    return measured, logits, entropy


def _validate_dispatch(mode, entropy):
    prefill = entropy["prefill"]
    decode = entropy["decode"]
    expected = "cuda_replay" if mode == "replay" else "cuda_fused"
    if (
        not prefill
        or set(prefill) != {"cuda_replay"}
        or decode != {expected: prefill["cuda_replay"] * UPDATES}
    ):
        raise RuntimeError(f"unexpected {mode} entropy dispatch {entropy}")


def _head(mode, variant):
    if variant is None:
        return nullcontext()
    from rotquant.scalar_cuda import head_variant

    return head_variant(variant if mode in ("head", "graphs") else "baseline")


def _run(model, ids, layers, mode, *, warmup=False, graphs=None, head=None, greedy_updates=0):
    """Use a fresh cache per request. Dispatch hooks run only during eager warmup."""
    decoder = entropy_cuda.variant(mode) if mode in ("baseline", "previous") else nullcontext()
    with (
        decoder,
        _head(mode, head),
        packed_inference(
            model, backend="cuda", kv_config="selected", replay=mode == "replay", strict=True
        ) as session,
        ExitStack() as hooks,
    ):
        if graphs is not None:
            hooks.enter_context(graphs.active())
        measured, logits, entropy = _continuation(
            model, ids, session, hooks, layers if warmup else (), greedy_updates
        )
        if warmup:
            _validate_dispatch(mode, entropy)
            measured["entropy"] = entropy
        if graphs is not None:
            measured["graph_replays"] = graphs.check(updates=greedy_updates or UPDATES)
        if (
            graphs is not None
            and graphs.vocabulary_cache is not None
            and session.scalar.get("cached_head") != (greedy_updates or UPDATES)
        ):
            raise RuntimeError("expected one cached W6 head per update")
        if head and mode in ("head", "graphs") and not session.scalar.get("head_w6"):
            raise RuntimeError("requested W6 head was not dispatched")
        return measured, torch.stack(logits).cpu()


def _prepare_graphs(model, ids, layers, graphs, head):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        entropy_cuda.graph_capture(precompute_pairs=graphs.precompute_pairs) as pairs,
    ):
        graphs.pairs = pairs
        warm, reference = _run(model, ids, layers, "graphs", warmup=True, head=head)
        start = time.perf_counter()
        capture, result = _run(model, ids, layers, "graphs", graphs=graphs, head=head)
        seconds = time.perf_counter() - start
    torch.cuda.current_stream().wait_stream(stream)
    if not _difference(result, reference)["bitwise_equal"]:
        raise RuntimeError("graph preparation changed eager logits")
    return {
        "preparation_request_seconds": seconds,
        "vocabulary_cache_bytes": graphs.vocabulary_cache.nbytes if graphs.vocabulary_cache else 0,
        "captured_parts": len(graphs.parts),
        "cached_pair_tables": len(graphs.pairs),
        "pair_table_bytes": entropy_cuda.pair_table_bytes(graphs.pairs),
        "recurrent_blocks": sum(part.index is not None for part in graphs.parts),
        "preparation_replays": capture["graph_replays"],
        "eager_warmup_dispatch": {k: warm[k] for k in ("entropy", "scalar", "kv")},
    }


def _warm(model, ids, layers, mode, graphs, head):
    print("Warming up", mode, flush=True)
    if mode == "graphs":
        return _prepare_graphs(model, ids, layers, graphs, head)
    warmup, _ = _run(model, ids, layers, mode, warmup=True, head=head)
    return {
        "first_prefill_seconds": warmup["prefill_seconds"],
        "warmup_dispatch": {k: warmup[k] for k in ("entropy", "scalar", "kv")},
    }


def _modes(previous, skip_baseline, head, graphs):
    modes = [] if skip_baseline else ["baseline"]
    if previous:
        if "previous" not in entropy_cuda.VARIANTS:
            raise ValueError("this build has no previous entropy variant")
        modes.append("previous")
    if not modes:
        raise ValueError("--skip-baseline requires --previous")
    return (
        modes + ["tuned"] + (["head"] if head else []) + (["graphs"] if graphs else []) + ["replay"]
    )


def _summarize(model, layers, results, logits):
    for result in results.values():
        for phase in ("prefill", "decode"):
            metric = phase + "_tokens_per_second"
            result["median_" + metric] = statistics.median(t[metric] for t in result["rounds"])
    values = {mode: torch.stack(out) for mode, out in logits.items()}
    pairs = [(m, "replay") for m in values if m != "replay"]
    fused = [m for m in values if m != "replay"]
    pairs += [(m, prior) for i, m in enumerate(fused) for prior in fused[:i]]
    result = {
        "cache_policy": model._rotquant_cache_policy,
        "entropy_layers": len(layers),
        "logits_dtype": str(values["tuned"].dtype),
        "modes": results,
        "comparisons": {f"{a}_vs_{b}": _compare(values[a], values[b]) for a, b in pairs},
    }
    for a, b in pairs:
        if b != "replay":
            result[f"{a}_speedup_over_{b}"] = {
                phase: results[a][f"median_{phase}_tokens_per_second"]
                / results[b][f"median_{phase}_tokens_per_second"]
                for phase in ("prefill", "decode")
            }
    return result


def _locked_continuation(args, digest):
    report = json.loads((args.model.parent / "report.json").read_bytes())
    if digest != report["export"]["manifest_sha256"] or report["runtime"]["policy"] != "fp16":
        raise ValueError("expected the locked FP16 cache benchmark")
    probe = report["reference_probe"]
    row = json.loads(args.data.read_bytes())["documents"]["long_test"][0]
    tokens = torch.tensor([row["input_ids"]])
    if probe["prompt_tokens"] != 2032 or probe["decode_tokens"] != 16 or tokens.size(1) != 2048:
        raise ValueError("unexpected held-out continuation")
    return tokens, probe["perplexity"]


def _fused_check(model, continuation, graphs, head):
    """Compare the cached held-out predictions with the preceding fused implementation."""
    from rotquant.auto_runtime import _paired_scores, _probe_inputs, _replay

    tokens, source_ppl = continuation
    ids, prompt = _probe_inputs(model, tokens, lambda: None)
    updates = ids.size(1) - prompt
    with (
        entropy_cuda.variant("previous"),
        _head("previous", head),
        packed_inference(model, backend="cuda", kv_config="selected", replay=False, strict=True),
    ):
        _, previous = _replay(model, ids, prompt, "fp16", lambda: None)
    with (
        _head("head", head),
        packed_inference(model, backend="cuda", kv_config="selected", replay=False, strict=True),
        graphs.active() if graphs else nullcontext(),
    ):
        _, tuned = _replay(model, ids, prompt, "fp16", lambda: None)
        calls = graphs.check(prompt, updates) if graphs else 0
    scores = _paired_scores(previous, tuned, ids[0, prompt:].cpu())
    return {
        "source_perplexity": source_ppl,
        "previous_fused_perplexity": scores["dense_perplexity"],
        "perplexity": scores["perplexity"],
        "increase": scores["perplexity"] / source_ppl - 1,
        "bitwise_equal_to_previous": torch.equal(previous, tuned),
        "graph_replays": calls,
        "prompt_tokens": prompt,
        "decode_tokens": updates,
    }


def _greedy(model, ids, graphs, head, updates, repeats):
    """Fixed-length greedy continuation with argmax included in wall time."""
    mode = "graphs" if graphs else "head" if head else "tuned"
    rounds = {"previous": [], mode: []}
    reference = None
    for i in range(repeats):
        for key in tuple(rounds) if i % 2 == 0 else tuple(reversed(rounds)):
            timing, logits = _run(
                model,
                ids[:, :PROMPT],
                [],
                key,
                graphs=graphs if key == "graphs" else None,
                head=head,
                greedy_updates=updates,
            )
            if reference is None:
                reference = logits
            if not torch.isfinite(logits).all() or not torch.equal(logits, reference):
                raise RuntimeError("greedy logits changed relative to the previous fused decoder")
            rounds[key].append(timing)
            print(
                f"greedy {key} {i + 1}/{repeats} decode {timing['decode_tokens_per_second']:.2f} tokens/s",
                flush=True,
            )
    return {
        "updates": updates,
        "includes_argmax": True,
        "stop_at_eos": False,
        "generated_ids": reference[:-1].argmax(-1).tolist(),
        "all_logits_bitwise_equal": True,
        "rounds": rounds,
        "median_decode_tokens_per_second": {
            k: statistics.median(t["decode_tokens_per_second"] for t in r)
            for k, r in rounds.items()
        },
    }


@torch.inference_mode()
def benchmark(
    model,
    ids,
    repeats,
    *,
    previous=False,
    skip_baseline=False,
    head=None,
    cuda_graphs=False,
    continuation=None,
    greedy_updates=0,
    graph_projections=False,
    precompute_pairs=False,
    cache_vocabulary=False,
):
    modes = _modes(previous, skip_baseline, head, cuda_graphs)
    layers = [layer for layer in model.modules() if isinstance(layer, EntropyLinear)]
    if not layers or any(layer.fallback or layer._fp_cache is not None for layer in layers):
        raise ValueError("expected a packed entropy checkpoint without dense fallback")
    graphs = (
        _DecoderGraphs(model, projections=graph_projections, precompute_pairs=precompute_pairs)
        if cuda_graphs
        else None
    )
    if cache_vocabulary:
        from rotquant.scalar_cuda import CachedW6Head

        if graphs is None or head != "w6":
            raise ValueError("--cache-vocabulary requires --cuda-graphs and --head-variant w6")
        graphs.vocabulary_cache = CachedW6Head(model.lm_head.owner)
    results, logits = {}, {mode: [] for mode in modes}
    for mode in modes:
        results[mode] = {**_warm(model, ids, layers, mode, graphs, head), "rounds": []}
    for i in range(repeats):
        # Rotate order to spread timing slots across modes.
        offset = i % len(modes)
        for order, mode in enumerate(modes[offset:] + modes[:offset]):
            timing, values = _run(
                model, ids, layers, mode, graphs=graphs if mode == "graphs" else None, head=head
            )
            timing["order"] = order
            results[mode]["rounds"].append(timing)
            logits[mode].append(values)
            print(
                f"{mode} {i + 1}/{repeats} prefill {timing['prefill_tokens_per_second']:.2f} "
                f"decode {timing['decode_tokens_per_second']:.2f} tokens/s",
                flush=True,
            )
    extra = {}
    if continuation is not None:
        extra["fused_continuation"] = _fused_check(model, continuation, graphs, head)
    if greedy_updates:
        extra["greedy"] = _greedy(model, ids, graphs, head, greedy_updates, repeats)
    return {
        **extra,
        "cold_prefill": {
            "mode": modes[0],
            "seconds": results[modes[0]]["first_prefill_seconds"],
            "scope": "First model forward after loading, including any kernel compilation.",
        },
        **_summarize(model, layers, results, logits),
    }


def verify_replay(model, args, digest):
    """Require the tuned replay kernel to preserve every locked document score."""
    from rotquant.auto_eval import evaluate
    from rotquant.auto_search import fingerprint
    from rotquant.inference import joint_replay

    report = json.loads((args.model.parent / "report.json").read_bytes())
    if digest != report["export"]["manifest_sha256"]:
        raise ValueError("verification report belongs to a different checkpoint")
    data = json.loads(args.data.read_bytes())["documents"]
    result = {}
    with torch.inference_mode(), joint_replay(model, strict=True, attention=False):
        for split in ("test", "long_test"):
            rows = [torch.tensor([row["input_ids"]]) for row in data[split]]
            if (
                fingerprint([x.tolist() for x in rows])
                != report["dataset"]["splits"][split]["digest"]
            ):
                raise ValueError("frozen tokens differ from locked run")
            scores = evaluate(model, rows)
            scores["increase"] = scores["ppl"] / report["baseline"][split]["ppl"] - 1
            locked = report["held_out"][split]
            scores["matches_lock"] = (
                scores["tokens"] == locked["tokens"]
                and scores["document_nll"] == locked["document_nll"]
            )
            result[split] = scores
            print(split, scores["increase"], scores["matches_lock"], flush=True)
    with args.output.with_suffix(".replay.json").open("x") as out:
        json.dump(result, out, allow_nan=False, indent=2)
    if not all(row["matches_lock"] for row in result.values()):
        raise RuntimeError("tuned replay changed locked held-out scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--greedy-updates",
        type=int,
        default=0,
        help="also time fixed-length argmax decoding vs previous fused",
    )
    parser.add_argument("--previous", action="store_true", help="include the prior tuned kernel")
    parser.add_argument(
        "--skip-baseline", action="store_true", help="use --previous as the control"
    )
    parser.add_argument(
        "--cuda-graphs", action="store_true", help="also replay fixed Qwen3.5 decoder blocks"
    )
    parser.add_argument(
        "--graph-projections",
        action="store_true",
        help="capture Q/K/V and output linears around dynamic attention",
    )
    parser.add_argument(
        "--precompute-pairs", action="store_true", help="keep pair tables alive during graph replay"
    )
    parser.add_argument(
        "--cache-vocabulary",
        action="store_true",
        help="also keep an FP16 copy of the W6 head on the GPU for graph-mode decode",
    )
    parser.add_argument("--head-variant", choices=["w6"], help="also measure a tuned W6 head")
    parser.add_argument("--verify-replay", action="store_true")
    parser.add_argument(
        "--verify-fused",
        action="store_true",
        help="score the locked 2,032 + 16 token cached probe on fused decode",
    )
    parser.add_argument(
        "--vision-source", type=Path, help="compare vision outputs to the frozen FP16 model"
    )
    args = parser.parse_args()
    if (args.precompute_pairs or args.graph_projections) and not args.cuda_graphs:
        parser.error("graph optimisations require --cuda-graphs")
    if args.repeats < 1 or args.greedy_updates < 0:
        parser.error("--repeats must be positive and --greedy-updates nonnegative")
    if args.output.exists():
        parser.error("choose a fresh --output file")
    if not torch.cuda.is_available() or not torch.version.cuda or not entropy_cuda._nvcc():
        parser.error("native CUDA and nvcc are required")
    os.environ["ROTQUANT_DISABLE_FAST_HADAMARD"] = "1"
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, True)
    ids, source_row = _inputs(args.data)
    digest = _sha256(args.model / MANIFEST_NAME)
    lock = args.model.parent / "selection-lock.json"
    if lock.exists() and json.loads(lock.read_bytes())["manifest_sha256"] != digest:
        raise ValueError("checkpoint manifest differs from selection lock")
    model = load_packed_model(args.model, device="cuda", fallback=False).eval()
    result = {
        "manifest_sha256": digest,
        "data_sha256": DATA,
        "selection_source_row": source_row,
        "prompt_tokens": PROMPT,
        "forced_updates": UPDATES,
        "repeats": args.repeats,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "entropy_dispatch_sha256": _sha256(Path(entropy_cuda.__file__)),
        "entropy_kernel_sha256": _sha256(Path(entropy_cuda.__file__).with_suffix(".cu")),
        "timing": "Batch 1, fresh cache per request, synchronised wall time per phase. Medians exclude warmup and graph capture. No sampling.",
        "control": "Packed replay uses native reconstruction and PyTorch reductions. Baseline and tuned use native fused reductions.",
        "head_variant": args.head_variant,
        **benchmark(
            model,
            ids.cuda(),
            args.repeats,
            previous=args.previous,
            skip_baseline=args.skip_baseline,
            head=args.head_variant,
            cuda_graphs=args.cuda_graphs,
            continuation=_locked_continuation(args, digest) if args.verify_fused else None,
            greedy_updates=args.greedy_updates,
            graph_projections=args.graph_projections,
            precompute_pairs=args.precompute_pairs,
            cache_vocabulary=args.cache_vocabulary,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(
        {k: v for k, v in result.items() if "_speedup_over_" in k},
        result["comparisons"],
        flush=True,
    )
    if args.verify_replay:
        verify_replay(model, args, digest)
    if args.vision_source:
        from scripts.probe_joint_vision import vision_probe

        vision = vision_probe(model, args.vision_source)
        with args.output.with_suffix(".vision.json").open("x") as out:
            json.dump(vision, out, allow_nan=False, indent=2)
        print(vision["pooler_output"]["all"], flush=True)
    exact = all(
        v["all"]["bitwise_equal"]
        for k, v in result["comparisons"].items()
        if not k.endswith("_vs_replay")
    )
    if args.verify_fused:
        check = result["fused_continuation"]
        print(check, flush=True)
        exact &= check["bitwise_equal_to_previous"] and check["increase"] < 0.02
    return 0 if exact else 2


if __name__ == "__main__":
    raise SystemExit(main())
