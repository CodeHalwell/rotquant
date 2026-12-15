# Qwen4-35B-A3B on a Colab T4 with GPU-driven expert selection

14 December 2026 · [Timings, traces and quality results](../research/results/qwen4_decoder_graphs_t4_2026_12_14.json)

**15.08 decode tokens/s** with the 17,999,759,952-byte checkpoint. The fastest configuration, `mapped_combined`, ran 2.99× as fast as eager and 35.8% faster than the graph-only control. All five paths in this final comparison matched the eager reference on the parity checks. The weights and prompt were identical throughout the comparison.

## Matched FP16 comparison

| Execution path | Prefill tok/s | Decode tok/s | Decode range | Peak PyTorch GB | Direct kernel launches/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager | 70.32 | 5.04 | 4.86–5.30 | 13.612 | 6620.5 |
| Graphs with indexed projections | 70.41 | 11.11 | 9.73–11.31 | 13.773 | 1013.5 |
| Graphs with pointwise fusion | 68.63 | 11.05 | 10.34–11.44 | 13.773 | 948.5 |
| Graphs with GPU expert fetch | 86.93 | 14.79 | 14.43–15.10 | 13.964 | 597.5 |
| Graphs with both Triton optimisations | 87.46 | 15.08 | 14.29–15.15 | 13.964 | 597.5 |

One model load, batch one, 128 prompt tokens, 32 greedy cached updates per request. Each variant gets a warmup and three synchronised timed requests with fresh caches. After the eager control we ran the four accelerated variants forwards and backwards. The table reports the median of six timed requests per accelerated variant and three for eager. The range is the minimum and maximum. All requests share a bounded n-gram row cache. Load, compilation and capture are outside the timer. Decode includes argmax and the forward pass for every token, including the last.

The expert fetch accounts for most of the improvement. Pointwise fusion on its own did not improve the median. Its smaller effect alongside the expert fetch is within the observed run-to-run spread. Across both combined batches, all 10,240 block replays and 2,560 indexed projection replays ran without a fallback.

## What the custom kernels changed

* **Expert transfers.** The T4 held 27 expert banks on device. The other 13 previously copied the eight route IDs to Python, gathered each layer's selected weights on the CPU and staged them back to the GPU. The [Triton staging kernel](../scripts/qwen4_speed_stage.py) reads just the selected gate, up and down weights from registered host memory into eight fixed slots. It relocates offsets on device and feeds the existing packed CUDA kernels. This lets graph capture include all 40 MLPs. Each four-step trace recorded 52 staging calls. The [registration scope](../scripts/qwen4_speed_mapped.py) pinned 3.358 GB of existing host tensors and used 177.6 MB of additional GPU buffers. Ordinary prefill still copies complete offloaded banks. Pinned source memory also changes that copy path.
* **Shared expert and correction.** [Two smaller kernels](../scripts/qwen4_speed_fused.py) combine activation products with selected route coefficients, then add the routed output, rank-nine residual and gated shared output. They retain the original projection shapes, nonlinear functions, reduction order and FP32 rounding. Profiling confirmed 160 calls to each kernel per four-step trace.
* **Dispatch.** Direct launches count CPU runtime calls containing `LaunchKernel` during separate four-token Kineto traces. They exclude graph launches. The GPU still runs the kernels inside the graphs. The time between GPU operations fell from 39.8 ms/token with indexed graphs to 15.7 ms/token with GPU expert fetch. This includes profiler overhead and other CPU work.

The 5.005 GB compressed n-gram table remained host-backed. The 18 GB figure is the text checkpoint size. The peak column covers allocated GPU tensors during measured requests. Colab returned HTTP 503 on all six G4 allocation attempts, including the retry after releasing the T4. There is no fully resident G4 result.

## Why wider graphs helped

The [previous T4 comparison](qwen_half_speed_t4.md) reached 5.74 tokens/s by capturing the resident feed-forward branches. We repeated that control and progressively expanded the graphs in one process per dense dtype. All rates below are medians across three timed requests. The two dtypes have different bank placements, so the comparison within each column isolates the runtime change.

| Decode path | FP16 dense, 27 banks resident | FP32 dense, 10 banks resident |
| --- | ---: | ---: |
| Ordinary eager driver | 4.95 | 4.28 |
| Resident MLP graphs | 5.49 | — |
| Decoder block graphs | 9.24 | 5.76 |
| Block graphs plus indexed projections | 11.27 | 6.64 |
| Aggressive Triton fusion, rejected | 11.08 | 6.84 |

The [decoder graphs](../scripts/qwen4_speed_blocks.py) include the recurrent attention updates in 30 layers and the fixed suffix of the other 10. Without mapped staging, each graph stops before an offloaded MLP. The host n-gram lookup, growing KV cache and variable-length attention stay outside capture. [Indexed attention](../scripts/qwen4_speed_indexed.py) graphs the projections and key pooling. All groups fit within the indexer's 2,048-token budget on this workload. It keeps the compression tail current and hands longer contexts back to the regular implementation. The timings say nothing about long-context throughput.

Transformers used its PyTorch implementations of the causal convolution and gated delta rule. The graphs capture that same arithmetic. The GPU still executes those operations on every token.

We tried combining the router and shared projections into one GEMV. All 40 layers kept the original calls after the bitwise probe. That trial measured the indexed path again. The first Triton implementation also combined nonlinear functions and reductions. It generated the same 32 tokens but changed cache tensors and logits by up to 0.568359375 with FP16 dense layers and 0.000007153 with FP32. It remains an explicit experiment under `triton`.

## Quality on the original regression windows

The [routing-aware 18 GB checkpoint](qwen4_routing_l4.md) was reconstructed and checked against the original SHA-256 manifest, including the 128 n-gram shards. All 174 files matched. The dense dtype changes at load time. The compressed experts, router, shared branch and rank-nine correction retain their FP32 arithmetic.

| C4 regression set | Targets | Original FP32 PPL | Compressed, FP16 dense PPL | Change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier 24 | 3,048 | 19.1955 | 19.5735 | +1.97% | −2.59% to +7.30% |
| Later 32 | 4,064 | 14.0262 | 13.9971 | −0.21% | −1.90% to +1.53% |
| Pooled 56 | 7,112 | 16.0449 | 16.1604 | +0.72% | −1.54% to +3.30% |

The [scorer](../scripts/qwen4_speed_quality.py) verifies source, document IDs, token IDs and loss hashes before comparing with both stored FP32 runs. The pooled FP16 result was 0.13% below the same compressed checkpoint with FP32 dense layers (16.1812). The intervals use 2,000 paired document bootstrap samples with seed 17. These 56 windows have all been evaluated before. The pooled estimate meets the 2% target, while the upper confidence bound exceeds it.

Perplexity measures teacher-forced full sequences after restoring ordinary execution. The decode accelerators only change single-token calls. The [parity check](../scripts/qwen4_speed_check.py) compares each implementation with eager at the same dtype. It checks the 32 greedy IDs, then separately compares all prefill logits, 46,400 prefill expert selections and scores, all 102 cache tensors and every cached logit vector for the 128-token prompt and a reversed 17-token suffix. The first sweep checks four cached updates per prompt and the confirmation checks eight. Decode routing inside the captured graphs is not instrumented. The earlier difference between FP16 cached and full-sequence logits is a separate precision question.

## Reproduce

Use the frozen corrected Qwen4 text model, its corresponding records file and a fresh output path. The Colab environment used PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.27.1 and Triton 3.8.0. The focused run passed 120 tests on the T4 with four native BF16 skips. Local checks passed 88 with 36 skipped. Ruff and complexity checks passed.

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 ROTQUANT_DISABLE_FAST_HADAMARD=1 HF_HUB_OFFLINE=1
python -m scripts.qwen4_speed_sweep --model "$MODEL" --records "$RECORDS" \
  --dtype fp16 --output "$NEW_DIR" --check-updates 8 \
  --modes eager indexed combined mapped mapped_combined mapped_combined mapped combined indexed \
  --trace eager indexed combined mapped mapped_combined
```

Add `--quality` to score the same 56 regression windows. Compare those scores with `python -m scripts.qwen4_speed_quality --prior "$ROUTE_RUN" --candidate "$NEW_DIR/quality.json" --output "$COMPARISON"`. Use an unused comparison filename. Each run writes one JSON per mode, environment details and a completion manifest. A completed sweep can contain rejected experiments. Check the per-mode `accepted` flag before using a timing.

For an already loaded frozen model, use [the scoped wrapper](../scripts/qwen4_speed_sweep.py) on the same single CUDA stream throughout the request. Start with a fresh cache. The mapped modes register all offloaded banks as pinned host memory until the scope ends. Use `indexed` if every bank is resident or host pinning is unavailable. Ordinary model execution is unchanged outside this scope.

```python
import torch
from scripts.qwen4_full_metrics import _generate
from scripts.qwen4_speed_sweep import accelerated

with torch.inference_mode(), accelerated(model, placement["resident_expert_banks"], mode="mapped_combined"):
    _generate(model, prompt)  # warm up and capture
    result = _generate(model, prompt)
```
