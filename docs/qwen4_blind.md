# Qwen4-35B-A3B at 11.994 GB on 512 fresh English documents

14–15 December 2026 · [Results and per-document losses](../research/results/qwen4_blind_2026_12_14.json) · [Previous checkpoint](qwen4_trellis.md)

**The measured increase was 1.9752% on the Colab T4 and 1.9769% on the Mac.** Both passed the preselected threshold of less than 2% on these documents. The T4 margin was 0.0248 percentage points. The paired 95% interval extends above 2%, so the experiment leaves open whether the average increase stays below 2% on other English documents.

## Blind results

All comparisons use the same 65,024 next-token targets. The original BF16 text weights provide the common reference.

| Checkpoint and execution | Decimal GB | Perplexity ↓ | Change vs BF16 | Paired 95% interval |
|---|---:|---:|---:|---:|
| Original BF16, T4 | 111.0361 | 15.20532 | — | — |
| Previous balanced model, Mac | 11.9875 | 15.56661 | +2.3760% | +1.35% to +3.44% |
| Selected model, Mac | 11.9945 | 15.50591 | +1.9769% | +0.95% to +3.04% |
| **Selected model, T4** | **11.9945** | **15.50566** | **+1.9752%** | **+0.96% to +3.05%** |

The strongest result is the improvement over the previous checkpoint on the same Mac runtime. Perplexity fell **0.3899%** (paired 95% interval −0.4945% to −0.2890%), with lower loss on 323 of 512 documents. The T4 result is close to the threshold. Leaving out one document at a time gave increases from 1.7970% to 2.0437%, with 52 of 512 such subsets reaching 2% or more. All 512 documents count in the reported result.

## What changed

The [balanced parent](qwen4_trellis.md) already included a calibrated router, routed and shared expert scaling, an English frequency prior and a 10-bit-state trellis for the n-gram table. We kept those weights and the complete table, then made two changes.

1. Scaled the layer 1 PLE value projection by 0.94 and stored it in BF16 at the original dimensions.
2. Added a confidence-dependent output adjustment. The frozen coefficients use the current position's probability distribution, including its concentration and probability mass on newline tokens. The graph reads no future labels or other positions. Reserved vocabulary logits pass through unchanged.

The [fit](../scripts/qwen4_confidence_fit.py) used 640 training documents and 81,280 targets from C4 shard 00514. The frequency features during fitting excluded 768 reserved training documents. The final projection uses the full training prefix. Replaying the saved training draws reproduced all 62 coefficients and the [fit file](../research/results/qwen4_confidence_fit_2026_12_14.json) byte for byte.

We evaluated 13 PLE adjustments, five regression variants and five combinations of calibration and PLE scaling on the two older development sets. The winning combination reduced pooled development perplexity from 16.5044 to 16.4295. On 64 new development documents the exported model scored 15.67155 versus 15.76529 for the parent. We selected the lower development perplexity under 12 billion bytes and froze the model, native runtime, development receipt and final input hashes before scoring the blind set. The parent was retained as a control.

## Size and reproducibility

| Component | Bytes |
|---|---:|
| GGUF including the confidence head | 9,273,238,624 |
| All 128 n-gram shards and table manifest | 2,721,215,557 |
| Top-level manifest | 328 |
| **Text checkpoint** | **11,994,454,509** |

This leaves 5,545,491 bytes below the decimal limit. The new checkpoint adds 6,952,965 bytes to its parent. The original text tensors, including the full n-gram table, total 111,036,131,864 bytes. The resulting compression factor is **9.26×**, an **89.20%** storage reduction. These sizes exclude the serving runtime and KV cache.

- The [split builder](../scripts/qwen4_recovery_blind.py) used English C4 shards 00515 for development and 00516 for confirmation. It checked prior evaluation rows and 9,558 full frequency-training documents, rejecting matching URLs or 13-token spans. The longest observed exact overlap for the final set was 11 tokens. The documents were unseen during RotQuant calibration and selection. Overlap with Qwen pretraining is unknown.
- Each document contributed its first 128 re-tokenized tokens, with independent context and 127 predictions. Perplexity is the exponential of pooled mean negative log likelihood. Each interval resamples paired document losses 2,000 times with seed 17.
- Both T4 runs completed 40 layers with PyTorch 2.14.1+cu130. The [source](../scripts/qwen4_recovery_teacher.py) streamed BF16 weights into FP32 computation. The [compressed run](../scripts/qwen4_hybrid_teacher.py) decoded the verified GGUF and trellis rows for the same FP32 computation. It read only configuration and inventory information from the source cache. Both runs peaked at 9,064,185,856 bytes of PyTorch GPU allocations. This measures streamed evaluation memory. The optional native CUDA build was stopped after the GGML decoder was available.
- The Mac used the [native calibration graph](../integrations/llama.cpp/rotquant-qwen4-confidence.patch) in the custom llama.cpp build. A separate Low-reasoning chat smoke test decoded 105 tokens at 86.98 tokens/s and 1,160 tokens at 78.56 tokens/s. Two turns give a functional check only. The 14.998 GB default remains unchanged.

The [exporter](../scripts/qwen4_confidence.py) takes the verified balanced checkpoint, training prefix and tokenizer. The exported manifest SHA-256 is `3118aaf96126ef05f11529389816c7961ca64ab23d9f2355928d82b0e4871c22`. The result file contains the split and selection hashes, both T4 layer traces, runtime identities, document means, paired intervals and development trials. The final split is now spent. Use new documents for the next confirmation.
