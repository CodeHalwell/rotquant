# Qwen3.5-4B at 2.65 GB on a Colab T4

The complete seed-zero multimodal checkpoint occupies **2,648,647,449 bytes**
including tokenizer, processor, manifest and vision. That is 4.668 bits per
source parameter. It saves 100,139,158 bytes compared with the
[previous 2.75 GB run](joint_4b_t4.md).

[Measurement record](../research/results/qwen35_4b_joint_265_t4_2026_12_13.json) ·
[Separate Qwen4 MoE study](qwen4_moe.md)

## Quality after reloading

| Frozen C4 evaluation | Next-token targets | FP16 PPL | Packed PPL | Change |
|---|---:|---:|---:|---:|
| 24 short windows, 512 tokens each | 12,264 | 13.8314 | 13.9051 | +0.53% |
| 2 long windows, 2,048 tokens each | 4,094 | 23.4885 | 23.8017 | +1.33% |
| Combined by target count | 16,358 | 15.7916 | 15.9073 | +0.73% |
| Separate cached continuation | 16 | 6.5241 | 6.4095 | −1.76% |

The pooled figure uses the target-weighted mean negative log likelihood
before exponentiation. The cached continuation scores the final 16 tokens
of the first long window following a 2,032-token prompt and an FP16 cache.
It overlaps the long evaluation and is excluded from the pooled result.

## What changed

| Attempt | Complete bytes | Selection PPL | Short PPL | Long PPL | Cached PPL | Result |
|---|---:|---:|---:|---:|---:|---|
| W6 vision | 2,648,650,173 | +0.69% | +0.98% | +1.93% | +5.01% | Rejected |
| W5 vision | 2,649,054,799 | +0.68% | +0.83% | +1.75% | +2.59% | Rejected |
| Previous text, mixed W3/W4 vision | 2,648,647,449 | +0.43% | +0.53% | +1.33% | −1.76% | Passed |

The first two attempts each compared six allocations on 16 selection
documents. Each locked a single choice before reloading. Both passed the
two C4 splits and failed the separate cached check. After those failures,
we kept the previous qualifying text allocation intact and changed vision.
All attempts reused the same evaluation documents. These numbers describe
the frozen regression set. An independent generalisation test would require
fresh documents.

The final text allocation has 1 W3, 107 W4, 88 W5 and 4 W6 projections.
Their Huffman payloads, scales, rotations, offsets and tables occupy
1,970,636,128 bytes, saving 41,236,864 bytes against the same fixed-width
fits. The tied vocabulary stays W6. All 200 projection keys match the
earlier selection lock.

The 98 targeted vision matrices now occupy 152,125,536 bytes including
scales, rotation signs and both centroid tables. Attention and the merger
stay W4. For each of the 48 equal-sized vision MLP matrices, the optimiser
measured the increase in normalised squared weight error from W4 to W3.
The 34 lowest increases received W3, leaving 64 W4 matrices in the tower.
This is where the size reduction comes from. Text perplexity does not
measure the effect on image understanding.

## Reproduce

Use the same [frozen seed-zero inputs](joint_4b_t4.md#reproduce), earlier
selection lock and GPU environment. The lock SHA-256 for this run was
`c8e05698ea02dedf65a64a7e3dc4db9c9e649e757bc55de692dca14012025792`.
Use a fresh run directory and a private cache. The runner verifies the
original FP16 reconstruction, token file and prior checkpoint. The lock
identifies the required fits and the optimiser checks their actual cost.

```bash
python -m scripts.optimise_joint_4b \
  --model "$FP16_DIR" --data "$DATA" --prior "$PRIOR_DIR" \
  --cache "$CACHE" --output "$RUN/full3" --max-bytes 2650000000 \
  --vision-bits 4 --vision-w3-mlps 34 --reuse-text "$EARLIER/selection-lock.json"
python -m scripts.bench_joint_checkpoint \
  --model "$RUN/full3/model" --data "$DATA" --output "$RUN/bench.json" \
  --repeats 3 --previous --skip-baseline --head-variant w6 --cuda-graphs \
  --verify-replay --verify-fused --greedy-updates 32 \
  --vision-source "$FP16_DIR/model.safetensors"
```

For the first two trials omit `--reuse-text` and `--vision-w3-mlps`.
Use `--vision-bits 6` or `--vision-bits 5` with a fresh output directory.
Both intentionally exit with status 2 when the cached check fails.

## Verifying what changed

A byte comparison against the earlier 2.75 GB artifact matched all
1,826 non-vision state tensors and all 487 distinct packed vocabulary
tensors. All 26 document scores and the cached continuation perplexity
matched exactly. The earlier W6 vision tower had mean pooled token
cosine 0.9975 against FP16 on synthetic patches. Mixed W3/W4 measured
**0.9166**, with minimum token cosine 0.6778. Retain the earlier model
for image-sensitive applications until real image tasks are evaluated.

## T4 inference

All trials used one request, a 128-token prompt from the selection split
and a fresh cache. Each timing is a median of three synchronised rounds
after warm-up. The forced benchmark consumes eight fixed updates. The
greedy benchmark feeds back each argmax token for 32 steps including
the argmax time. It does not stop at EOS.

The first build measured 8.58 tokens/s with the previous fused kernels,
8.82 with the tuned readers, 8.86 with the new W6 head and 11.60 with
CUDA graphs around the recurrent layers and MLPs. Greedy throughput
with those graphs was 10.78 tokens/s. The fused path reproduced the
previous fused logits exactly on both runs and the 16 cached updates.
Fused cached perplexity was 6.4153, down 1.67% against source FP16.
The packed replay path uses a different reduction and supplied the
perplexities in the quality table.

The second build also captures the Q/K/V and output projections around
full attention, keeps precomputed Huffman symbol-pair tables for graph
replay and uses a device-side lookup for generated W6 vocabulary IDs.
RoPE, dynamic KV updates and the attention operation stay outside the
captured projections. Use the same benchmark command with a new output
path and add `--graph-projections --precompute-pairs`.

| Single-token projection | Previous fused | New fused with prepared pairs | Fixed-width native |
|---|---:|---:|---:|
| W4 gate | 545 µs | 332 µs | 337 µs |
| W5 down | 643 µs | 377 µs | 340 µs |
| W5 recurrent output | 215 µs | 122 µs | 133 µs |

The projection sweep used real layer-zero GPTQ fits with seeded Gaussian
inputs and CUDA events. Each entry is a median across five rounds of
12 repetitions. All three fused results matched the baseline bitwise.

### End-to-end results

| Graph configuration | Prefill tok/s | Forced tok/s | Greedy tok/s | Same-run previous greedy tok/s | Peak PyTorch GB |
|---|---:|---:|---:|---:|---:|
| Recurrent blocks and MLPs | 416.87 | 11.60 | 10.78 | 8.13 | 2.838 |
| Also attention projections, prepared pairs and W6 lookup | 393.49 | 11.17 | 11.68 | 8.39 | 2.839 |
| Also cache the FP16 output head | 418.35 | 13.54 | **12.73** | 8.16 | 4.110 |

The third configuration reached the 12–15 tokens/s range with a 56.1%
greedy speedup relative to its own previous-kernel control. Individual
greedy rates were 12.86, 12.73 and 12.43 tokens/s. The 200 entropy-coded
text projections still execute fused decode. All three builds produced
identical greedy token IDs and matched their previous fused logits on
forced, greedy and cached continuations. Each verified replay reproduced
the 26 locked document scores.

The final build keeps a 248,320 × 2,560 FP16 snapshot of the reconstructed
W6 head in GPU memory. The extra **1,271,398,400 bytes** buy faster
output projections. The checkpoint and packed W6 embedding remain
unchanged. The first head call warms the embedding lookup, then all 32
greedy updates use the cached projection and device-side lookup. The
132 prepared pair tables cost a further 1,114,112 bytes in both later
builds. Peak figures count PyTorch allocations during the benchmark.
CUDA context memory is separate. Head reconstruction, compilation and
graph preparation happen before timing.

To repeat the fastest configuration with the selected model, use a fresh
output file. Omit `--cache-vocabulary` to retain the packed-only memory
profile of the second configuration.

```bash
python -m scripts.bench_joint_checkpoint \
  --model "$RUN/full3/model" --data "$DATA" --output "$RUN/bench3.json" \
  --repeats 3 --previous --skip-baseline --head-variant w6 --cuda-graphs \
  --verify-fused --greedy-updates 32 --graph-projections --precompute-pairs \
  --cache-vocabulary --verify-replay
```

The T4 ran PyTorch 2.14.1+cu130 and Transformers 5.27.1. The final
focused T4 suite passed 121 tests. Local checks passed Ruff formatting
and lint plus 276 tests, with 46 skips. The three exported checkpoints
were downloaded and verified against their locked manifests.
