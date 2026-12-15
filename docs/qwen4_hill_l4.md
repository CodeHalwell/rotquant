# Qwen4-35B-A3B at 15–20.75 GB

**13 December 2026 · Colab NVIDIA L4 · 40 layers · text only**

[Interactive comparison](../research/results/qwen4_35b_a3b_hill_2026_12_13.html) · [Measurements and paired intervals](../research/results/qwen4_35b_a3b_hill_2026_12_13.json) · [Earlier checkpoint](qwen4_full_l4.md)

## Quality at each size

**The smallest checkpoint is 14.999 GB. The best RotQuant perplexity is 19.770 at 20.749 GB.** All four trials exceeded the 2% increase limit on 24 pooled windows. The 17.998 GB follow-up is the fastest measured here and reduced pooled perplexity from 20.163 to 19.971 relative to the first 18 GB allocation.

The reference scores were 31.6426 on the original eight documents, 14.9508 on the additional 16 and 19.1955 pooled. The percentage columns compare each model against the matching source pass. Negative means lower perplexity.

| Text checkpoint | GB | Original 8 | Additional 16 | Pooled PPL | Pooled change | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| RotQuant E15 | 14.999 | +2.17% | +10.71% | 20.690 | +7.79% | +2.09 to +15.84% |
| RotQuant B18, W6 body | 17.998 | +1.01% | +5.59% | 19.971 | +4.04% | −0.03 to +8.73% |
| RotQuant E18, W5 body | 17.999 | +2.17% | +6.50% | 20.163 | +5.04% | +0.68 to +10.26% |
| RotQuant E20, 20.75 GB budget | 20.749 | −0.26% | +4.66% | 19.770 | +2.99% | −1.07 to +7.77% |
| Unsloth UD-IQ1_S | 21.272 | −3.41% | +0.22% | 19.003 | −1.01% | −5.13 to +2.69% |
| Unsloth UD-Q2_K_XL | 27.682 | −5.66% | −4.34% | 18.278 | −4.78% | −6.66 to −2.98% |

E15 is 45.81% smaller than our earlier 27.679 GB checkpoint and 29.49% smaller than the complete IQ1_S download. After subtracting the GGUF’s unused MTP weights, those savings against IQ1_S are 27.84% for E15, 13.41% for B18 and only 0.17% for E20. E20’s pooled perplexity is 4.04% higher than IQ1_S. The pairwise 95% interval spans −1.26% to +10.48%.

The extra documents changed the conclusion for E20 and B18. Two windows, C4 rows 869 and 883, contributed 85.7% of E20’s **net** excess negative log likelihood. All documents remain in the comparison. A larger untouched corpus would give a more reliable estimate of the gap.

## What changed on the second pass

The base plans used all four precisions for each gate, up and down projection as candidates. E15 selected ternary for 17,412 projections. E18 used it once. E20 selected at least W3 for every down projection. Counts include all 30,720 routed projections.

| Trial | Ternary | W2 | W3 | W4 | Layer files, GB | Body, GB | Table, GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| E15 | 17,412 | 8,956 | 3,847 | 505 | 8.657 | 1.728 | 4.600 |
| E18 | 1 | 18,045 | 9,778 | 2,896 | 10.917 | 1.728 | 5.340 |
| B18 | 1 | 18,045 | 9,778 | 2,896 | 10.917 | 2.062 | 5.005 |
| E20 | 0 | 4,080 | 19,276 | 7,364 | 13.334 | 2.062 | 5.340 |

The checkpoint totals also include the tokenizer and model manifest. Each checkpoint contains 173 files.

**Moving bytes to the dense weights helped at 18 GB.** The B18 follow-up kept the expert files unchanged and moved the body and both vocabularies from W5 to W6. It changed 37 table shards in order of additional squared error per byte saved, leaving 58 ternary and 70 W2 shards. This saved 335.01 MB in the table and spent 333.78 MB on the body. B18 used 1.23 MB less space and reduced pooled perplexity by 0.95% relative to E18 (paired interval −2.35% to +0.43%). This follow-up reused the same test windows after seeing the first result. The comparison measures the combined change to both components.

**Restoring expert weight magnitude did not help.** We measured the RMS loss of the exact CUDA codec on 65,536 synthetic Gaussian groups and tried no correction, halfway and full correction with per-precision codebooks. A correction had to reduce mean loss and improve at least five of eight calibration windows. All three trials retained the original codebooks.

| Fitting-window PPL | Unchanged | Half correction | Full correction |
|---|---:|---:|---:|
| E15 | 24.318 | 24.468 | 25.044 |
| E18 | 23.318 | 23.456 | 23.824 |
| E20 | 22.337 | 22.473 | 22.430 |

## Routing, memory and inference

| Trial | Top 1 | Top 8 retained | Layers offloaded | Resident GB | Peak GB | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| E15 | 76.16% | 81.40% | 0 | 18.68 | 18.89 | 216.07 | 6.97 |
| E18 | 81.79% | 85.46% | 0 | 20.94 | 21.15 | 227.11 | 6.72 |
| B18 | 82.31% | 85.86% | 0 | 20.94 | 21.15 | 228.17 | 7.31 |
| E20 | 84.84% | 87.69% | 7 | 21.06 | 21.51 | 123.32 | 6.46 |

Each row covers 983,040 expert choices on 3,072 input tokens. The B18 model retained 843,994 of those choices. All four models matched the corresponding uncached argmax on all eight checked continuation positions. The logits had small numerical differences (relative RMSE below 1.1 × 10⁻⁶).

Memory figures use PyTorch allocations on the L4. Resident is the allocation change from loading the model. Peak is the highest allocation in the three timed requests. The n-gram cache used about 16.79 MB of GPU memory. For E20, 2.287 GB of packed expert banks stayed on the host. The recurrent operations used Transformers’ reference PyTorch implementations. The G4 and A100 were unavailable.

## What was compressed

The Qwen4-35B-A3B text path here includes all 40 decoder blocks, every one of the 10,240 routed experts, the full 128-shard n-gram table, both vocabulary matrices, the remaining text body, tokenizer and manifests. It excludes vision and multi-token prediction (MTP). The original text inventory occupies 111,036,131,864 bytes, including the large conditional embedding table. GB is decimal throughout.

* The CUDA fitter rotates groups of 128 with a signed Hadamard transform. It tries three starting scales per precision, four for ternary, performs four least-squares updates and checks error after rounding scales to FP16. The fused inference kernel reads each selected projection directly. Five trits share a byte. A ternary group costs 26 code bytes and two scale bytes, or 1.75 bits per weight before layer metadata.
* Each expert has three independent precision choices for gate, up and down. For each candidate we measured the error introduced by changing just that projection in the original expert. We used at most 64 strong calibration calls per expert, preserving the total squared routing weight. We normalised errors by layer and shrank sparsely observed estimates towards each role’s mean. A global byte penalty plus a final upgrade pass assigned the 30,720 projections. The learned routers and shared experts retain their original BF16 weights.
* The n-gram table uses one rotation per shard and one FP16 scale per row. A sampled error ranking assigned 112 ternary and 16 W2 shards to the smaller table. The larger table uses 24 ternary, 100 W2 and four W3. At inference the table is memory-mapped, with a 65,536-row GPU cache. Reported lookup traffic counts logical reads and can include pages already in host RAM.
* The dense body has 306 quantised matrices, including the separate input and output vocabularies. Loading expands them to BF16, then builds the FP32 evaluation body. This makes checkpoint size, measured resident GPU bytes and runtime speed separate results.

## Measurement protocol

The fit used eight C4 calibration documents. The original eight evaluation windows match the [earlier 27.679 GB run](qwen4_full_l4.md). We fixed three base recipes before scoring and added 16 disjoint test windows. Each 128-token window starts a fresh context and contributes 127 next-token losses. Pooled perplexity is the exponential of the mean of 3,048 token losses. The intervals use 2,000 paired whole-document bootstrap draws with seed 17. These are short-context text measurements.

We ran both [Unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) through llama.cpp 1.1.1 (1579b0254) on Apple Metal. The comparator checks identical input IDs, source rows, saved NLLs, teacher copies and file hashes. Each GGUF pair includes its 11,520,258,240-byte IQ4_NL n-gram file. The totals also include 486,792,192 bytes of unused MTP tensors. Subtracting just those tensors gives 20.786 GB for UD-IQ1_S and 27.195 GB for UD-Q2_K_XL. Throughput is reported only for RotQuant on the Colab NVIDIA L4.

For throughput, each request consumes a 128-token prompt and runs 32 greedy cached updates at batch one. After one warm request, the table shows medians of three repeated requests. Each starts with fresh model state and a warm n-gram row cache. Top-eight retention counts how many of the original experts appear in the candidate’s top eight at each token and layer. It is independent of their order.

## Verification

The transfer preserved each model’s file bytes. We reconstructed all 120 base layer files from shared transport chunks and verified the individual SHA-256 hashes against the Colab locks, all per-projection plans, the complete tables and both bodies. A separate local rebuild of B18 reproduced the Colab lock. The previous 27.679 GB run remains unchanged.

The local focused run had 148 passes and 13 CUDA skips. Ruff formatting, lint and the complexity check passed. On Colab the base suite passed 151 tests, followed by focused runs of 50 and 21 tests as calibration and reallocation were added. These suites overlap.

## Reproducing the run

The archived replay kit contains inference, rebuild and GGUF scoring commands. Its model weights and raw losses are separate from the published measurements. Use a fresh output directory per run.

With the replay kit as `RUN`, first unpack the pinned source bundle or use this checkout. The fitter expects Linux, CUDA and nvcc. The reference inputs, token IDs and audit are in the bundle. The numeric results record package versions and SHA-256 digests.

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 ROTQUANT_DISABLE_FAST_HADAMARD=1
python -m scripts.prepare_qwen4_full --audit audit --records records.json --cache cache
python -m scripts.qwen4_hillclimb --cache cache --work fitted --baseline baseline --extra extra.json
```

The base fitting and evaluation entry point is [qwen4_hillclimb.py](../scripts/qwen4_hillclimb.py). The [scale sweep](../scripts/qwen4_small_recover.py) and [body and table reallocation](../scripts/qwen4_small_rebalance.py) consume sealed base checkpoints. The [paired comparison](../scripts/qwen4_small_compare.py) checks the scores against the raw next-token losses before the [offline report](../scripts/qwen4_small_report.py) renders them.

The next experiment should compare changes to the body and table separately under the same expert allocation. A useful calibration objective would estimate the effect on the next layer’s routing as well as the local expert output. Evaluate the selected checkpoints on new documents, keeping the current 24 as a regression set.
