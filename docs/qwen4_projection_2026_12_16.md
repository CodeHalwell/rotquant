# Qwen4-35B-A3B from BF16 at 12 GB, 16 December 2026

The **11.994 GB entropy-coded package** reduced the C4 development
perplexity increase from **18.34% to 13.75%** against BF16. Across 25
short texts in five domains, the increase fell from **20.26% to 13.42%**.
The earlier 11.992 GB candidate measured **+13.99% on 512 fresh
documents**. The 2% target remains unmet. Keep the published models for
serving.

[Aggregate results and hashes](../research/results/qwen4_projection_2026_12_16.json)
· [Build and evaluation commands](qwen4_source_sdk.md#spend-protected-bf16-savings-on-individual-expert-projections)
· [Earlier direct study](qwen4_adaptive_2026_12_15.md)

## What changed

We used the original Qwen text weights at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. The lossless DFloat11
cache represents 111,036,131,864 source bytes with 75,004,151,093 encoded
bytes. We recovered BF16 values exactly before quantising them. The starting
expert codes came from the earlier direct build using the llama.cpp IQ
encoder. No Unsloth weights enter the pipeline.

The limit was **11,994,454,509 bytes**, the size of the published 12 GB
model. Each measurement counts the complete text package, including the
full trellis10 n-gram table, tokenizer, calibration, scales and manifests.
The entropy package uses 11,994,169,534 bytes, leaving 284,975 bytes.
That is 89.20% smaller than the source text tensors. Vision, multi-token
prediction, KV cache and working memory are outside this comparison.

1. **Broader calibration.** We added 64 passages across eight languages,
   with multilingual prose, maths, code and tool use. We used 48 for
   fitting and 16 for selection alongside the earlier 96 fit windows and
   16 C4 selection windows. The number of experts seen in fitting rose from
   10,079 to 10,208 of 10,240. We reserved corrections for 120 specialist
   experts and retained the original IQ precision for every expert.
2. **Independent gate, up and down corrections.** We scored all eight ways
   to correct those three projections for each of 1,449 shortlisted
   experts. A constrained allocation selected 142 gate, 139 up and 319 down
   corrections across 342 experts. Each correction uses a sign bit and
   one FP16 scale per 128 weights. DFloat11 reduced the BF16 router and
   shared expert payload from 293,765,120 to 201,159,266 bytes.
3. **Attention and teacher recovery.** Moving the input embedding from
   W5 to W4 paid for W5 full-attention query, key, value and output
   projections. The output head stayed at W5. We fitted per-expert gains
   to the BF16 mixture evaluated on the compressed model's activations.
   Moving 40% towards the fitted values changed 9,990 gains. The full
   update won on pooled selection perplexity but regressed on code, so
   the domain-aware selection rule chose the smaller update.
4. **Spend the recovered bytes.** A separate calibration fitted four FP16
   vocabulary vectors on 64 training windows. Encoding IQ data with rANS
   saved another 231,980,974 bytes. Together with the BF16 savings, this
   funded 1,111,519 corrections across 4,467 experts. The allocation chose
   315,697 gate rows, 317,026 up rows and 478,796 down columns. Each
   correction covers 2,048 weights and costs 292 bytes including the index.

The CPU loader decodes one layer at a time. rANS preserves the quantised
codes exactly. The quantisation itself loses information. The experiment
did not measure GPU memory, Metal throughput or chat quality.

## Development results

The two development sets used 32 C4 windows of 128 tokens (4,064 targets)
and 25 authored excerpts of 90 tokens (2,225 targets). Changes are relative
to the same BF16 teacher on each set. KL, top-1 agreement and top-eight
expert overlap below are for C4. The individual neuron and calibrated
head variants branch from the same whole-projection build. The entropy variant combines the
calibrated head with the larger allocation of individual corrections.

| Package | GB | C4 PPL | C4 change | Five domains | KL | Top-1 | Route overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 text tensors | 111.036 | 13.778 | — | — | 0 | 100% | 100% |
| Adaptive IQ | 11.990 | 16.305 | +18.34% | +20.26% | 0.474 | 70.45% | 77.70% |
| Whole projections and gentle gains | 11.992 | 16.107 | +16.90% | +16.52% | 0.457 | 71.11% | 78.36% |
| Individual neurons on 35 layers | 11.992 | 16.074 | +16.67% | +16.98% | 0.454 | 71.24% | 78.41% |
| Calibrated head on whole projections | 11.994 | 16.021 | +16.28% | +15.20% | 0.453 | 70.92% | 78.36% |
| rANS, individual neurons on 40 layers and calibrated head | 11.994 | 15.672 | +13.75% | +13.42% | 0.427 | 71.38% | 78.95% |
| Same package with 247 refitted gains | 11.994 | 15.670 | +13.73% | +13.44% | 0.427 | 71.46% | 78.95% |

The entropy package beat adaptive IQ on 28 of 32 C4 windows and 19 of 25
other passages. Relative to adaptive IQ, perplexity fell 3.88% on C4
(paired 95% interval 2.16% to 5.59% lower) and 5.69% on the other texts
(2.12% to 9.30% lower). Relative to BF16, the upper one-sided 95% bound
on C4 was still **+17.73%**. The comparisons reuse development data.

| Group, five texts each | BF16 PPL | Adaptive IQ | Entropy package | Change vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| Tool use | 17.011 | 19.644 | 18.481 | +8.64% |
| Code | 12.612 | 17.150 | 16.277 | +29.06% |
| Maths | 5.178 | 6.014 | 5.818 | +12.36% |
| Multilingual | 15.732 | 20.045 | 17.684 | +12.41% |
| Document excerpts | 12.684 | 13.731 | 13.442 | +5.97% |

The largest remaining gap is on code. Corrections on individual neurons
without the extra entropy savings made that group worse, at +35.98%.
The entropy build recovered most of that loss but still trailed the
whole-projection build with output calibration (16.167 PPL). Those five
examples warrant a larger code benchmark. They cannot establish the rate
of looping in generated answers. Compared with the calibrated whole
projections, the entropy build improved two code passages and regressed
on three. The next experiment should reserve complete down projections
for experts frequently used by code, with a paired control at the same size.

We measured the share of squared routing scores assigned to each expert
in the code calibration windows. We flagged experts with a share above
1/512 and more than twice their share on the 96 earlier fit windows.
These 1,939 experts accounted for 64.16% of that routing measure on code
and 11.72% on the earlier windows, averaging across layers. Only 65 of
the 160 highest-ranked code specialists received a complete down
correction in the whole-projection trial. This suggests a testable
allocation change. It does not establish the cause of the code gap.

### Second teacher fit

We held the output calibration constant and fitted a second set of
per-expert gain adjustments on the entropy model's own activations. The
full update reduced local error in all 40 layers by an average of 3.71%
but increased selection perplexity by 0.81%. Keeping the average expert
amplitude fixed passed the local check on just one layer, changing 247
gains. This reduced selection perplexity by 0.048%. On the development
sets, C4 improved by 0.017 percentage points and the other domains
worsened by 0.028 points. The refit used 11,994,169,561 bytes. Keep the
entropy build before the second fit as the comparison for the next
experiment. Layer reconstruction error alone was a poor selection rule.

## Fresh evaluation

We froze the 11,992,213,379-byte whole-projection build before opening
English C4 shard 00521. The original holdout ledger reserved 512 distinct
URL and window pairs. We excluded prior reservations, calibration and
development sequences and shared 13-token spans. Each model scored the
same 65,024 targets. Both the point estimate and one-sided 95% upper bound
must be below +2%. The bootstrap resamples complete documents 2,000
times with seed 17. Subsequent development builds do not use these losses.

| Fresh metric | Measured value |
| --- | ---: |
| BF16 perplexity | 15.5551 |
| Whole projections and gentle gains | 17.7317 |
| Perplexity change | **+13.9928%** |
| One-sided 95% upper bound | **+15.3397%** |
| Teacher KL over the full vocabulary | 0.42235 |
| Top-1 agreement | 70.78% |
| Top-eight route overlap | 78.47% |

The candidate failed both thresholds. The run completed with the expected
numerical failure status. We verified the frozen model and reservation,
matched teacher and student inputs, and recomputed the perplexity changes
and routing overlap from the saved scores. The final receipt digest is
`6e5e4436d9a6f530128302cfef95d6164ee8680aeca00343e9fa0ea8e5383b51`.
The entropy package has development measurements only. A different model
would need its own unused shard for fresh confirmation.

## Storage and reproducibility

The local study is `runs/qwen4-projection-20261216-4I7kTCUf`. We retired
3,035 obsolete weight files and archives. Their logical size was 243.89 GB.
The filesystem reported 31.17 GB free before removal and 115.51 GB after,
a gain of 84.34 GB. Shared file extents account for much of the difference.
All 902 checked JSON records retained their hashes. The local inventory
and deletion journal are alongside `cleanup.json`. The published models,
BF16 cache, direct parent, evaluation inputs, ledger, scores and benchmarks
were retained. Rebuild retired variants from the saved recipes in a new
directory. A retained manifest alone does not constitute a loadable model.
