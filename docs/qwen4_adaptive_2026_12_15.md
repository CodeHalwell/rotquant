# Qwen4-35B-A3B from BF16 at the 12 GB limit

**Keep the published model.** The best new direct build under the
11,994,454,509-byte expanded limit on C4 scored **+15.46%** versus BF16,
down from **+29.23%** for the earlier direct model. It performed worse on
the five-domain set than the new adaptive build without binary replacements.
Use the 11.990 GB adaptive model as the baseline for the next
mixed-domain experiment. All new builds missed the 2% target in development.

[Machine-readable results and hashes](../research/results/qwen4_adaptive_2026_12_15.json)
· [Reproduction and loading](qwen4_source_sdk.md#redistribute-the-12-gb-expert-budget)
· [Previous matched experiment](qwen4_matched_2026_12_15.md)

## Paired results

The primary comparison covers 32 C4 documents, with 4,064 next-token
predictions for each model. The changes are relative to the same BF16
teacher. Upper is the one-sided 95% upper bound on the C4 change.
The five-domain change uses a separate set of 25 authored texts.
KL, top-1 agreement and top-eight routing overlap refer to C4.

| Model | Expanded GB | C4 PPL | C4 change | Upper | Five domains | KL in nats | Top-1 | Routes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 text tensors | 111.036 | 13.778 | — | — | — | 0.0000 | 100.00% | 100.00% |
| Earlier direct IQ | 11.968 | 17.805 | +29.23% | +35.22% | +44.26% | 0.5464 | 68.33% | 76.39% |
| Adaptive IQ | 11.990 | 16.305 | +18.34% | +22.91% | +20.26% | 0.4737 | 70.45% | 77.70% |
| Reallocated 20 layers | 11.986 | 15.907 | +15.46% | +19.93% | +29.63% | 0.4447 | 71.11% | 78.28% |
| Reallocated 40 layers | 11.981 | 16.088 | +16.77% | +24.49% | +111.50% | 0.4471 | 71.06% | 78.66% |
| Lossless transfer, 1,004 corrections | 12.435¹ | 15.778 | +14.52% | +18.76% | +16.52% | 0.4108 | 72.24% | 78.77% |
| 13 GB control | 12.999 | 15.428 | +11.98% | +15.96% | +13.58% | 0.3716 | 72.93% | 79.97% |
| 14 GB control | 13.999 | 14.833 | +7.66% | +11.25% | +8.65% | 0.3222 | 75.12% | 81.08% |

¹ We streamed the complete corrected model through the encoder, hash and
decoder. Every reconstructed file matched. The stream measured
**11,994,226,637 bytes** and expands to **12,434,548,337 bytes**.
This passes the transfer limit only. We retained the expanded model
and recorded the stream digest without saving a second full copy.
Relative to adaptive IQ the change was −3.23% on C4
(95% interval −4.66% to −1.80%, 25 wins)
and −3.11% on the five domains (17 wins).

Adaptive IQ beat the earlier direct build on 28 of 32 C4 documents
and all 25 authored texts, decreasing perplexity by 8.43% and 16.63%
respectively. The 20-layer swap then cut C4 perplexity by a further
2.44% (95% interval −4.30% to −0.62%) but increased it by 7.79% on
the other texts. The SDK's `review_qwen4_transfer` also caught two
regressions hidden by the corrected model's average gains. Compared with
adaptive IQ, perplexity increased by 0.35% on maths and 2.67% on the
document excerpts. Each estimate uses five short texts.

### Comparison with the published model

The published hybrid has matching saved scores for the last 16 C4
documents only. On that common subset BF16 scored 17.137,
the published hybrid 17.352 (+1.26%),
the earlier direct build 21.316, adaptive IQ 20.105,
the 20-layer swap 19.762 and the 40-layer swap
20.218. The 1,004-correction model scored
19.624 on this same subset. These 16 documents
are included in the 32 above and add no independent evidence.

## Transfer to five domains

Each group contains five 90-token passages. We scored all 2,225
next-token targets against the full vocabulary. These are perplexities.
The document excerpts do not measure long-context behaviour.

| Group | BF16 | Earlier IQ | Adaptive | 20 layers | 40 layers | 1,004 corrections | 13 GB | 14 GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tool use | 17.011 | 22.500 | 19.644 | 20.080 | 21.018 | 18.575 | 17.955 | 17.351 |
| Code | 12.612 | 20.076 | 17.150 | 16.902 | 16.940 | 16.196 | 15.836 | 15.137 |
| Maths | 5.178 | 6.530 | 6.014 | 7.217 | 8.114 | 6.035 | 5.886 | 5.765 |
| Multilingual | 15.732 | 28.225 | 20.045 | 21.104 | 191.359 | 18.604 | 18.592 | 17.101 |
| Document excerpts | 12.684 | 16.635 | 13.731 | 15.701 | 16.970 | 14.098 | 13.466 | 12.963 |
| All 25 | 11.726 | 16.915 | 14.102 | 15.201 | 24.800 | 13.664 | 13.318 | 12.740 |

## What changed in the 12 GB build

All new weights and residuals come from the original Qwen BF16 text
checkpoint at `c93e56b88723044caa5fb44d752795e41f7a0cc8`. We reused the
[verified DF11 teacher cache](qwen4_source_sdk.md#capture-the-teacher-once-with-dfloat11)
and the direct IQ encoder. The published hybrid supplied a size target,
the starting precision pattern and a control for comparison. No quantised
Unsloth weights enter the build.

We kept the [previous IQ formats](qwen4_matched_2026_12_15.md#what-we-compared)
for the initial adaptive model. It spends 7,398,752,256 bytes on routed
experts, 2,721,214,050 on the full trellis10 n-gram table and 1,563,244,590 on
the body. It also includes the tokenizer, routers, shared experts, gains and
manifests. The body uses signed 128-element Hadamard rotations, W4 codes,
W5 vocabulary matrices, W5 for 80 mixer down projections and W6 for the two
final mixer projections. The indexer projections, shared experts and routers
retain source precision. Vision, multi-token prediction, KV cache and runtime
workspace are outside this text-model budget. Against the original BF16 text tensor
bytes, the 11.990 GB adaptive package is 9.26× smaller, a reduction of 89.20%.

1. **Cover more experts.** We grew the fit set from six to 96 windows of
   128 tokens. Six came from the original fit, 16 from C4 development,
   50 from WikiText-2 training and 24 from the pinned llama.cpp sources.
   We excluded shared 13-token spans when adding prose and code. Eight
   different windows made the per-layer choices. The teacher visited
   10,079 of 10,240 experts during the fit, up from 8,026.
2. **Fit the stored scales.** We used routed second moments and a pooled
   prior for gate/up, propagated quantisation error across 256-column
   blocks with damped input covariance, then refitted the FP16 block
   scales with ridge regularisation. We used 64 pooled examples alongside
   each expert's own routes. Down projections saw the repaired intermediate
   activations. The rounded scales won on 39 layers. Layer 4 kept the
   original scales. Mean layer mixture NMSE fell from 0.21515 to 0.19111.
3. **Calibrate full trajectories.** We compared five routing and expert
   profiles, each at seven logit scales. The selected multipliers were
   0.85 for the router, 0.925 for routed contributions, 1.025 for shared
   contributions and 0.97 for logits. At identical layer-zero inputs,
   rescaling the router changed the mixture weights on all 2,048 tokens
   and changed no top-eight assignments. Later layers used the student's
   own activations and routes.
4. **Reallocate bytes.** We ranked experts by squared teacher routing
   weight, normalised within each layer and weighted by that layer's
   mixture error. A correction stores the sign of the BF16 minus decoded
   IQ weight, plus one FP16 mean absolute error per 128 weights. This
   adds 1.125 bits per weight, or 442,368 bytes per expert before IDs.
   The larger controls corrected 2,280 and 4,540 experts, covering
   65.0% and 86.8% of squared routing mass averaged across layers.

### What went wrong when we paid for corrections with binary experts

At the original byte cap we tried replacing both projections of less
frequently selected experts with binary weights. Every layer tested 24,
48, 72, 96, 120 and 144 replacements, spending the freed bytes on as
many corrections as would fit. A swap needed more than 0.5% lower
aggregate squared error and wins on at least five of eight windows.
The first package changed 20 layers, replacing 2,112 experts and
correcting 1,253. The second kept those changes, tested the other
20 layers and finished with 3,600 replacements and 2,236 corrections.

| Search on 16 C4 documents | Perplexity | vs BF16 |
| --- | ---: | ---: |
| BF16 | 17.628 | — |
| Adaptive before output calibration | 19.823 | +12.45% |
| Adaptive after calibration | 19.306 | +9.52% |
| 20 layers reallocated | 18.844 | +6.90% |
| 40 layers reallocated | 18.408 | +4.43% |
| 13 GB control | 17.766 | +0.78% |
| 14 GB control | 17.562 | −0.37% |

The search order failed to transfer. The 40-layer change improved 23 of
32 C4 documents versus adaptive IQ but lost enough on the others to
leave the paired change at −1.33% (95% interval −4.59% to +3.25%).
On multilingual texts its perplexity jumped from 20.05 to 191.36.
A global adjustment to the binary group's contribution did little.
The 0.75×, 1.25× and residual-only 1.08× variants scored 18.379,
18.476 and 18.657 on search respectively. The first gain did not
survive the paired uncertainty penalty, so we exported none of them.

The table shows the share of **teacher top-eight slots** assigned to the
binary-only group, counting each slot equally. It measures exposure to
a precision change. It does not establish what caused each loss.

| Reallocated layers | Fit | Search | C4 comparison | Five domains | Maths | Multilingual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 4.60% | 5.23% | 6.36% | 18.87% | 25.67% | 18.75% |
| 40 | 6.60% | 7.48% | 9.09% | 28.62% | 37.25% | 37.86% |

We also simulated five changes to the ranking at fixed counts. Ranking
by the highest normalised importance across the four fit sources cut
five-domain exposure from 28.62% to 27.59% but increased C4 exposure
from 9.09% to 9.55%. Protecting every unseen expert raised both figures.
These are route counts only. We did not repack or score those alternatives.

### What the local tests missed

* Eleven of twelve sampled experts were active in the 16 search windows.
  Across 2,101 dispatches on layers 0, 24 and 39, squared-routing-weighted
  output NMSE fell from 0.24318 to 0.16408. The published control scored
  0.18249. The direct model won this local metric and still lost on
  full-model perplexity. The probe feeds each expert the teacher's inputs.
* One Bayesian and one random follow-up scored 19.574 and 20.123 at their
  best logit scales. Neither improved on 19.306. A teacher-fitted rank-12
  correction used 3,935,096 bytes and cut local NMSE to 0.18724. Its best
  search perplexity was 20.352. These were regression fits with fixed
  rotations, without a new learned-rotation or QAT training run.
* With neutral gains, restoring the BF16 head alone scored 19.659 and
  restoring the body and head scored 19.070. Restoring only the addressed
  n-gram rows scored 19.202, compared with 19.823 for the quantised model.
  These diagnostics change the byte budget and their effects cannot be added.
* A 2,122,152-byte learned n-gram correction improved row NMSE by 1.20%
  overall and 0.62% on 28,696 disjoint rows. It increased perplexity at
  all seven scales. The best result was 19.412. Caching the top 14,500
  addresses from a 22-window fit would cover only 2.28% of the 30,706
  unique search addresses.

### Lossless storage as a separate budget

We compressed the adaptive IQ package with DFloat11 on BF16 tensors
and rANS on selected byte streams. We separated IQ block lanes by their
physical layout before coding and kept unprofitable blocks literal.
All 175 files decoded to their original hashes. Framing included,
11,990,368,069 bytes became **11,550,044,729 bytes**. The 440.32 MB
saving includes 231.98 MB from IQ lanes, 105.29 MB from BF16 and
60.76 MB from the n-gram magnitude stream.

We then spent that space on 1,004 corrections without replacing any
expert with binary-only weights. We fixed the original adaptive profile
before scoring and assigned at least eight corrections per layer. We
counted all 216 files, including the additional manifest, the expert
IDs, scales and stream headers. The expansion required for inference
still matters. A smaller transfer size alone does not reduce resident
memory.

## Evaluation and next experiment

The reproducibility checks passed 552 focused tests. Two CUDA-only
tests were skipped. Ruff passed on 81 Python files.

The run directory is `runs/qwen4-adaptive-20261215-7HA0wzr1`.
The earlier parent is `runs/qwen4-matched-20261215-KsEKYE9A`.
The comparison uses the Mac's M5 Max CPU. The teacher and student
share the token order and target positions. Every student follows
its own routing trajectory. Perplexity is the exponential of mean
next-token negative log likelihood. We resampled whole document pairs
2,000 times with seed 17. KL is teacher to student. All GB are decimal.

C4 indices 0–15 contributed to calibration, 16–31 to search and
32–63 to comparison. Earlier studies had used some of these documents.
We left the fresh confirmation ledger untouched. Confirmation requires
both a point estimate and its one-sided 95% upper bound strictly below
2% on fresh documents. These experiments establish no generation,
repetition, native speed, GPU allocation or fresh-quality result.

For the next 12 GB build, include disjoint maths and multilingual
calibration passages before ranking experts. Compare a minimum IQ
precision per specialist with a scheme that corrects individual
projections instead of both matrices. Require improvement on a separate
multilingual development slice before broadening the swap. Freeze the
chosen package before using any new confirmation documents.
