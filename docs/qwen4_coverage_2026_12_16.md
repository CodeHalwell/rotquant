# Qwen4 at 12 GB · expert coverage and source precision

[Verified measurements](../research/results/qwen4_coverage_2026_12_16.json) · [Reproduction commands](qwen4_source_sdk.md#compare-wider-coverage-with-stronger-penalties) · [Previous experiments](qwen4_joint_codes_2026_12_16.md)

**None of the 11 direct builds or the separate Q4 hybrid qualified for fresh evaluation.**
To qualify, a package had to fit the byte limit, lower C4 perplexity and
keep pooled perplexity on the five other domains at or below the top-16
control. We ranked the Q4 hybrid separately.

The unanimous selection produced the lowest C4 perplexity, **15.315**
versus **15.413** for the control and **13.778** for BF16. Its gap to BF16
fell from **+11.87% to +11.16%** on C4 but rose from **+8.16% to +8.30%**
across the other domains. Both paired intervals include zero.

The most recent fresh result for the direct control remains **+8.94%**
on 512 C4 documents from shard 00524, with a one-sided 95% upper bound
of **+9.91%**. Both the point estimate and the upper bound must be below
2% to pass.

## What changed

The direct builds start from original Qwen BF16 tensors at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8`, stored losslessly with
DFloat11. We kept the protected down projections, sparse corrections,
refitted body and compressed n-gram table of the
[combined parent](qwen4_codedown_2026_12_16.md). The direct search can
keep or change each gate group, up group or both while preserving the
shared scale of their original 256-weight blocks. Each decision covers
32 weights in each projection. The matched control is the
[previous top-16 model](qwen4_joint_codes_2026_12_16.md#follow-up-with-groups-of-32-weights),
called `fine` in the receipts.

All results below are **development measurements**. Each package ran
all 40 layers on the Mac CPU with independent routing and the same BF16
teacher. The English C4 panel has 32 documents and 4,064 predictions.
The second panel has five examples each of code, maths, tool use,
multilingual text and document excerpts, totalling 2,225 predictions.
Both percentage columns are relative to BF16. KL uses the full vocabulary
in nats. KL, top-1 and top-eight expert overlap use C4.

| Model | Bytes | C4 PPL | C4 change | Five-domain change | Code PPL | KL | Top-1 | Expert overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 111,036,131,864 | 13.778 | — | — | 12.612 | 0 | 100% | 100% |
| Top-16 control | 11,994,156,848 | 15.413 | +11.87% | +8.16% | 14.770 | 0.41060 | 72.27% | 79.73% |
| Wider coverage | 11,994,134,598 | 15.383 | +11.65% | +8.30% | 14.736 | 0.41124 | 72.05% | 79.85% |
| Stronger penalties | 11,994,156,787 | 15.440 | +12.07% | +8.09% | 14.767 | 0.41209 | 71.97% | 79.73% |
| Mixed experts | 11,994,135,015 | 15.401 | +11.78% | +8.50% | 14.652 | 0.41221 | 71.60% | 79.86% |
| Unanimous | 11,994,142,893 | 15.315 | +11.16% | +8.30% | 14.611 | 0.41140 | 71.80% | 79.85% |
| Early | 11,994,150,787 | 15.369 | +11.55% | +8.28% | 14.596 | 0.41258 | 71.75% | 79.84% |
| Late | 11,994,148,981 | 15.391 | +11.71% | +8.37% | 14.739 | 0.40939 | 72.34% | 79.74% |
| Strong fallback | 11,994,142,950 | 15.366 | +11.52% | +8.46% | 14.756 | 0.41256 | 71.68% | 79.85% |
| Five panels | 11,994,135,690 | 15.394 | +11.73% | +8.45% | 14.618 | 0.41340 | 71.92% | 79.83% |
| Strict | 11,994,156,365 | 15.408 | +11.83% | +8.77% | 14.635 | 0.41425 | 72.00% | 79.80% |
| Output refit | 11,994,156,870 | 15.526 | +12.69% | +8.65% | 14.792 | 0.42384 | 72.00% | 79.73% |
| Wide, five penalties | 11,994,135,038 | 15.391 | +11.71% | +8.26% | 14.732 | 0.41143 | 71.78% | 79.84% |
| Q4 hybrid | 11,994,430,358 | 15.469 | +12.27% | +10.68% | 15.268 | 0.41307 | 71.90% | 79.48% |

The limit is 11,994,454,509 decimal bytes, including tokenizer, manifest,
all routed and shared weights, n-gram table, vocabulary, calibration,
scales and corrections. About 11.994 GB represents 10.80% of the original
111,036,131,864 text bytes, or 9.26× smaller. Vision, multi-token prediction
weights, runtime buffers and KV cache are outside the text package. These
are research packages. The measurements do not establish llama.cpp
throughput or chat quality. The published models are unchanged.

## What the paired comparisons show

| Model | C4 change vs control | 95% interval | Pooled change vs control | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Wider coverage | -0.20% | -0.99% to +0.61% | +0.13% | -1.41% to +1.61% |
| Stronger penalties | +0.18% | -0.09% to +0.47% | -0.07% | -0.50% to +0.34% |
| Mixed experts | -0.08% | -0.88% to +0.69% | +0.31% | -1.33% to +1.82% |
| Unanimous | -0.63% | -1.35% to +0.16% | +0.13% | -1.33% to +1.53% |
| Early | -0.29% | -0.98% to +0.48% | +0.11% | -1.26% to +1.41% |
| Late | -0.14% | -0.43% to +0.12% | +0.19% | -0.18% to +0.57% |
| Strong fallback | -0.31% | -0.99% to +0.45% | +0.27% | -1.11% to +1.63% |
| Five panels | -0.12% | -0.82% to +0.57% | +0.27% | -1.22% to +1.70% |
| Strict | -0.04% | -0.72% to +0.75% | +0.57% | -0.74% to +1.99% |
| Output refit | +0.73% | +0.42% to +1.07% | +0.46% | +0.12% to +0.81% |
| Wide, five penalties | -0.14% | -0.88% to +0.58% | +0.09% | -1.44% to +1.56% |
| Q4 hybrid | +0.36% | -1.25% to +1.88% | +2.33% | -1.64% to +6.42% |

Each interval is a paired 95% bootstrap interval against the top-16
control on the same documents. These exploratory intervals do not
account for selecting among multiple variants. Code perplexity measures
token prediction on five passages, not execution correctness.

* **Wider coverage** changed 38 layers using the 48 busiest experts plus
  code specialists. **Stronger penalties** kept the 16 busiest experts
  and added 2 and 4 to the movement penalties of 0, 0.25 and 1. Only
  eight layers changed relative to the control. Both wider builds used
  the original 16-expert pilots, then recalculated calibration on the
  actual wider cohort in every layer. New v2 pilot receipts can pin
  the cohort size explicitly.
* **Mixed experts** chose gate and up weights per expert using the error
  after the co-active experts were summed. Although 35 layers selected
  the mixed proposal, only four changed bytes compared with wider coverage.
* **Unanimous** used the wider weights where they beat the combined
  parent on all eight general and four code calibration windows. The
  other 12 layers retained the top-16 control. **Early** and **late**
  restricted those switches to the first or last 20 layers. **Strong
  fallback** kept the stronger-penalty model outside unanimous layers.
  **Wide, five penalties** repeated the 48-expert search with all five
  penalties. Seven layers changed relative to the original wider build.
* **Five panels** compared the wider model directly with the top-16
  control on identical experts. It required lower general and multilingual
  error and no average increase on maths, code and tool use. It widened
  37 layers. Local error fell in every group on average, including 1.52%
  on multilingual material. Full-model multilingual development perplexity
  still increased 0.56% against the control. **Strict** required more
  than 1% less local error in every group. Only nine layers qualified.
* **Output refit** left all expert weights unchanged. It selected a new
  calibration and a 0.95 logit scale together on 32 internal windows,
  after fitting on 64 other windows. Sixteen of the internal windows
  were previously used in backbone fitting. Neither panel was a fresh
  test. The selected refit increased C4 perplexity by 0.73% against the
  control (paired interval +0.42% to +1.07%).

## How much can selection alone recover?

We asked how well a selector could do if it knew the losses in advance.
For each development document, we took the smallest mean negative log
likelihood across the top-16 control and the 11 direct challengers.
We averaged those losses over equal-length documents and exponentiated
once. Even with hindsight, C4 perplexity was **15.111 (+9.68%)** and
pooled perplexity was **12.348 (+5.30%)**. These figures apply to
choosing one existing build per document. They leave open what changing
the weights or combining layers could achieve.

The [routing diagnostic](../research/results/qwen4_coverage_diagnostic_2026_12_16.json)
records the mean fraction of the BF16 teacher's eight chosen experts
also selected by each model, grouped by zero-based layer index.

| Panel and model | 0–9 | 10–19 | 20–29 | 30–39 | Lowest single layer |
| --- | ---: | ---: | ---: | ---: | ---: |
| C4, top-16 | 85.18% | 79.32% | 76.19% | 78.24% | 23 at 71.98% |
| C4, unanimous | 85.33% | 79.43% | 76.32% | 78.31% | 23 at 72.24% |
| Five domains, top-16 | 83.27% | 76.22% | 73.18% | 77.34% | 17 at 69.02% |
| Five domains, unanimous | 83.38% | 76.18% | 73.12% | 77.48% | 17 at 68.91% |

The weakest ten-layer group was 20–29 on both panels. We decoded
`gate.weight` in every layer of the control and all 12 new packages.
[All 520 router matrices](../research/results/qwen4_coverage_routers_2026_12_16.json)
matched the original BF16 tensor hashes. The model applies a 0.85
multiplier to these weights. At fixed inputs, a positive multiplier
preserves the ranking in exact arithmetic but changes the probability
assigned to each expert. These changed probabilities can affect later
layers. We should measure how much the hidden states have drifted before
each router. Increasing the stored precision of the router would restore
no missing weights.

## What changes the expert output?

We [replayed the top-16 control](qwen4_source_sdk.md#isolate-routing-and-expert-error-on-the-top-16-control)
through layer 29 and captured its inputs, native routes and routed outputs
at layer 17 and layers 20–29. At each of these 11 layers, we compared
three substitutions with the BF16 teacher's probability-weighted expert
output before adding the shared expert. We kept the control's per-expert
gains and routed output multiplier in each substitution. Only the
unchanged control passed its hidden state to the next layer.

| BF16 data substituted | Reduction in routed output MSE, mixed | Reduction in routed output MSE, code |
| --- | ---: | ---: |
| Expert IDs and routing probabilities | 14.37% | 15.58% |
| Expert weight matrices alone | 16.62% | 15.34% |
| Inputs, expert IDs and routing probabilities | **64.70%** | **63.40%** |

Each percentage is one minus the mean of the 11 ratios of altered to
native mean squared error. The mixed panel uses all 128 positions in each
of eight calibration windows. The code panel uses the 32 positions per
window with saved BF16 features in each of four code windows. Teacher
features were stored in BF16 and control features were captured in FP32.
[All 11 layers](../research/results/qwen4_coverage_dispatch_2026_12_16.json)
had the lowest error with teacher inputs and routes on both panels.

Most of the improvement came when the experts also received the
teacher's input. That points to errors accumulated earlier in the model.
The substitutions use teacher data at inference time for diagnosis.
They cannot be deployed as a standalone compressed model, and the
reductions do not measure perplexity.

## Separate Q4 hybrid

The [source-tier pilot](qwen4_tier_sample.md) motivated a full comparison
using the pinned Unsloth UD-Q4_K_XL shard. We rebuilt all **10,240**
routed experts and jointly searched the gate and up codes for **729**.
The body and n-gram table came from the direct parent. The source shard
was 24,719,106,144 bytes. Its SHA-256 and the digest of each of 120
routed banks were verified. The builder used local tensors through layer
23 and streamed the remaining 16 layers from the same revision.

The **11,994,430,358-byte** hybrid recorded **+12.27% C4 and +10.68%
pooled**. Relative to the direct top-16 control, code perplexity rose
3.38%, multilingual rose 10.65% and maths fell 5.38%. The hybrid also
used different calibration inputs, 256-weight decisions and 6,364 fewer
corrections than the combined parent. This compares two complete recipes.
It cannot isolate the effect of starting from Q4.

## Storage and provenance

The study directory is `runs/qwen4-coverage-boQpUAlm`. The original
cleanup removed 2,366 weight files from 14 superseded experiments and
verified 2,173 retained records and logs unchanged. Logical bytes summed
to 167.70 GB. Shared storage on APFS meant the observed free space
increased by **42.69 GB**, from 24.56 to 67.25 GB immediately after
cleanup. Subsequent builds and system swap consumed space. The full Q4
download and all temporary source banks have been released. Each model's
reported size still counts its own complete logical bytes.

* Ranking SHA-256 `6798a759eb0c749d8e721fa1bc61f9af7cc7c28b360a3d9d7e28e12b2158f0e1`
* Development report SHA-256 `e2c15261946c40f40b0d30fa37bcb6c36d1bd8dddd2ea020dabfff57e99cb031`
* Verified Q4 tensor index SHA-256 `10c85135091c8ab626f31dd9ff91aeb2a5df13b41310109a71ca0b891a53d15e`
* All eight prior holdout locks remain in place. No new documents were reserved or scored for confirmation.

## Next experiment

The early-layer variant achieved the lowest code perplexity at 14.596.
Relative to the control, multilingual perplexity rose 1.48% and document
perplexity rose 1.02%. The five-panel experiment also shows how gains
on isolated layers can disappear after routing through the whole model.

Keep the top-16 control fixed. On the 84 fitting windows, estimate
per-channel corrections from the compressed activations to the teacher's
activations. Fold them into the gate and up weights before re-encoding.
Check the result on the 12 calibration windows above and then score the
complete package on the development panels. Keep the byte limit and both
development checks fixed. Reserve fresh documents only for a qualifying
build.

The [activation correction follow-up](qwen4_activation_2026_12_17.md)
completed this experiment. One of nine models qualified for confirmation.
It missed the fresh perplexity target.
