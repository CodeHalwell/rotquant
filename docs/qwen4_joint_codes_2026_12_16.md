# Qwen4 at 12 GB with joint gate and up quantisation

[Measurements and hashes](../research/results/qwen4_joint_codes_2026_12_16.json)
· [Reproduction commands](qwen4_source_sdk.md#optimise-the-integer-gate-and-up-codes-together)
· [Parent model](qwen4_codedown_2026_12_16.md)
· [Independent hybrid experiment](qwen4_tier_sample.md)

Changing the integer codes of both inputs to the experts' SwiGLU
activation reduced development perplexity on four of five code passages.
The [follow-up with 32-weight groups](#follow-up-with-groups-of-32-weights)
had the lowest development perplexity. Its **11,994,156,848-byte** text
package scored **+8.94% on fresh documents**, above the 2% goal.
The original Qwen4-35B-A3B BF16 text tensors at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8` supplied all weights.
We used a lossless DFloat11 archive of that source. There is no Unsloth
checkpoint in the direct build.

The full text package uses 10.80% of the original 111,036,131,864 bytes,
a 9.26× reduction. The size includes all 40 layers, router and shared
weights, body, vocabulary, n-gram table, correction data, calibration,
tokenizer and manifests. It excludes vision, multi-token prediction, KV
cache and runtime buffers. This is a research checkpoint evaluated with
the Python CPU loader on Apple Silicon. The published models are unchanged.

## Fresh confirmation of the 256-weight search

The first winner weighs 11,994,139,130 bytes. Its perplexity increased
**11.16%** against BF16, with a one-sided 95% upper bound of **12.43%**.

| Measurement | Result |
| --- | ---: |
| BF16 perplexity | 15.7587 |
| Joint-code perplexity | 17.5170 |
| Full-vocabulary teacher KL | 0.39607 nats |
| Top-1 agreement | 71.62% |
| Top-eight expert overlap | 79.95% |

The parent's earlier +10.60% result used a different set of documents.
The paired development comparisons below isolate the change between
these two models. Neither direct candidate cleared the fresh quality gate.

The development ranking selected one frozen model before the new documents
were opened. The shared ledger excluded six earlier sets, development and
calibration material. The evaluation reserved 512 new English C4 documents
from shard 00523, scoring 65,024 next-token predictions on 128-token
windows. Both models compute their own routes. The decision requires
the point change and the one-sided 95% upper bound from 2,000 paired
document resamples with seed 17 to be strictly below +2%.

## Results on identical development documents

The C4 panel contains 32 documents and 4,064 targets. The second panel
contains 25 passages across five domains and 2,225 targets. Each change
is measured against BF16. KL is teacher to student over the full
vocabulary. The last three metrics use C4.

| Model | C4 PPL | C4 change | Five-domain change | Code PPL | KL in nats | Top-1 | Top-eight expert overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 13.778 | — | — | 12.612 | 0 | 100% | 100% |
| Previous combined | 15.474 | +12.31% | +8.59% | 15.007 | 0.4185 | 71.11% | 79.62% |
| **Joint codes on BF16 inputs** | **15.450** | **+12.14%** | **+8.19%** | **14.601** | 0.4155 | 71.41% | 79.77% |
| Joint codes on student inputs | 15.524 | +12.67% | +8.66% | 14.818 | **0.4107** | **71.68%** | 79.81% |
| Router refit alone | 15.553 | +12.88% | +9.08% | 14.803 | 0.4172 | 71.14% | **79.84%** |

We required lower C4 perplexity and no increase on the pooled domain
panel at or under 11,994,454,509 bytes. Only the BF16-input search
qualified. It was also best on code. The router improved overlap and
the student-input search improved KL, but neither improved overall
perplexity. These signals should stay separate in future searches.

Against the parent, the selected model reduced C4 perplexity by 0.16%
(paired 95% interval −0.81% to +0.53%) and pooled domain perplexity by
0.36% (−1.95% to +1.13%). Code improved by 2.71% (−5.86% to −0.16%).
There are just five examples per domain and these intervals do not
adjust for selection. The largest remaining gaps are code and maths.
These results do not measure code execution, chat repetition or speed.

| Domain | Parent PPL | Selected PPL | vs parent | vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| Code | 15.007 | 14.601 | −2.71% | +15.77% |
| Maths | 5.682 | 5.799 | +2.07% | +12.00% |
| Tool use | 17.856 | 17.773 | −0.47% | +4.48% |
| Multilingual | 17.126 | 17.093 | −0.19% | +8.65% |
| Document excerpts | 12.836 | 12.777 | −0.46% | +0.73% |

## How the candidates were built

The [earlier scale-only fit](qwen4_codedown_2026_12_16.md#follow-up-at-the-same-budget)
increased development perplexity. Here each decision can retain a whole
pair of 256-weight IQ blocks, replace either one, or replace both. The
search recalculates the nonlinear activation and scores the change in
squared error after the down projection. It tracks the effects of earlier
decisions on every remaining neuron using the down matrix's Gram matrix.
The C++ sweep is greedy. A test compares it with explicitly projecting
all four choices at each step.

We piloted eight layers using the top 16 experts by calibration traffic
plus code specialists. The full experiment expanded to the top 48 plus
specialists. Each layer competed at penalties 0, 0.25 and 1. Acceptance
required lower error on both calibration panels, improvements on at
least five of eight general windows and three of four code windows, and
a measured byte increase of at most 7,022 per layer. All accepted gate
streams were entropy-coded and verified after decoding. The down
projection, sparse repairs, routing gains and other components stayed
fixed during the two code experiments.

* **BF16 inputs.** Use the original teacher trajectories and generate
  alternative blocks with uniform importance. We screened 1,947 experts.
  The eight-layer pilot reduced mean local error by 2.13% on general
  text and 2.75% on code. The expanded build changed 33 layers, retaining
  seven. Of 7,974,912 block pairs examined, the sweep chose a gate-only
  replacement 632,157 times, up only 479,772 times and both 86,857
  times. The remaining pairs kept the original choice. The final model
  saved 30,401 bytes against the parent.
* **Student inputs.** Capture 84 fit windows from the compressed model
  plus the separate 12 validation windows. Subtract existing corrections
  before generating alternatives and weight inputs by their second
  moments. Score routed rows using the student probabilities squared,
  deployed gains and a temperature correction for the teacher on those
  same selected experts. This proxy cannot restore a missing expert.
  All 40 layers qualified, giving 11,994,168,744 bytes. Local error fell
  5.03% on general text and 6.96% on code. The student pilot uses all
  128 code positions per window, whereas the teacher pilot samples 32.
  Compare the builds using the full-model panels above.
* **Router refit.** Fit a regularised update from 6,144 paired student
  and BF16 calibration inputs per layer. Test the rounded BF16 router on
  1,536 separate inputs. Require lower error over all 256 expert
  probabilities and no loss of top-eight hits on either panel. Twenty-five
  layers qualified, resulting in 11,994,170,239 bytes. The full-model
  C4 regression ruled out combining this refit with the code changes.

## Follow-up with groups of 32 weights

[Second ranking and measurements](../research/results/qwen4_joint_groups_2026_12_16.json)
· [Reproduction commands](qwen4_source_sdk.md#test-smaller-integer-groups-on-development-data)

In the second search we retained each 256-weight block's shared scale
and varied the integer fields for groups of 32 weights independently.
The change increased the number of decisions per neuron from eight to
64. Both the pilot and full run used the top 16 experts plus code
specialists. The first search had expanded to 48. The comparison thus
includes both group size and expert coverage.

The eight-layer pilot lowered local mean squared output error by 4.52%
on general text and 4.90% on code. Across all 40 layers the reductions
were 4.03% and 3.53%. The search updated 36 layers and retained four.
Of the 36 updates, 28 used the strongest tested penalty. The package
weighs **11,994,156,848 bytes**, 297,661 below the cap.

On the same development panels it reached **15.4132 C4 perplexity
(+11.87% vs BF16)** and **12.6827 across five domains (+8.16%)**.
Teacher KL was 0.41060 nats, top-1 agreement 72.27%, and expert overlap
79.73%. Compared with the first winner, C4 fell 0.24% (paired 95%
interval −1.08% to +0.60%) and the domain panel fell 0.03%
(−1.56% to +1.39%). Code PPL rose from 14.601 to 14.770 while maths
fell from 5.799 to 5.705. The small differences support keeping both
checkpoints for further comparisons.

We froze a second ranking using the same development rule. The first
winner and its confirmation stayed untouched. The new reservation on
C4 shard 00524 excludes all seven previous reservations, including 00523.

**The 32-weight model missed the 2% target.** On 512 new documents
(65,024 targets) the verified full-model result was **+8.94%**, with
a **+9.91%** one-sided 95% upper bound.

| Measurement | Result |
| --- | ---: |
| BF16 perplexity | 15.6816 |
| Joint-code perplexity | 17.0840 |
| Full-vocabulary teacher KL | 0.37452 nats |
| Top-1 agreement | 72.45% |
| Top-eight expert overlap | 80.05% |

Both fresh runs used different documents. The 2.21 percentage point
difference between them cannot be attributed to the new grouping alone.
The matched development comparison shows a 0.27 percentage point
decrease in the gap to BF16.

### Stronger penalties on calibration data

The [final eight-layer pilot](../research/results/qwen4_joint_penalties_2026_12_16.json)
added penalties 2 and 4 to the original grid. The original three
settings reproduced their earlier scores, choices and encoded byte
counts exactly. Six layers kept the same selections. Layer 24 selected
penalty 2 and layer 32 selected 4. Both had previously kept the
parent. The mean reduction in local error increased from 4.52% to
4.99% on general text and from 4.90% to 5.09% on code. These are
calibration results only. No new model or fresh score was produced
for this variant.

For a controlled follow-up, compare the same 32-weight, top-16 search
with the wider penalty grid. Test increasing coverage to 48 separately
with the original grid. The next full build did not pass disk preflight.
The writer checked for 29,174,038,715 bytes including 16 GiB for the
runtime and swap. At that check 24.61 GB was free. The lowest reading
during the study was 23.61 GB. We preserved all checkpoints and reports.

The [subsequent coverage study](qwen4_coverage_2026_12_16.md) completed
both comparisons and the full Q4 hybrid after freeing disk space.

## Independent Unsloth comparison

The [21-tier comparison](qwen4_unsloth_elbow.md) and [matched expert
sample](qwen4_tier_sample.md) examined a separate hybrid path. After
repacking 16 experts and jointly optimising their integer codes at equal
bytes, moving from Q4_K_XL to Q6_K_XL reduced mean layer output error by
0.17 percentage points on mixed text and 0.27 on code. Q4 is a candidate
source for a larger hybrid trial. The result does not predict full-model
perplexity. We retained the packed samples separately.

## Reproducibility

* Study directory `runs/qwen4-gate-codes-20261216-dfNbGgKG`
* Frozen ranking SHA-256 `b5704fe2ba1539daccd82a312b3652c6f2e5a55549226f23affdd4eb615c48c2`
* Pre-confirmation report SHA-256 `741377d27bc447f64db93e73610f15bfba899cb2a9109b63a0453133aea4daeb`
* Selected manifest SHA-256 `2f0f999b122f28034348b555f9948a92e681d345c0ec2385b5e4e0a8e24e51c8`
* Reservation SHA-256 `c6b93b990e63c7eefc741e318fcf6a7404a3c15d04d30b366c809da87919eac2`
* Follow-up ranking SHA-256 `089dae63ae964120cf05f38bb7eda2eaea67707e3e97dc9c9fadc61fe9d1b7a9`
* Follow-up development SHA-256 `849f6fac43ff73c1624d04a90c316710ab601ee42c588009df071a9d0b61072a`
* Follow-up manifest SHA-256 `5b68b915d870df9d34e550d21ccf0bd6796b0ef01646e105f3d2b1febe7ff654`
* Follow-up reservation SHA-256 `3fb7600f703536cd54750407b71d947cd91d75a8a246bd6f373ab11bb3048bf7`
