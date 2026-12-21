# Searching expert gains on Qwen4-35B-A3B

15 December 2026 · Apple M5 Max CPU · development data only

**Keep the existing fitted-gain model.** Bayesian optimisation found a
better setting on eight screening documents. Its improvement disappeared
on 32 other documents. The exported candidate is retained for research.
The published 12 GB and 15 GB checkpoints are unchanged.

## Frozen comparison

Before reading comparison scores we froze p5459 and folded its coefficients
directly into the original FP16 down scales. The reloaded model ran all
40 layers on development windows 32–63, 4,064 next-token predictions.
The same documents, token positions and full-vocabulary scorer were used
for all three arms. The two students shared the W5 vocabulary head. The
reference used BF16 weights with FP32 computation. These are reused
development documents outside this search. No fresh release holdout was opened.

| Model | PPL | Change vs BF16 | Teacher KL, nats | Top-1 agreement | Top-8 route overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 13.7778 | — | 0 | 100% | 100% |
| Existing fitted gains | **21.8788** | +58.80% | 0.86810 | 59.18% | 71.91% |
| Bayesian candidate | 22.0657 | +60.15% | 0.86429 | 60.41% | 71.67% |

The candidate won 14 of 32 documents. Its PPL was **0.85% higher** than
the incumbent. The paired 95% bootstrap interval was −0.64% to +2.28%
using 2,000 whole-document resamples and seed 17. There is no demonstrated
PPL gain. The 2% target concerns the comparison to BF16. Both students
missed it by a wide margin.

Top-1 agreement improved 1.23 percentage points and mean teacher KL fell
0.00381 nats. Top-1 measures the most probable token. NLL measures the
probability assigned to the observed continuation. This example shows why
the former cannot stand in for the latter. Route overlap declined 0.24
percentage points overall. Early layers improved from 79.93% to 80.17%
while the middle band declined from 68.89% to 68.38% and the late band from
69.94% to 69.76%.

Splitting the 32 comparison documents into four consecutive groups of eight
gives −0.95%, +0.76%, −0.41% and +4.10% PPL changes relative to the
incumbent. This is a descriptive check after scoring. No group was dropped.
The signs disagree, which argues for testing the stability of a cheap
screen before relying on it to guide many expensive trials.

## Did FP16 rounding erase the screen gain?

No. After the frozen comparison I replayed the same exported model on
the eight original screen documents, applying no additional gains. The
packed PPL rose from the proxy's 21.7097 to 21.7870 (+0.36%). This
difference includes both rounding and batch shape. On those same windows
the packed parent had scored 22.8453. The reloaded candidate still
improved PPL by **4.63%** and won 8/8. The ranking reversed on different
documents. That is evidence of poor transfer from this small screen.
It does not establish which individual coefficient caused the reversal.

For the next experiment, first establish that a larger, more diverse
development screen ranks candidate profiles consistently across document
groups. Keep a separate development check out of the fit and reserve the
fresh ledger for a credible finalist. Test fixed 16-step QAT with fitted
gains and discrete code refinement at matched bytes before increasing the
gain range. Preserve the previous model as the paired control.

## Byte accounting

| Item | Bytes | Interpretation |
| --- | ---: | --- |
| BF16 source text | 111,036,131,864 | Includes the n-gram table |
| Existing fitted gains | 10,987,798,368 | Prior research package |
| Frozen candidate | 10,987,775,597 | 1.58 bits per floating parameter, including overhead |
| Candidate transport archive | 10,427,803,435 | 1.50 bits per floating parameter after DF11aux and rANS |

The original and new packed projections have identical lengths.
The 22,771-byte package difference comes from manifest contents. The archive
saved 559,972,162 bytes (5.10%) and passed a streaming restore against
every original file digest. The archive is lossless relative to the
quantised model. It does not reduce the Python loader's weight allocation.
No GGUF, Metal throughput, coding repetition or fresh quality result was
produced for this candidate.

## Can we match the 12 GB hybrid directly from BF16?

The size calculation supports trying it. **We have not yet tested the
same expert budget from BF16.** The [published hybrid](qwen4_quantisation_provenance.md)
kept Unsloth's routed expert codes. RotQuant mainly reduced the n-gram
table, changed scales and calibrated outputs. The two published packages
have n-gram tables of 5.733 and 2.721 GB. Their 3.012 GB table difference
explains almost all of the 15 GB to 12 GB reduction.

I verified the local 12 GB neutral-head copy against its pinned manifest
and backbone SHA-256. The neutral change leaves the expert tensors intact.
The [measurement and budget estimates](../research/results/qwen4_equal_budget_2026_12_15.json)
cover all 120 routed GGUF tensors and the direct model's corresponding
packed frames, including codes and scales.

| Projection | Hybrid GB | Direct GB | Hybrid bits/weight | Direct bits/weight |
| --- | ---: | ---: | ---: | ---: |
| Gate and up | 4.563 | 4.007 | 1.700 | 1.493 |
| Down | 2.835 | 2.207 | 2.113 | 1.644 |
| Total | 7.399 | 6.214 | 1.838 | 1.543 |

The direct version cut 1.184 GB from routed experts, 16.0% of their
hybrid footprint. Down projections alone lost 22.2%. It also allocated
the same number of bits to each layer within a projection. The hybrid
preserves more precision in the last eight layers.

| Layers | Hybrid gate and up | Hybrid down |
| --- | --- | --- |
| 0–23 | IQ1_S | IQ2_XXS |
| 24–31 | IQ1_M | IQ2_XXS |
| 32–39 | IQ2_XXS | IQ2_XS |

Use 11,994,454,509 bytes as the full package cap. The existing planner
with W5 body and vocabulary, group 128, all-ternary experts and a
trellis10 table projects 11.743 GB. That leaves 251.5 MB unused.
A group-64 plan can spend 11.993 GB, though spending the difference on
scales need not help as much as preserving additional code levels.

For a matched expert allowance, W5 body and vocabulary project 12.185 GB.
Switching the eligible body matrices to W4 while retaining W5 vocabulary,
the protected projections, BF16 shared experts and routers, trellis10,
the tokenizer and a 12 MB framing reserve gives **11,979,997,842 bytes**.
That leaves 14,456,667 bytes. The allowance is a design target. Today's
group-128 binary/ternary encoder cannot use the full mixed-format down
budget. Equal bytes alone do not reproduce a quantiser's reconstruction
levels or calibration.

Build the next control from the original, losslessly cached Qwen weights.
Encode the higher-capacity expert projections directly with first-party
calibration samples. Compare a depth-dependent allocation with a uniform
one at equal bytes. Keep the body, vocabulary and table constant for that
pair. Then ablate W4 versus W5 body separately. Measure routing, teacher
KL, repetition and PPL on common documents. Use the same runtime for
each comparison or establish numerical parity first. The hybrid's fresh
release scores and this study's development scores cannot be subtracted
to estimate an Unsloth effect.

## Question and controls

Can a small number of full-model evaluations improve on the fitted gains from the [earlier combination study](qwen4_combinations_2026_12_15.md)? Does Bayesian optimisation earn its cost against seeded random sampling and hand-picked starting settings?

The source was the official BF16 text model. The direct 11 GB student used group-128 Hadamard rotations, Givens rotations with four original QAT steps, mixed binary and ternary experts, W5 body and vocabulary, and the sign n-gram table. Gate/up used 624 ternary rows of 1,024. Down used 1,760 of 2,048. This experiment changed expert down scales. It performed no additional QAT, changed no router parameters and used no Unsloth checkpoint.

The preceding recovery fitted 10,240 expert gains to the teacher on six calibration windows plus development windows 0–15, using two separate calibration windows for acceptance. The reference and student used their own routing in full-model evaluations. The teacher was read from a bit-exact diagnostic cache with the necessary n-gram rows. The complete source cache, the packed student and its lossless transport archive have distinct sizes and purposes.

## Is Bayesian optimisation worthwhile?

I first replayed 25 combinations of routed-output gain and logit multiplier on 16 existing development windows. Each of 64 seeds used the same starting queries for both methods. The best point on this particular grid was routed gain 1.35 with logit multiplier 1.0, at 27.0852 perplexity. It sits at the boundary of the tested range.

| Budget including four common starting points | Bayesian hits out of 64 | Random hits out of 64 |
| --- | ---: | ---: |
| 6 queries | 38 | 15 |
| 9 queries | 64 | 21 |
| 12 queries | 64 | 28 |

One routed forward can score all five logit settings. Matching queries therefore gives an incomplete account of cost. With nine queries the Bayesian search used 4.375 distinct routed forwards on average, versus 4.641 for random. I repeated the replay after grouping all five logit settings within each forward, starting with the same two gains for each seed.

| Expensive forwards | Bayesian hits | Random hits | Mean PPL above grid best, Bayesian | Mean PPL above grid best, random |
| --- | ---: | ---: | ---: | ---: |
| 3 | 33/64 | 39/64 | 1.431% | 1.458% |
| 4 | 56/64 | 51/64 | 0.231% | 0.376% |
| 5 | 64/64 | 64/64 | 0% | 0% |

The identity logit multiplier won for **all five** routed gains. This eliminates a dimension for the live search. With only a few possible forwards, exhaustive evaluation is often straightforward. A larger search still needs a random control. Replaying seeds on the same grid tests search order, with no new quality evidence.

## Live search protocol

For an expert with fitted gain `g` the screened coefficient was `clamp(m × (1 + a × (g − 1)), 0.5, 2)`. The strength `a` ranged from 0 to 2 across eight values. Each band multiplier `m` ranged from 0.95 through 1.35 in steps of 0.05. The three bands were layers 0–9, 10–29 and 30–39. This gives 5,832 profiles. All candidate settings, per-document losses, proposals and pins are in the [machine-readable results](../research/results/qwen4_bayesian_2026_12_15.json).

The optimiser used development windows 16–23, eight documents of 128 tokens, with 1,016 next-token predictions. It scaled each routed contribution after router normalisation and before adding the unchanged shared branch. It recomputed routing and hidden states for each profile. Eight starting points included the direct model and the fitted-gain model. Seed 17 drove four Bayesian and four random proposals with the same information. After fixing both leaders, one further batch of four Bayesian proposals could see all screen observations. Only screen NLL entered the fit.

The screen approximates the effect of a new gain before rounding and uses 16-document batches. On the same eight windows a previous packed evaluation in smaller batches measured 27.0259 for the direct model and 22.8453 for fitted gains. The screen measured 27.0266 and 22.8131. Differences this small are poor grounds to rank close neighbours. The comparison stage uses the original scale format and independent routing on a separate set of windows.

## Starting points

| ID | Strength | Early | Middle | Late | Screen PPL | Wins over fitted gains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p0000 direct | 0 | 1 | 1 | 1 | 27.027 | 0/8 |
| p0001 fitted gains | 1 | 1 | 1 | 1 | 22.813 | — |
| p0002 | 0 | 1.35 | 1.35 | 1.35 | 22.936 | 2/8 |
| p0003 | 1 | 1.10 | 1.10 | 1.10 | 22.508 | 7/8 |
| p0004 | 1 | 1.20 | 1.20 | 1.20 | 22.141 | 7/8 |
| p0005 | 1.50 | 1 | 1.10 | 1.20 | 21.913 | 8/8 |
| p0006 | 0.50 | 1.20 | 1.10 | 1 | 22.852 | 4/8 |
| p0007 | 1.25 | 1.10 | 1.20 | 1 | 21.954 | 8/8 |

Both p0005 and p0007 beat the recovered control on all eight windows. They use different depth schedules, so attributing the gain to later layers alone would be premature. Profile p0005 also improved on a global 1.20 multiplier, but it changed the expert strength at the same time. A clean interaction test varies each factor independently.

## Equal-budget result

| Method | ID | Strength | Early | Middle | Late | Screen PPL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bayesian | p4565 | 1.75 | 1.05 | 1.10 | 1.05 | 21.985 |
| Bayesian | p4675 | 1.75 | 1.10 | 1.25 | 1.15 | 21.957 |
| Bayesian | p4178 | 1.50 | 1.25 | 1.20 | 1.05 | 21.986 |
| Bayesian | p5459 | 2 | 1.15 | 1.10 | 1.20 | **21.710** |
| Random | p2788 | 1 | 1.30 | 1.10 | 1.20 | 22.123 |
| Random | p2316 | 1 | 1 | 1.15 | 1.35 | 22.769 |
| Random | p0470 | 0 | 1.20 | 1.25 | 1.15 | 23.457 |
| Random | p4313 | 1.50 | 1.35 | 1.05 | 1.05 | 22.228 |

Both methods retained all eight starting profiles. Random kept p0005 with 21.913. Its best new proposal was p2788 with 22.123. Bayesian search selected p5459 with 21.710, 0.93% lower than p0005 and 4.84% lower than p0001. It won six of eight windows against p0005 and all eight against p0001. This is one live seed. The 64-seed experiment above is a separate replay of a different problem.

## Pooled follow-up

The next batch used all 16 observations. These four extra trials were excluded from both method budgets.

| ID | Strength | Early | Middle | Late | Screen PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| p5270 | 2 | 1.05 | 0.95 | 1.20 | 22.276 |
| p4713 | 1.75 | 1.15 | 1 | 1.25 | 22.232 |
| p5290 | 2 | 1.05 | 1.05 | 1.30 | 22.403 |
| p5705 | 2 | 1.30 | 1.10 | 1.35 | 22.724 |

The winner stayed p5459. Its strength reached the edge of the allowed range, but increasing other multipliers did not consistently help. After 20 measured profiles out of 5,832 we froze p5459 and stopped. The agent's next four proposed settings remain untested. They come exclusively from these 20 observations.

The two eight-profile batches took 709 and 691 seconds through layer 40. The four-profile continuation with native unpacking took 339 seconds through layer 40. These times exclude final scoring. Candidate count, background load and decoder differed between batches, so the elapsed times do not isolate the benefit of native unpacking.

## Calibration coverage

| Layers | Expert slots | Mean fitted gain | Exactly 1.0 |
| --- | ---: | ---: | ---: |
| 0–9 | 2,560 | 1.1624 | 190 |
| 10–29 | 5,120 | 1.1012 | 794 |
| 30–39 | 2,560 | 1.0672 | 387 |

The fitter defaults to identity for unseen experts. An exact 1.0 can also result from a negligible correction. The original training coverage counters describe the earlier four-step training run. They cannot tell us which experts saw the 22 gain-fitting windows. **Next coverage test** — log the new per-expert route counts, then compare scaling all experts, retaining identity when unseen and shrinking corrections as a function of route count. Start with identical gain fits, bytes, document windows and routing settings.

Future recoveries now save `gain_route_counts` per layer, with a hash and `unseen_experts` in the measured manifest. These counts exclude the two acceptance windows. The exporter verifies their totals, ranges and digest. Older runs remain readable and their route coverage remains unknown.

The winning profile moved **413 of 10,240** gains to a clamp boundary.
Of those, 283 were in the first ten layers. The fitted parent had none at
the boundaries. This is a hypothesis for a future ablation. The experiment
does not isolate clipping as a cause of the poorer transfer.

## CPU reconstruction

For layer zero the opt-in C++ decoder reproduced all 805,306,368 float32 outputs bit for bit, including signed zeros. It combines binary and five-trit unpacking, inverse Givens rotations and the Hadamard transform.

| Projection | Torch | Native |
| --- | ---: | ---: |
| Gate/up | 3.006 s | 0.984 s |
| Down | 1.350 s | 0.429 s |
| Combined | 4.357 s | 1.413 s |

This single four-thread measurement included validation and excluded compilation and file loading. Other work ran concurrently. The 3.08× ratio applies to reconstruction of one layer. No chat throughput or GPU speed was measured.

## Reproduction

Follow the [search guide](bayesian_optimisation.md#qwen4-expert-search-from-a-rotquant-checkout). The local run used `runs/qwen4-bayes-20261215-7Fgcsqxr`. It read `runs/qwen4-source-20261215-GSTe06qj/trial11/model` and `runs/qwen4-independent-20261215-4helyAxE/gain22`. Run `scripts.qwen4_bayes_replay` against the earlier `screen` directory to reproduce both retrospective comparisons. The evidence JSON records the commands, digests, scalar results and the next unmeasured profiles. No raw text, hidden states or token windows are included.
