# Qwen4-35B-A3B at 12 GB with protected code specialists

[Aggregate measurements and hashes](../research/results/qwen4_codedown_2026_12_16.json)
· [Reproduction commands](qwen4_source_sdk.md#protect-the-code-specialists-at-12-gb)
· [Previous control](qwen4_projection_2026_12_16.md)

The selected text package weighs **11,994,169,531 bytes**, 284,978 bytes
under the published 12 GB budget. It uses the original Qwen BF16 weights
at revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`. No Unsloth
checkpoint was used. Relative to 111,036,131,864 source tensor bytes,
the complete text package is 9.26× smaller. It includes the tokenizer,
full compressed n-gram table, scales, calibration and metadata. This size
excludes vision, multi-token prediction, KV cache and runtime workspace.
The evaluation uses the local Python loader on CPU. The two published
models and the running server are unchanged.

## Fresh confirmation

**The model missed the 2% target.** The combined package measured
**+10.60%** perplexity against BF16. Its one-sided 95% upper bound was
**+11.79%**. Both numbers must be strictly below +2% for confirmation.

| Metric | Measured result |
| --- | ---: |
| Fresh English C4 documents | 512 |
| Next-token targets | 65,024 |
| BF16 perplexity | 15.1503 |
| RotQuant perplexity | 16.7565 |
| Full-vocabulary teacher KL | 0.40320 nats |
| Top-1 agreement | 71.58% |
| Top-eight expert overlap | 79.63% |

We froze one candidate before reserving documents from C4 shard 00522.
The ledger excluded the five earlier reservations, prior URLs and token
windows, calibration and development material. BF16 and RotQuant each
computed their own routes through 40 layers on identical 128-token
windows. The bound uses 2,000 paired document resamples with seed 17.
The earlier +13.99% fresh result used different documents. Use the
matched development rows below to attribute changes.

## Which changes helped

All seven packages were reloaded and run through 40 layers. C4 uses
32 development documents with 4,064 scored targets. The other panel
uses 25 short passages with 2,225 targets. Both percentage columns
compare with BF16. Code PPL covers the same five code passages in every
row. KL and top-1 agreement are measured on C4.

| Development package | C4 PPL | C4 change | Five domains | Code PPL | KL (nats) | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 13.778 | — | — | 12.612 | 0 | 100% |
| Earlier entropy control | 15.672 | +13.75% | +13.42% | 16.277 | 0.427 | 71.38% |
| Specialist protection | 15.644 | +13.54% | +12.26% | 15.918 | 0.426 | 71.33% |
| Protection and down refit | 15.625 | +13.41% | +11.44% | 15.384 | 0.428 | 71.06% |
| Linear attention only | 15.683 | +13.83% | +11.91% | 15.144 | 0.424 | 71.83% |
| Protection and linear attention | 15.648 | +13.57% | +11.84% | 15.282 | 0.425 | 71.70% |
| Extended body and vocabulary refit | 15.533 | +12.74% | +10.95% | **14.971** | **0.414** | **72.19%** |
| Down refit and n-gram compensation | 15.723 | +14.12% | +12.06% | 15.668 | 0.430 | 70.35% |
| **Down refit and extended body** | **15.474** | **+12.31%** | **+8.59%** | 15.007 | 0.418 | 71.11% |

Protecting a code specialist in each layer alone reduced code perplexity
by 2.21% relative to the earlier control. It helped all five code passages.
Its C4 effect was small, −0.18% with a paired 95% interval of −0.58% to
+0.19%. Extending the body refit gave the lowest code PPL and teacher KL.
Adding the specialist refit to that body gave the strongest C4 and pooled
domain results, with slightly worse code PPL and top-1 agreement.

We required lower code PPL and no increase in C4 or pooled domain PPL
against the earlier entropy control. Five of seven candidates qualified.
The one with lowest C4 PPL advanced to confirmation. Before confirmation
we saved the development ranking, SHA-256
`8a8fd57684df1ea8504afb78be5a2c505aa611fd1471f620df8245a35ea56ae2`.
The selected model manifest SHA-256 is
`48dc9d9591e0ce3a7340efe00c45f7daf7b711871afb74365ed1d9e39eddd564`.

### Where quality is still missing

The selected package improved 19 of 32 C4 documents and 21 of 25 other
texts against the earlier control. C4 PPL fell 1.26% (paired 95% interval
0.13% to 2.42% lower). The pooled domain result improved by 4.26% (2.36%
to 5.87% lower). Top-eight route overlap on C4 rose from 78.95% to 79.62%.
These intervals describe reused development data and do not account for
selection across candidates.

| Five passages per group | BF16 PPL | Prior control | Selected | vs prior | vs BF16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tool use | 17.011 | 18.481 | 17.856 | −3.38% | +4.97% |
| Code | 12.612 | 16.277 | 15.007 | −7.81% | +18.99% |
| Maths | 5.178 | 5.818 | 5.682 | −2.34% | +9.73% |
| Multilingual | 15.732 | 17.684 | 17.126 | −3.15% | +8.86% |
| Document excerpts | 12.684 | 13.442 | 12.836 | −4.51% | +1.20% |

The selected package improved all five code passages relative to the
control. Code still shows the largest remaining gap to BF16. These are
next-token measurements on short passages. No code execution, chat
repetition, long-context or serving benchmarks were run here.

## How the bytes were used

1. **Expert selection.** For each layer, rank experts by their share of
   squared router weights on the code calibration windows. Require more
   than twice their prior share and more than 1/512 of total code traffic.
   Reserve a residual for every down column of the highest-ranked expert.
   Price gate and up corrections conditional on those down corrections.
   The 20,480 protected columns are part of the existing correction budget.
   The underlying down matrices remain quantised.
2. **Down refit.** A six-layer pilot reduced mean relative local mixture
   error by 6.61% on code and 5.93% on the other validation windows.
   For each layer, take the 48 most-used experts plus the code shortlist
   and fit a regularised correction for the difference between teacher
   and quantised SwiGLU outputs. Re-encode the IQ down matrices and spend
   the remaining rANS and DFloat11 savings on individual residuals. The
   selected expert bank has 1,947 refitted projections and 1,112,115
   corrections. Decoding verified every protected column in all 40 layers.
3. **Body and head.** Use 64 calibration windows and eight separate local
   checks. Refit the rotated codes and scales at fixed precision, first
   90 linear-attention matrices, then 201 attention, mixer and vocabulary
   projections. Each accepted change reduced both local errors after
   decoding. Combine the selected body with the refitted expert bank
   while keeping the original output calibration.
4. **N-gram experiment.** Using the refitted expert model, six trials
   adjusted the protected key and value projections to compensate for the
   compressed table. Updating only the value matrix with damping 8 reduced
   validation NMSE from 0.15492 to 0.14337. Full-model C4 deteriorated from
   +13.41% to +14.12%. Keep the original table projections.

### Validation correction

The first local ridge comparison applied the old residuals to the new
base weights when estimating fallback error. The code now scores the
original fallback and records the rule in the plan. The audit paired the
unchanged fallback losses from the protection-only run with the refit
losses for the same expert groups and eight validation windows. Every
layer still passed, with at least six wins and an error ratio at most
0.91925. The saved weights, full-model scores and ranking were unchanged.
The aggregate includes this recheck. Keep the original per-layer logs for
provenance and use the corrected audit for fallback decisions.

## Larger direct builds

[The earlier study](qwen4_adaptive_2026_12_15.md) evaluated all 40 layers
at 12.999 GB and 13.999 GB. They measured +11.98% and +7.66% on the same
C4 development documents, and +13.58% and +8.65% on the domain panel.
They used the earlier allocation without these refits. Both still lack
fresh confirmation.

## What explains the remaining loss?

After the fresh evaluation we ran a separate diagnostic on 16 **development**
windows (indices 16–31, 2,032 targets). Each arm runs its own router.
Starting with the selected package, substitute the named BF16 component
and keep the student's other weights, gains and logit scale fixed. The
body substitution includes embeddings and the 40 layer bodies. The head
substitution includes the final mixer and omits the vocabulary calibration.
The gate and up projections are the two inputs to the expert's SwiGLU
nonlinearity. Down projects its output back to the model width.

| Restored component | PPL | Teacher KL | Top-1 | Route overlap | Wins vs selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 18.245 | 0.381 | 71.21% | 80.29% | — |
| Gate and up | 16.867 | 0.205 | 79.13% | 85.42% | 16/16 |
| Down | 17.527 | 0.309 | 73.97% | 82.13% | 15/16 |
| All three routed projections | 16.761 | 0.116 | 85.48% | 88.71% | 14/16 |
| N-gram table | 17.673 | 0.345 | 72.19% | 82.16% | 12/16 |
| Body | 18.119 | 0.369 | 71.21% | 80.80% | 13/16 |
| Head | 18.310 | 0.377 | 71.85% | 80.29% | 6/16 |

BF16 itself scored 17.628 on these windows. The substitutions use
additional precision and cannot count towards the 12 GB goal. PPL can
fall below the teacher on a small panel while teacher KL remains positive.
The effects overlap and cannot be added. Gate and up was the largest
single group by both measures.

## Follow-up at the same budget

We fitted the existing IQ block scales for gate and up jointly, using the
derivative of SiLU(gate) × up and a regularisation term that keeps scale
multipliers close to one. We retained the sparse residuals, integer codes,
and down matrices. An eight-layer pilot with the 16 busiest experts plus
code specialists reduced mean local squared error by 3.17% on code and
2.62% on the other validation windows at damping 2. This added 3,203 bytes
after re-encoding the gate and up streams.

On all 40 layers we expanded to the 48 busiest experts plus code specialists.
Damping 2 and 8 competed on both validation panels. We required lower
error on both, wins on at least half the windows in each, a majority
in at least one, and a measured per-layer byte allowance. We changed
36 layers and retained four. The resulting package is **11,994,211,779
bytes**, 42,248 bytes above the selected model and 242,730 below the cap.

**The refit failed the development screen.** C4 rose from +12.31%
to +12.44% against BF16 and pooled domains rose from +8.59% to +9.58%.
Code PPL rose from 15.007 to 15.075. The small differences were within
paired sampling uncertainty. The refit slightly improved KL and top-1
agreement. We kept the stronger combined model and did not draw a second
confirmation set. The next experiment should change the discrete gate
and up codes jointly, measuring the error after the down projection on
student-routed tokens. More tuning of scale fields alone has limited
evidence of benefit.

[Component, pilot and paired development results](../research/results/qwen4_gate_2026_12_16.json)
· [Reproduction commands](qwen4_source_sdk.md#localise-the-remaining-error-and-test-gate-and-up-scales)
