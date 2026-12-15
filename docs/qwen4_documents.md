# Qwen4-35B-A3B on C4 rows 869 and 883

**Two windows account for 85.69% of E20’s net excess loss across 24 windows.**
They contribute 77.06 of 89.93 nats. The denominator includes improvements on
other tokens. Counting only increases, the same pair contributes 123.71 of
589.22 nats, or **21.00%**. Within the additional 16 windows alone their net
share is 83.29%.

This is a post-hoc investigation of the [size trials](qwen4_hill_l4.md). All
3,048 targets remain in the results. Values below sum candidate minus teacher
negative log likelihood in nats on identical token IDs. Positive means worse.

| Checkpoint | Row 869 | Row 883 | Other 22 | All 24 |
|---|---:|---:|---:|---:|
| E15 | +24.66 | +95.93 | +107.95 | +228.55 |
| E18 | +26.97 | +54.43 | +68.45 | +149.85 |
| B18 | +20.80 | +49.47 | +50.37 | +120.64 |
| E20 | +29.31 | +47.75 | +12.87 | +89.93 |
| UD-IQ1_S | −10.04 | +3.01 | −23.77 | −30.80 |
| UD-Q2_K_XL | −15.74 | −9.10 | −124.48 | −149.33 |

## What failed

**Row 869.** This is a radio commentary about Western heroes. The text jumps from
the introduction into a fragment about the western United States. E20 lost
4.64 nats on the full stop before this jump and gained 6.36 nats on “early”
after the line break. The 99 targets whose token ID had yet to appear in this window
contributed +25.96 nats for E20. The seven targets completing an exact
previously seen bigram contributed +0.33 nats.

**Row 883.** This is a sequence of job interview questions with the same job
title inserted repeatedly. E20 lost 45.03 of its 47.75 net nats on 88 targets for which
the teacher assigned probability above 60.65% (NLL below 0.5).
Six of these 88 cost more than two additional nats each. Row 869 had zero
such events among 54 confident targets. The other 22 windows had two among
725. Only +0.82 nats came from the 12 repeated bigram completions on row 883.

The four largest setbacks on row 883 total 33.91 nats. Positions are zero-based
within the window. The preceding input predicts each target.

| Target position | Token ID | Teacher probability | E20 excess nats | Mean router TV | Last 10 layers TV |
|---:|---:|---:|---:|---:|---:|
| 126 | 279 | 99.9931% | +9.70 | 0.162 | 0.197 |
| 77 | 8169 | 98.8439% | +9.08 | 0.303 | 0.475 |
| 72 | 70202 | 0.3101% | +8.34 | 0.230 | 0.330 |
| 37 | 279 | 99.9964% | +6.80 | 0.167 | 0.248 |

The tokenizer decodes the four targets in table order as “ the”, “ Why”,
“ Regarding” and “ the”. The two misses on ID 279 cost +16.50 nats together. On 101 occurrences of
that ID in the other windows E20 gained 3.87 nats in aggregate. This narrows
the issue to particular contexts.

## Routing and calibration controls

Total variation (TV) compares the two normalized top-eight expert distributions,
with absent experts assigned zero probability. The analysis uses 127 predictors
in each of 40 layers, excluding the final input because it has no scored target.

* Row 883 had E20’s highest mean TV (0.183) and lowest first-expert agreement
  (76.7%). The fraction of teacher probability mass retained fell from 91.2%
  in layers 0–9 to 81.7% in layers 30–39. The other 22 windows averaged 94.0%
  and 90.2%. Row 861 also had high mean TV (0.173) but lost only 1.23 nats.
* Across all windows, after centring within documents, the correlation between
  layer-mean TV and signed excess loss was 0.040 at the predictor. Its magnitude
  stayed below 0.04 at offsets from four inputs earlier to four later.
  For absolute loss changes the correlation was about 0.108 at the predictor
  and one or two inputs earlier. These are descriptive correlations.
* Experts with zero calibration mass carried 0.315% and 0.965% of teacher routing
  weight on rows 869 and 883. Teacher-weighted W2 exposure across gate, up and
  down projections was 0.835% and 1.616%. Row 872 had much greater exposure
  (14.40% unobserved and 9.71% W2) and lost 8.16 nats.

The [18 GB follow-up](qwen4_routing_l4.md) restores source components and
routing decisions separately. Those interventions apply to the 18 GB family.
The measurements above describe E20, which has a different precision plan.

## Reproduce

The [diagnostic script](../scripts/qwen4_document_diagnostics.py) checks the
archived score hashes, source rows, paired teacher tensors and document losses.
The [portable results](../research/results/qwen4_documents.json) include token
histories, predictor and layer summaries, and lag correlations. Only the
RotQuant runs recorded routing. The GGUF controls used a different runtime.

With `RUN` pointing to the directory containing both retained run folders,
choose a fresh output path.

```bash
.venv/bin/python -m scripts.qwen4_document_diagnostics \
  --root "$RUN/q4-hill-2250/combined" \
  --unsloth "$RUN/q4-unsloth-2250" \
  --output /tmp/qwen4-documents.json
```
