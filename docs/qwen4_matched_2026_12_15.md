# Qwen4-35B-A3B from source at the 12 GB budget

**Keep the published model.** The direct build fits the cap but misses
the perplexity target. It improved on the earlier direct model by 15.77%
at a cost of 0.981 GB more. The published hybrid still won on all 16
comparison documents. The experiment gives us a working independent
encoder and a way to measure the remaining gap.

## Frozen C4 comparison

All rows used the same 16 windows, tokenizer and target positions. The
perplexity change is relative to the same BF16 teacher. Intervals use
2,000 paired whole-document bootstrap draws with seed 17.

| Text package | GB | Perplexity | Change | 95% interval | Teacher KL | Top-1 | Routing overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original BF16 text tensors | 111.036 | 17.137 | — | — | 0 | 100% | 100% |
| Published hybrid | 11.994 | 17.352 | +1.26% | −2.18% to +5.37% | 0.3662 | 72.29% | 80.26% |
| Published weights without confidence correction | 11.994 | 17.510 | +2.18% | −1.09% to +6.15% | 0.3647 | 72.39% | 80.26% |
| Direct IQ, uncalibrated | 11.968 | 23.003 | +34.23% | +24.26% to +46.25% | 0.5999 | 66.44% | 75.04% |
| **Direct IQ, frozen** | **11.968** | **21.316** | **+24.39%** | **+16.47% to +34.34%** | **0.5479** | **67.22%** | **75.91%** |

Calibration reduced perplexity by 7.33% relative to raw IQ, improving
14 of 16 documents. The direct export was 22.84% worse than the published
hybrid (interval +17.42% to +28.92%). Bypassing the hybrid confidence
correction still left a 21.74% gap. Output calibration alone cannot
account for the difference on these documents.

The [earlier direct gain22 run](qwen4_bayesian_2026_12_15.md) covered
these same windows in its final 32-document comparison. We matched the
source, record hashes and the teacher's per-document losses exactly before
using its last 16 results. Gain22 scored 25.307 perplexity. The new model
won 15 of 16 pairs (−15.77%, interval −19.36% to −12.10%). Both the byte
budget and encoding changed, so this comparison cannot isolate either one.

## Transfer to five domains

The direct model scored **16.915** on the 25 short authored texts, against
11.726 for the teacher and 11.835 for the published hybrid. Direct perplexity
rose **44.26%** against BF16 (paired 95% interval +31.34% to +62.26%).
The published model scored better than the direct model on all 25 passages.
The five texts per domain are enough to flag examples for investigation,
but the per-domain estimates are imprecise.

| Text group | BF16 | Published | Direct | Direct vs BF16 |
| --- | ---: | ---: | ---: | ---: |
| Tool use | 17.011 | 14.540 | 22.500 | +32.27% |
| Code | 12.612 | 14.562 | 20.076 | +59.18% |
| Maths | 5.178 | 5.186 | 6.530 | +26.10% |
| Multilingual | 15.732 | 17.056 | 28.225 | +79.41% |
| Document excerpts | 12.684 | 12.399 | 16.635 | +31.15% |

Teacher KL was 0.6346 for the direct model and 0.3525 for the hybrid.
The direct model agreed with the teacher's top token 66.11% of the time
and retained 71.84% of its routed experts. The hybrid reached 72.27%
and 78.57% respectively. These are reused development texts, separate
from all C4 fit and search data. The checked artifact remains a Python
research package. We measured neither generation speed nor repetition.

## What we compared

Can a direct build recover the quality of the published hybrid at the same byte cap?
We used the original Qwen text weights at `c93e56b88723044caa5fb44d752795e41f7a0cc8`.
The 1,102 tensors had already been captured in the [lossless DF11 cache](qwen4_source_sdk.md#capture-the-teacher-once-with-dfloat11).
Each tensor was reconstructed and checked against its BF16 digest before quantisation.
The hybrid contributed the byte budget and the pattern of expert formats.
All weights, importance values, scales and n-gram rows for the new build came from Qwen.

| Layer indices | Gate and up | Down | Experts |
| --- | --- | --- | ---: |
| 0–23 | IQ1_S | IQ2_XXS | 6,144 |
| 24–31 | IQ1_M | IQ2_XXS | 2,048 |
| 32–39 | IQ2_XXS | IQ2_XS | 2,048 |

The four block types use 50, 56, 66 and 74 bytes per 256 weights respectively.
The 32,212,254,720 routed parameters use 7,398,752,256 bytes including block scales.
The encoder calls pinned llama.cpp primitives directly. For each expert, the
importance matrix uses the mean squared inputs of tokens the teacher actually
routed there. For down weights it uses the intermediate SwiGLU activations.
Experts absent from calibration get uniform importance and a gain of one.

Routers and shared experts retain BF16 weights. The body uses signed
128-element Hadamard rotations and Gaussian codes at W4 with a W5 vocabulary.
We protected the indexer query/key projection. The table uses trellis10 on
all 128 shards. The cache supplies original values, so its 67.55% storage
ratio applies only to the teacher. It does not multiply the student savings.

## Which combinations helped

Four experts per layer were chosen at calibration traffic ranks 1, 26, 65
and 128 on layers 0, 24 and 39. The same 12 experts, initial seeds, teacher
activations and 48 development passages were used for every comparison.
The error is squared output error divided by squared teacher output energy,
weighted by the square of the teacher's routing probability. We pool energy
across 6,339 dispatches. The weight of each expert therefore depends on
its traffic and output energy.

| Binary and ternary arm | Layer 0 | Layer 24 | Layer 39 | Pooled error |
| --- | ---: | ---: | ---: | ---: |
| Earlier 10.988 GB student | 0.37313 | 0.45719 | 0.43137 | 0.43310 |
| Balanced allocation, fixed QAT | 0.29128 | 0.38910 | 0.35509 | 0.35747 |
| Down priority, no QAT | 0.32180 | 0.39828 | 0.41106 | 0.40919 |
| Down priority, fixed QAT | 0.28406 | 0.38486 | 0.35151 | 0.35380 |
| Down priority, learned QAT | 0.28342 | 0.38559 | 0.35124 | 0.35361 |
| Fixed QAT then code refinement | 0.28405 | 0.38161 | 0.34133 | 0.34430 |
| Fixed QAT then code and angle refinement | 0.28405 | 0.38151 | 0.34160 | 0.34455 |

The six new binary/ternary arms each cost 703,811 bytes per expert pair
including scales, masks and stream padding. The balanced arm uses 917
ternary gate/up rows and 1,836 ternary down rows. Down priority uses
864 and 2,048 respectively. Other rows are binary. Training uses 16 steps
against teacher outputs. Refinement starts from the fixed QAT solution and
makes two rounds of discrete updates. These are sampled expert fits.
The rest of the model uses direct post-training quantisation.

* Moving the same number of bits towards down cut fixed QAT error by 1.03%.
* For that allocation, fixed QAT reduced error by 13.54% against the untrained
  version. Refining the rounded codes reduced the remaining error by 2.68%.
  Together the reduction was 15.86% and held in all 48 windows.
* Learning rotation angles during QAT reduced pooled error by 0.05%.
  The paired 95% interval spans −0.30% to +0.22%. Learning angles during
  refinement increased error by 0.07%. The interval spans +0.01% to +0.12%.

These intervals resample the same 48 windows together across all three
layers, with 5,000 draws and seed 17. They describe this expert sample.
We cannot infer behaviour across all 10,240 experts from them.

### Testing the replacements against IQ

Direct IQ gave **0.24532** pooled expert error. It beat every binary/ternary
arm above. The two calibration windows suggested replacing two layer-24
experts. Together those changes increased layer-24 error by 10.88% on the
48 development windows. Neither replacement survived. The final model uses
IQ for every routed expert. Only the body and vocabulary use the rotated
scalar representation in this export.

The hybrid comparison reused the same expert IDs, BF16 inputs and routing
weights. We decoded the exact gate, up and down blocks from the published
GGUF. All sampled formats and per-expert byte counts matched. Each
projection below uses the teacher input to that projection. The final
column includes the interaction of all three quantised projections.

| Raw weights | Gate error | Up error | Down error | Expert output error |
| --- | ---: | ---: | ---: | ---: |
| Published hybrid | 0.0465 | 0.0451 | 0.0900 | 0.1864 |
| Direct IQ | 0.0622 | 0.0602 | 0.0951 | 0.2453 |

The direct model had **31.61% higher** pooled expert output error
(paired 95% interval +29.34% to +33.54%). Matching the block format and
byte count left a measurable difference even before routing drift.
The measurement does not identify the published encoder's training data
or which part of its process caused this difference.

### A further calibration experiment at the same size

We re-encoded those 12 experts from BF16. Repeating the six-window
calibration reproduced every decoded IQ weight exactly. We then added the
first 16 development windows to calibration and measured only windows 16–47
in this diagnostic. These 32 windows previously informed model selection.
The following changes describe the sampled experts only.

| Importance estimate | Output error | Change from six windows |
| --- | ---: | ---: |
| Uniform | 0.26843 | +9.42% |
| Six windows | 0.24533 | — |
| 22 windows for gate/up only | 0.24546 | +0.05% |
| 22 windows for down only | 0.24162 | −1.51% |
| 22 windows for both | 0.24172 | −1.47% |
| 22 windows with smoothed gate/up | 0.24098 | −1.77% |
| Published hybrid on the same rows | 0.18496 | −24.61% |

The smoothed estimate mixes each expert's input second moment with the
layer-wide second moment. The expert gets weight `n / (n + 64)` for
`n` dispatches. This version reduced output error in 23 of 32 windows
(paired interval −2.52% to −0.97%). The result supports testing it across
more layers. It did not change the frozen model. No full-model perplexity
measurement exists for this variant.

## Package and search results

| Component | Bytes |
| --- | ---: |
| Routed IQ blocks | 7,398,752,256 |
| Protected routers, shared weights and layer framing | 293,791,040 |
| Body and vocabulary | 1,541,224,158 |
| Trellis table | 2,721,214,050 |
| Tokenizer | 13,305,274 |
| Base manifest | 18,535 |
| Per-expert gains and export manifest | 41,570 |
| **Complete direct export** | **11,968,346,883** |
| Published hybrid | 11,994,454,509 |

The complete export is **26,107,626 bytes smaller** than the published
model and about 10.78% of the 111.036 GB source text tensors. All
115,833 n-gram rows requested by the 64 C4 windows matched the complete
packed table exactly. Excluded from both model budgets are vision,
multi-token prediction, inference workspaces and the KV cache.

Of 10,240 experts, 2,214 received zero dispatches in the six fitting
windows. Gains improved reconstruction on the two calibration check
windows in 39 of 40 layers. The final gain table contains 7,804 non-unit
entries. The routed gains apply after top-8 normalisation.

| 48-window development selection | Perplexity |
| --- | ---: |
| Raw direct IQ | 20.0582 |
| Accepted gains | 18.8732 |
| Accepted gains and logit scale 0.94 | 18.7022 |
| Bayesian leader by adjusted score, p243 | 18.6981 |
| Seeded random leader by adjusted score, p026 | **18.6866** |

The groups all improved relative to raw IQ. The winner scales the final
router by 0.8, routed contribution by 1.0, shared contribution by 0.975,
and output logits by 0.94. A single equal-budget comparison provides
little evidence for choosing a search algorithm. Most of the improvement
appeared before varying the final block. The review proposed p069, p115
and p030 as unmeasured follow-ups, using only the selection data.

## Search and evaluation protocol

The first six calibration windows supplied route statistics, gains and
training examples. Two more calibration windows selected rounded states
and decided whether each layer's gains were useful. An expert without
selection traffic kept IQ. A proposed replacement also had to reduce
error on development. The export charges the full additional bytes of
any stored overlay and retains the original IQ rows.

1. Compare complete trajectories using raw IQ, accepted gains, and a
   separate QAT overlay if any expert passed. Every arm routes independently.
2. Select a trajectory on 48 C4 development windows, split into three
   consecutive groups of 16. For each candidate use paired log-loss
   differences. Require two improving groups and subtract the larger of
   the document and group standard errors from apparent improvements.
3. Cache the input to layer 39. Recompute that block for five shared
   settings, three Bayesian proposals and three seeded random controls.
   Test five logit scales per setting. The search space has 405 combinations
   of final router sharpness and routed and shared gains, or 2,025 settings
   including logit scale. Verify the default block against the cached
   state bit for bit. Keep raw IQ if the final choice fails to improve it.
4. Freeze and reload the complete package. Recompute all 40 layers on
   C4 windows 48–63. Compare the same 2,032 next-token predictions with
   BF16 and the published model. Report paired document bootstrap intervals.
   This partition has been used in earlier research and cannot certify a release.
5. Separately, score the first 90 tokens of each of the 25 existing
   [authored passages](../research/eval_suites/qwen35_diverse_development_v1.json)
   with the Qwen4 tokenizer, 2,225 next-token targets. Each domain has five
   texts. This measures short-prefix language modelling, including for the
   document excerpts. It does not test task correctness or long-context recall.

All comparisons use original or decoded weights and FP32 reference arithmetic
on an Apple M5 Max CPU. KL is teacher-to-student over the full vocabulary.
Top-1 is agreement with the teacher. Top-8 overlap is the mean fraction of
the teacher's eight routed experts also selected by the student. The routing
measure includes all positions. The final token has no next-token target.

## Reproduce

Follow the [SDK instructions](qwen4_source_sdk.md#match-the-12-gb-expert-budget-from-source)
or use `python -m scripts.qwen4_matched_study --help`. The run used
`runs/qwen4-matched-20261215-KsEKYE9A` with concurrent teacher capture,
table compression, expert packing and streaming replay. The sequential SDK
can derive the same inputs from the complete cache. We used the previous
teacher slice, an addressed-row probe verified against the final table and
the older trial11 frames for the first row of the expert comparison.
The SDK does not need any of those three files to start a new experiment.

The optional reference checks use the local published hybrid only after
separating them from the build. Run `scripts.qwen4_matched_hybrid` once to
capture its C4 states. Run `scripts.qwen4_matched_domains` without and then
with `--model` to capture the two sets of reference states for the authored
texts. Use the returned pins and the completed study digest for each
comparison. `scripts.qwen4_matched_experts` accepts the ablation recipe
digest to measure the same experts and dispatches against the hybrid.
Use `scripts.qwen4_matched_importance` with that diagnostic's output
digest for the separate six-versus-22-window study.
The [measurement record](../research/results/qwen4_matched_2026_12_15.json)
contains aggregate measurements, the experiment settings and receipt digests.

## Next experiment

Keep the IQ byte allocation fixed. Build a new, disjoint calibration set
with more varied routing, log how much traffic each expert receives and
compare per-expert second moments with layer-wide shrinkage. On the same
development inputs, swap only the gate/up or down weights between candidate
encodings to localise the remaining loss. Include the rotated body and
vocabulary as separate controls before paying for another full training
run. Keep the existing comparison sets out of the optimiser. Only open a
new confirmation set after a frozen candidate passes development checks.
