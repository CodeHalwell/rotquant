# Qwen4 at 12 GB · teacher-guided activation correction

[Verified measurements](../research/results/qwen4_activation_2026_12_17.json) · [Reproduction commands](qwen4_source_sdk.md#fit-teacher-guided-activation-corrections) · [Previous study](qwen4_coverage_2026_12_16.md)

**The 11,994,389,533-byte model missed the 2% target.** On 512 fresh
English C4 documents, perplexity rose **10.60%** relative to the original
BF16 model. The one-sided 95% upper bound was **+11.75%**. Both numbers
must be below 2%. No model was promoted or published.

| Fresh measurement | Result |
| --- | ---: |
| BF16 perplexity | 15.6051 |
| Compressed perplexity | 17.2586 |
| Full-vocabulary teacher KL | 0.39752 nats |
| Top-1 agreement | 71.69% |
| Top-eight expert overlap | 79.77% |
| Predictions | 65,024 |
| Text bytes saved vs BF16 | 89.20% |
| Space left under the experiment's byte limit | 64,976 bytes |

The evaluator selected the **jointSplit** package on development data
and reserved C4 shard 00525 once. It verified all eight previous locks
and recorded zero document overlap. Each document contributed 127
predictions. The bound uses 2,000 paired bootstrap draws over documents
with seed 17. The [previous direct control](qwen4_joint_codes_2026_12_16.md)
measured **+8.94%** with an upper bound of **+9.91%** on shard 00524.
The two confirmations used different documents, so the difference
between these percentages does not isolate the correction's effect.
The paired development comparison below uses the same texts for every
model.

## What changed

We used original Qwen text tensors at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8`, recovered losslessly from
the DFloat11 cache. The control is the [direct top-16 model](qwen4_joint_codes_2026_12_16.md),
called `fine`. All nine builds preserve its n-gram table, vocabulary,
protected down projections, sparse repairs, existing gains and output
calibration. None uses Unsloth weights. The byte limit is 11,994,454,509
decimal bytes including the tokenizer, compressed weights, corrections,
scales and metadata. Vision, multi-token prediction, runtime buffers and
KV cache are outside this text package.

We recorded the control's actual inputs and dispatch decisions across
40 layers. Each layer had 6,144 aligned fitting rows from 84 windows.
The first 36 windows contributed all 128 positions each, and the next
48 contributed 32 positions each. Eight other mixed windows and four
code windows were reserved for checking the correction. No fresh
documents entered fitting or selection.

* **unit** fits an offset and a scale per channel. It restores each token's
  input norm after the correction. **slope** applies one quarter of the
  fitted change from the identity without an offset or norm restoration.
  Both adjust routed expert inputs in all layers. The router and shared
  expert still see the original input at that layer.
* **folded** scales original BF16 gate and up columns for the 16 busiest
  experts in each layer and requantises them. We keep the new codes only
  if the serialized proposal fits its allowance and improves routed
  output error on both calibration panels. The control uses additional
  code specialists whose weights are retained outside the proposal.
* **middle25** and **middle50** restrict the slope to zero-based layers
  17 and 20–29, at quarter and half strength. **cross** instead learns
  how channels move together. It fits a rank-three correction to the
  teacher minus student input by regularised regression on those same
  layers. The two FP16 factors per layer occupy 270,496 bytes including
  the tensor header. The diagonal sidecar occupies 246,136 bytes.
* **joint25** applies middle25 on top of folded. **jointSplit** applies
  the same runtime correction only at layers 22, 24, 25, 26, 28 and 29,
  the six of those 11 where the folded proposal was rejected.
  **foldcross** pairs the folded bank with the cross-channel correction.

## What local error predicted

On layer 23, the re-encoded slope reduced routed output MSE by 0.77%
on mixed text and 0.69% on code relative to the control. It saved 1,510
bytes on that layer. A matched re-encode with identity scaling raised
error by 4.32% and 3.25%. The pilot replayed FP32 student inputs. The
40-layer build replayed BF16 captures with the original dispatch
probabilities and kept 16 layer changes. Those 16 averaged 0.56% lower
error on mixed text and 0.40% lower on code. The final package saved
13,726 bytes including its updated manifest.

On the 11 layers identified in the [routing study](qwen4_coverage_2026_12_16.md),
we tested seven diagonal settings and six cross-channel settings. Each
measurement held the control's inputs, expert choices and probabilities
fixed up to the point of correction. The half-strength slope cut average
routed output MSE by 3.29% on mixed text and 4.24% on code. It won on
both panels in all 11 layers. Quarter strength gave a smaller local
gain, yet lower full-model perplexity on both development panels. This
is why the optimiser checks the downstream effect before selecting a
checkpoint.

## Development results

The C4 panel has 32 documents and 4,064 targets. The second panel has
25 passages and 2,225 targets split across code, maths, tool use,
multilingual text and document excerpts. Percentage changes compare
each complete package with BF16. KL is full-vocabulary teacher KL in
nats. Top-1 measures agreement on the most likely next token and expert
overlap measures how many of the eight routed experts match. All three
use C4. These runs used the Mac CPU projection loader.

| Model | Bytes | C4 PPL | C4 change | Five-domain change | Code PPL | KL | Top-1 | Expert overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 111,036,131,864 | 13.778 | — | — | 12.612 | 0 | 100% | 100% |
| Control | 11,994,156,848 | 15.413 | +11.87% | +8.16% | 14.770 | 0.41060 | 72.27% | 79.73% |
| middle25 | 11,994,403,294 | 15.336 | +11.31% | +8.30% | 14.742 | 0.41431 | 71.88% | 79.70% |
| cross | 11,994,427,675 | 15.386 | +11.67% | +8.66% | 14.778 | 0.41074 | 72.47% | 79.73% |
| middle50 | 11,994,403,294 | 15.393 | +11.73% | +8.59% | 14.818 | 0.42172 | 71.58% | 79.61% |
| jointSplit | 11,994,389,533 | 15.403 | +11.80% | +7.60% | 14.911 | 0.42245 | 70.77% | 79.69% |
| slope | 11,994,403,294 | 15.403 | +11.80% | +9.15% | 15.120 | 0.42565 | 70.77% | 79.36% |
| joint25 | 11,994,389,533 | 15.419 | +11.91% | +7.29% | 14.926 | 0.42456 | 70.74% | 79.65% |
| folded | 11,994,143,122 | 15.451 | +12.15% | +7.80% | 14.897 | 0.42155 | 70.87% | 79.69% |
| foldcross | 11,994,413,914 | 15.454 | +12.17% | +8.07% | 14.958 | 0.42265 | 71.09% | 79.69% |
| unit | 11,994,403,293 | 16.271 | +18.09% | +13.87% | 16.272 | 0.47996 | 67.81% | 78.50% |

For the paired comparison, the baseline is the direct control. Intervals
use 2,000 document resamples and do not adjust for searching nine
candidates.

| Model | C4 vs control | 95% interval | Five domains vs control | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| middle25 | -0.50% | -0.88% to -0.12% | +0.13% | -0.43% to +0.68% |
| cross | -0.18% | -0.55% to +0.19% | +0.46% | -0.10% to +1.00% |
| middle50 | -0.13% | -0.61% to +0.36% | +0.40% | -0.41% to +1.23% |
| jointSplit | -0.07% | -0.87% to +0.75% | -0.52% | -1.88% to +0.90% |
| slope | -0.06% | -0.69% to +0.59% | +0.91% | +0.11% to +1.80% |
| joint25 | +0.04% | -0.78% to +0.87% | -0.81% | -2.16% to +0.68% |
| folded | +0.25% | -0.57% to +1.11% | -0.33% | -1.63% to +1.06% |
| foldcross | +0.26% | -0.52% to +1.12% | -0.08% | -1.57% to +1.45% |
| unit | +5.56% | +3.89% to +7.30% | +5.28% | +3.15% to +7.57% |

The selection rule required lower C4 perplexity than the control and
no increase in pooled perplexity across the other five domains. Only
**jointSplit** passed that screen. Its paired intervals both include zero.
It also raised code perplexity from 14.770 to 14.911 and reduced C4
top-1 agreement from 72.27% to 70.77%. These results measure token
prediction. They do not establish chat quality, code execution accuracy
or llama.cpp speed.

## Limits of selecting between the current packages

Even choosing the lowest-loss model separately for each development
document with hindsight, across the nine challengers and the control,
gives C4 perplexity **15.120 (+9.75%)** and pooled perplexity
**12.327 (+5.13%)**. These are optimistic bounds for picking one of
the ten complete packages per document. They do not bound alternative
encodings, new weights or layer combinations.

The input correction also failed to recover the routing decisions
identified in the earlier study. On C4, layer 23 retained 71.98% of
BF16's experts in the control and 71.71% in jointSplit. The lowest
overlap still occurred at layer 23 for both packages.

## Separate follow-up on expert gains

After the confirmation, we [tested a gain-only build](../research/results/qwen4_activation_gain_2026_12_17.json)
using the original calibration data. We fitted gains against the BF16
expert mixture at the teacher's own activations and dispatch decisions.
The compressed side used its own activations and routing probabilities.
No confirmation data entered the fit or the development comparison.

The full fitted gain update reduced average local output MSE by 3.70%
on mixed text and 3.99% on code. But the ratio of output energy to
teacher energy fell from 0.688 to 0.550 and from 0.681 to 0.538
respectively. Mean cosine similarity declined slightly on both panels.
Part of the lower error came from shrinking the outputs.

We applied 40% of the update only where both MSE and cosine similarity
improved on both panels. This changed 1,784 gains across seven layers
and produced an **11,994,157,412-byte** package. Code perplexity fell
from 14.770 to 14.641, but C4 rose from 15.413 to 15.429. The gap to BF16
was **+11.98%** on C4 and **+8.16%** on the pooled panel. The model
failed the development screen. No further fresh documents were used.

The next experiment should target the direction of the expert output.
At layer 23, keep the output energy close to the control while fitting
the gate and up codes jointly against the teacher's actual mixture.
Measure cosine similarity, MSE and routing overlap downstream before
allocating bytes to more layers.

## Reproducibility

The shared evaluator decodes one layer at a time for models with
identical expert weights. It reuses the common prefix through layer 16
and keeps independent hidden states and routing after divergence. Each
model is checked separately before and after scoring. The development
report identifies all nine candidates. Its SHA-256 was bound to the
fresh reservation alongside the selected model's manifest and scoring
parameters. A fresh run uses the stored coefficients and batches of
eight documents, with the BF16 teacher evaluated independently.

* Study directory `runs/qwen4-activation-20261217-xbdhSycN`
* Frozen package `jointSplit/frozen`
* Manifest SHA-256 `18462bd0c024f43d6f1b32b9262e75dd7bab6453d0ff81c35a2e98b0cff8c437`
* Confirmation SHA-256 `43055e8ddb459abbdd46d11a73a6ecbf103d20b2eaa5a34b2be38bfb9ef8b468`
* Preserve the nine locks from 00517 through 00525. The private calibration
  traces, document-level losses and reservation ledger stay outside the
  repository's aggregate results.

## Local storage

The disk monitor sampled free space every 15 seconds during the study.
Free space started at 35.02 GB, reached a minimum of 20.33 GB and ended
at 20.87 GB. These filesystem readings include swap and other applications.
The ten research packages share unchanged files through APFS clones where
available. The size tables count every byte of each standalone package.
The independent gate-code writer's preflight needs 29.17 GB, including
its 16 GiB free-space reserve, and failed at the end of this run.
