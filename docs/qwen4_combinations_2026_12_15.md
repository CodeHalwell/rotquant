# Qwen4-35B-A3B from the original BF16 weights · 15 December 2026

**The lossless teacher cache works. The student still misses the quality
target.** The complete text weights went from 111.036 GB
to 75.004 GB. The recovered 10.988 GB research model
packed down to 10.427 GB with two lossless codecs. Its development perplexity
was 26.69 against 17.63 for BF16. The largest loss came from compressing
the routed experts.

| Source component | Original bytes | Stored weight bytes | Retained |
| --- | ---: | ---: | ---: |
| BF16 outside the n-gram table | 70,075,214,080 | 47,382,059,638 | 67.62% |
| All 128 BF16 n-gram shards | 40,960,917,504 | 27,622,091,175 | 67.44% |
| Integer indices | 280 | 280 | 100% |
| **All 1,102 text tensors** | **111,036,131,864** | **75,004,151,093** | **67.55%** |

The weight payload saved 36.032 GB. The full directory
occupies 75,030,188,833 logical bytes including the tokenizer,
the compact replay rows, digests and receipts. Its measured name is
`Qwen4-35B-A3B-BF16-DF11-10.81bpw`. We count linked ranges once
within the full cache. The diagnostic and full directories share those
files on disk.

## Lossless savings after quantisation

The Python research checkpoint uses binary and five-trits-per-byte
routed projections, 128-wide signed Hadamard rotations, learned Givens
angles where selected, a five-bit dense body, a sign n-gram table and
the new gain correction. The original run used four QAT steps. Recovery
updated scales without retraining the angles or codes.

| Representation of this same student | Exact bytes | Bits per original floating-point parameter | Bytes saved vs unpacked |
| --- | ---: | ---: | ---: |
| Python model directory | 10,987,798,368 | 1.5833 | — |
| DF11 on remaining BF16 | 10,882,860,926 | 1.5682 | 104,937,442 |
| DF11 plus rANS | **10,427,121,704** | **1.5025** | **560,676,664** |

The archive sizes count the single transport file including framing.
Verification receipts are separate. Both archives were restored into
fresh temporary directories. Every file digest and the original model
manifest matched. The [detailed name](quantisation_names.md) for the
smaller archive is
`Qwen4-35B-A3B-RQ-BT-H128-Givens-W5-PLEsign-Gains-DF11aux-rANS-1.50bpw`.

Only 336,521,472 bytes of source-precision BF16 remained in the student.
The original archive grouped contiguous BF16 spans. The combined archive
uses per-tensor boundaries. It spent 231,223,589 bytes on BF16, applied
rANS to selected other streams and spent 533,884 bytes on outer framing.
Blocks with no saving stayed literal.

| rANS stream | Measured bytes saved before outer framing |
| --- | ---: |
| High bytes of FP16 scales and angles | 185,404,059 |
| Byte streams including packed trits and JSON | 168,047,722 |
| Last byte of each 17-byte n-gram row | 51,669,843 |
| Five-bit body codes | 50,791,041 |

The combined archive saved **5.10%** over the unpacked student, or
455,739,222 additional bytes beyond the first archive. Restoring the
archive preserves the quantised model's approximation error. The
current inference loader uses the unpacked weights.

## Verifying the teacher and rotation stages

The source is the language model at Qwen revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. Its 55,518,065,792 BF16
parameters include the 20.48B-entry n-gram embedding and the untied output
head. There are also 35 integer indices. Vision, multi-token prediction,
KV cache and temporary workspaces are outside these figures. Sizes use
decimal GB.

[DFloat11 v3](https://arxiv.org/pdf/2504.11651v3) codes the BF16 exponent
while preserving the sign and fraction. RotQuant uses the authors'
eight-byte lanes and 512-lane layout in bounded 8 MiB frames. Small or
incompressible data can stay literal. The outer framing, SHA-256 checks
and CPU implementation are specific to RotQuant. The original model
can be recovered tensor by tensor, so rotation and training operate on
the original values. Neither step requires an Unsloth checkpoint.

Four 131,072-value samples from the embedding, router, gate/up and down
projections matched the [reference encoder](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py)
on all five streams. These were the lookup tables, exponent codes, remaining
bits, offsets and gaps. A separate experiment fitted experts 0–3 of layer
zero from raw BF16, from the diagnostic cache and again from the
completed lossless teacher cache. In each of the
fixed-angle and learned-angle 16-step runs the resulting 2,427,452 packed
bytes were identical across input formats. The two rotation methods
produce different weights from each other.

The complete source capture checked each restored tensor against its original
hash. The packed-frame comparison used four experts. No CUDA-resident
DFloat11 decoder, GPU memory saving or inference gain was measured here.

## Which changes help one another?

### Routed expert outputs in layer zero

The target is the original BF16 routed branch evaluated at the same
activations and routes. The metric is the mean over 48 development
windows of squared output error divided by teacher output energy.
All 256 experts together occupy **155,356,928 bytes** in every arm.
The 16-step study fits on 22 windows, caps the routed examples used for
the projection fit at 64 per expert and reserves two calibration windows
for selection. Sixteen experts received no fitting dispatches and 78
received no selection dispatches. The projection fit fills unused slots
with other tokens from the respective split.

| Method | Without fitted gains | With fitted gains |
| --- | ---: | ---: |
| Fixed signed Hadamard and QAT | 0.148516 | 0.129149 |
| Learned Givens angles during QAT | 0.148718 | 0.129340 |
| Fixed QAT, then discrete refinement | 0.150250 | **0.128514** |
| Fixed QAT, then angle correction and discrete refinement | 0.150260 | 0.128526 |

Refinement on its own increased this error by 0.001734. After gain
calibration it reduced error by 0.000634 versus gains alone, winning
40 of 48 paired windows. The difference between these two effects was
**−0.002369** with a paired 95% bootstrap interval of [−0.002729, −0.002073].
With a 32-example cap the interaction was −0.003023 and the combination
won 47 of 48. These effects are in layer error units. Perplexity is
measured separately.

The learned QAT arm retained nonzero angles in 511 of 512 projections.
With gains, its mean error exceeded the fixed arm by 0.000192, with
a paired 95% interval of [0.000117, 0.000265]. A separate damped angle
correction before refinement had a much smaller effect. Its interval
relative to refinement plus gains included zero. For this calibration set,
increasing coverage and fitting the routed sum mattered more.

The interaction also depends on how far fitting has progressed. With six
fitting windows and 32 slots per expert, two rounds of eight candidate
edits per row lowered four-step error from 0.227086 to 0.195062, but
raised 16-step error from 0.180191 to 0.182017 without gains. Starting
from PTQ, four rounds of 16 candidate edits reached 0.195808 on six
fitting windows and 0.189995 on 22.

### How the changes work

* **Discrete refinement** scores changes to binary or ternary codes using
  the residual against teacher outputs and a weight penalty. It evaluates
  prefixes of ranked changes including the cross terms from correlated
  input channels. A line search then refits group scales and checks the
  result after FP16 rounding. This uses activation curvature related to
  [GPTQ](https://arxiv.org/abs/2210.17323). The prefix search and gain
  calibration here are RotQuant experiments.
* **Gains** fit one scalar per expert jointly, using all eight simultaneous
  routing weights. The regulariser pulls gains towards one. The fit uses
  the actual dispatched activations, with identity for unobserved experts.
  Gains are folded into the down-projection scales. The 40-layer recovery
  keeps an update only if it reduces selection error after reload. The
  layer-zero ablation reports the fitted treatment directly. See
  [MoEQuant](https://arxiv.org/abs/2505.03804) for related work on
  calibration and routing.
* **Table coding** replaces a centred sign row with a trellis code at
  17 bytes per row. The refined encoder checks extra paths using factors
  0.85 and 1.15, then selects with the production decoder. The search
  relates to [QTIP](https://arxiv.org/abs/2406.11235). The codebooks add
  1,048,576 bytes across 128 shards. On 130,227 distinct rows, normalised
  squared error fell from 0.351592 to 0.270506 and then 0.267677. Refinement
  improved 56,567 rows, leaving the rest unchanged. This probe includes
  the addresses of the calibration and development windows only.

## What explains the full-model error?

The experiment used 16 previously used C4 development windows, indices
16–31 of the 64-window set, with 128 tokens each. Each arm predicted
2,032 tokens and recomputed its own top-eight routing decisions across
40 layers. The teacher was reconstructed from the verified diagnostic
DF11 cache and the original BF16 values of the n-gram rows addressed
by these windows. Every arm used the same documents and CPU scorer.

The first eight arms form a complete three-factor comparison. A named
component uses the compressed representation. Other components retain
their original BF16 values. The body includes the vocabulary and head.
The router and shared expert remain at source precision throughout.
KL is the full-vocabulary divergence from teacher to student in nats
per target. Overlap counts shared experts in the top eight, averaged over
all layers and all input positions.

| Compressed components | PPL | Change from BF16 | KL | Top-1 agreement | Top-8 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| None (BF16) | 17.629 | — | 0 | 100% | 100% |
| W5 body | 17.741 | +0.64% | 0.040 | 89.17% | 93.41% |
| Binary and ternary experts | 26.819 | +52.13% | 0.901 | 55.96% | 71.83% |
| Body and experts | 27.903 | +58.28% | 0.933 | 54.87% | 71.20% |
| Sign table | 17.913 | +1.61% | 0.089 | 86.96% | 89.36% |
| Body and sign table | 18.117 | +2.77% | 0.109 | 84.50% | 88.55% |
| Experts and sign table | 29.539 | +67.56% | 1.019 | 53.35% | 69.25% |
| All three, original direct model | 30.741 | +74.38% | 1.050 | 53.10% | 68.59% |
| All three, trellis rows | 29.903 | +69.63% | 1.013 | 53.45% | 69.22% |
| All three, refined trellis rows | 29.862 | +69.39% | 1.034 | 52.56% | 68.93% |
| **All three, fitted gains on sign model** | **26.688** | **+51.39%** | **0.888** | **56.55%** | **72.05%** |
| Fitted gains and refined trellis rows | 26.177 | +48.49% | 0.867 | 55.86% | 72.27% |

The direct model added 0.55606 nats of loss per target. Averaging incremental
effects over every ordering of the three changes (Shapley attribution)
assigns 0.47493 nats to the experts (**85.4%**), 0.05721 to the table
(10.3%) and 0.02392 to the body (4.3%). The expert and table interaction
added 0.07824 nats [0.05353, 0.10670] averaged over the body settings.
Treating their errors as independent misses this penalty.

### Full checkpoint and diagnostic probes

A preliminary screen on the same documents moved PPL from 30.7406
to 27.0852 with a uniform 1.35 multiplier on routed outputs. The best
logit multiplier with no expert correction was 1.0 among the five tested.
That prompted a joint fit per layer. The new 40-layer checkpoint reuses
the original expert codes and angles, sign table, protected weights,
body and vocabulary. It changes down-projection scales and their
checksums. All 40 layers improved on the two selection windows. Their
mean normalised mixture error fell from 0.39040 to 0.36195.

On development data, fitted gains lowered PPL by **13.18%** against
the direct model, with lower loss on 15 of 16 documents and a paired
95% interval of [−15.30%, −10.92%]. The increase against BF16 was still
**51.39%** [40.93%, 63.79%]. The earlier [71.75% increase](qwen4_source_2026_12_15.md)
was measured on different documents and cannot serve as the paired control.

The trellis comparisons replace only the addressed rows and hold the
original expert allocation fixed. The best point estimate combined
gains and refined trellis rows. Its incremental PPL change against gains
alone was −1.92% [−4.55%, +0.76%], with 12 wins in 16 documents and lower
top-1 agreement. The gain-by-table interaction in loss was +0.00964 nats
[−0.00611, +0.02754]. These data do not resolve whether that pair is
synergistic. No complete trellis checkpoint was exported.

All intervals here use 2,000 whole-document bootstrap draws, seed 17.
These are repeated development comparisons. No fresh documents were
reserved, no generation-loop screen was run for this format and
neither published release changed.

## Next controlled experiment

1. Compare the gain-only model with 16-step fixed QAT plus gains, then
   add two rounds of discrete refinement at the same bytes. Use 22 fitting
   windows and a cap of 64 routed examples. Report both selection and
   routed-only comparison errors, especially for experts with no dispatches.
2. Test the [layer allocation proposal](qwen4_source_allocation.md) against
   the strongest matched control and include the measured archive size.
   Allocate precision to the routed experts first. A smaller transport
   archive does not automatically free resident memory.
3. Repeat the best pair on separate development windows. A full trellis
   export must count the extra codebook bytes and preserve the expert
   allocation to isolate the table. A replanned budget is a different arm.
4. Reload the candidate and replay the coding cases with protection off.
   Reserve fresh documents only after freezing a credible candidate.
   Use the original ledger and exclude every previous confirmation lock.

The [SDK walkthrough](qwen4_source_sdk.md) gives the reproduction commands.
The [machine-readable results](../research/results/qwen4_combinations_2026_12_15.json)
contain the digests, per-document measurements, paired intervals, code
coverage, byte accounting and development brief. Raw text and token IDs
stay outside this report.
