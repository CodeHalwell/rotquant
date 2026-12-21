# Qwen4-35B-A3B from the original BF16 checkpoint

RotQuant produced a **10,987,783,355-byte** text checkpoint on a Colab Tesla T4.
The run read 1,102 original tensors directly from
[Qwen/Qwen4-35B-A3B at c93e56b](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
It used no upstream GGUF or Unsloth weights. The text scope covers the separate
n-gram table, all 40 decoder blocks, input and output vocabulary, and tokenizer.
It excludes the vision and multi-token prediction components.

**The model met the size target and failed the quality test.** On the fresh
C4 set, perplexity rose **71.75%**. Do not replace either published package
with this checkpoint. The [measured results](../research/results/qwen4_source_2026_12_15.json)
include the export budget, layer measurements, rotation checks and frozen
comparison.

## Full-model results

The evaluator reloaded the packed model on the T4. It compared the model
against the original BF16 weights with FP32 computation on 512 English C4
documents from shard 00520. Each document provided 127 next-token targets.
The 65,024 paired predictions yielded the following results.

| Metric | Measurement |
| --- | ---: |
| BF16 perplexity | 15.72786 |
| Compressed perplexity | 27.01287 |
| Relative increase | +71.7518% |
| One-sided 95% upper bound | +74.7607% |
| Two-sided 95% document bootstrap interval | +68.1640% to +75.2577% |
| Documents with higher mean negative log likelihood | 511 / 512 |
| Teacher KL, top 64 plus a pooled tail | 0.87030 nats |
| Next-token top-1 agreement | 56.76% |
| Router top-1 agreement | 58.08% |
| Top-eight routing overlap | 68.10% |
| Teacher routing mass retained | 74.21% |

The selected experts overlapped on 14,281,087 of 20,971,520 routing slots.
Overlap was 96.0% in the first block, 83.3% in the second and 72.7% in
the fourth. This comparison changes the expert bank, vocabulary, body
and n-gram table together. It cannot identify which component accounts
for the increase. For the next study, isolate each component on development
documents before spending another confirmation set.

The shared ledger reserved the new URLs and token windows against the
frozen manifest. The 00517–00520 sets had zero URL or 13-token span matches
between any two sets. The local controller verified the two per-token loss
arrays, reproduced the paired bootstrap from document means and checked all
40 layers of raw routing choices. The 12 GB recovery used 00519 and a Metal
runtime. Comparing the two checkpoints by their standalone perplexities
would confound model, runtime and document differences.

## Byte accounting

| Component | Stored bytes |
| --- | ---: |
| 10,240 routed experts, BF16 shared experts and routers, layer framing | 6,508,068,160 |
| 128 n-gram shards, including their manifests | 2,720,165,981 |
| Remaining body and untied vocabulary | 1,746,220,742 |
| Tokenizer and top-level manifest | 13,328,472 |
| **Complete text package** | **10,987,783,355** |

Relative to 111,036,131,864 source tensor bytes this saves 90.10% (10.11×).
The package averages 1.583 bits per source element across 55,518,065,792
elements, including 20.48 billion n-gram elements. That denominator matters
when comparing against 35B headline figures. Routed expert frames alone use
6,214,277,120 bytes, or 1.543 bits per routed weight including overhead.

The source model uses a centred sign code and one magnitude byte per
128-value n-gram row. We kept the routers, shared experts and attention
indexers in BF16. The remaining body uses protected tensors and 296
quantised matrices with five-bit codes. The routed bank has 624 of 1,024
gate/up rows and 1,760 of 2,048 down rows in ternary form per expert.
The other rows use binary codes.

## What training changed

The teacher stayed frozen. Each expert learned from BF16 outputs with
quantisation in the forward pass. The fit used randomised Hadamard rotations,
learned pairwise Givens rotations, group scales and latent codes. Four Adam
steps per projection used six 128-token calibration windows. Two more
windows selected the rounded states. We used seed 0 and batches of eight
experts. The training pass kept 17,508 learned rotations in 20,480 projections.
809 expert pairs fell back to their fixed representations.

Mean expert output normalised squared error fell from 0.51553 to 0.49336
(4.30%). The averages give each expert equal weight. When dispatches ran
short, the fitter filled the remaining slots with other tokens from the same
split. 2,216 experts had zero fitting dispatches and 4,489 had zero
selection dispatches. The largest remaining development errors were in
zero-based layers 33, 27, 31, 30 and 32.

| Layer indices | Mean selected error | No fitting routes | No selection routes |
| --- | ---: | ---: | ---: |
| 0–9 | 0.4456 | 406 | 977 |
| 10–19 | 0.4878 | 551 | 1,087 |
| 20–29 | 0.5164 | 611 | 1,190 |
| 30–39 | 0.5237 | 648 | 1,235 |

## Did learned angles help?

**Changing the fitting examples reversed the ranking.** An initial
single-document check favoured fixed angles. The follow-up below found
that the difference depended on which examples the experts saw.

In the first check, moving from 4 to 16
steps with the fixed rotation reduced routed output error by 21.3%.
Increasing that to 32 steps gained a further 0.23%. Training the angles
alongside the codes and scales slightly increased the error at each matched
step count on that document. Repeating available dispatches in both fitting
and selection also made little difference there.

| Training steps | Fixed Hadamard | Learned angles | Learned angles, repeated routes |
| ---: | ---: | ---: | ---: |
| 0 | 0.29569 | — | — |
| 4 | 0.22249 | 0.22359 | 0.22321 |
| 16 | 0.17518 | 0.17615 | — |
| 32 | 0.17478 | 0.17584 | — |

Each cell is the squared difference between the BF16 and unpacked routed
mixtures divided by BF16 output energy, after top-eight weighting and
summation. The shared branch was excluded. All 256 experts used a combined
155,356,928 bytes per variant. This measure differs from the unweighted
expert average above. The comparison used six calibration windows for
fitting, one for state selection and the eighth for comparison. This is one
layer and one comparison document. It gives a control for further study.

To reproduce, run `uv run --extra eval python -m scripts.qwen4_source_ablation
--cache source --output runs/route-study` on the GPU. Repeat with
`--extended` and a new output directory for the 16-step fixed and 32-step
experiments. The SDK exposes `learn_rotation=False` for full-model controls.

### Paired check on 48 documents

The [follow-up](../scripts/qwen4_rotation_check.py) used all 256 experts
in layer zero with the same signs, byte allocation and BF16 routes. It
reloaded the packed weights before scoring. Three disjoint sets of examples
each supplied six fitting documents and one for state selection. Set A used
the original calibration split. B and C came from the first 16 archived
development windows, grouped in eights. The eighth document in each set
was excluded from the paired comparison. All runs scored the same remaining
48 development documents. These documents were separate from the fresh
perplexity confirmation sets.

| Fitting set and steps | Fixed NMSE | Learned NMSE | Learned minus fixed, paired 95% interval | Documents favouring learned |
| --- | ---: | ---: | ---: | ---: |
| A · 4 | 0.227926 | 0.229115 | +0.001189 [+0.001081, +0.001301] | 0 / 48 |
| A · 16 | 0.180766 | 0.180986 | +0.000220 [+0.000051, +0.000373] | 15 / 48 |
| A · 32 | 0.179944 | 0.180336 | +0.000392 [+0.000120, +0.000602] | 9 / 48 |
| B · 16 | 0.179988 | 0.180330 | +0.000342 [+0.000146, +0.000520] | 11 / 48 |
| C · 16 | 0.177123 | 0.176750 | −0.000372 [−0.000657, −0.000105] | 28 / 48 |

The statistic is the mean of document-level routed output errors. Each
interval uses 2,000 paired document resamples at seed 17 and conditions on
one fitted pair. The five rows share documents. Weighting documents by
teacher output energy gave the same direction in all five comparisons.
On this layer the variation across calibration
sets exceeded the size of the angle effect. The result gives no reason to
assume either strategy wins across the full model.

Both approaches start from the same randomised Hadamard transform. The
learned arm adjusts 64 pairwise angles shared across groups within each
projection. Both arms optimise their own codes and scales. The row allocation
is determined at initialisation. Each arm could revert to the starting
weights. Neither had access to the other arm's trained weights during those
experiments. The SDK now supports `compare_rotations=True` to retain the
lower-error trained pair separately for each expert on calibration data.
That option needs separate testing on unseen examples.

To repeat the paired check, pass the pinned `dev/records.json` generated by
`scripts.qwen4_recovery_blind` to the following command.

```bash
uv run --extra eval python -m scripts.qwen4_rotation_check \
  --cache source --records "$DEV_RECORDS" --output runs/rotation-comparison
```

## Reproduction and scope

The [SDK guide](qwen4_source_sdk.md) describes the packed Python loader,
byte budgets and scoring workflow. The model manifest SHA-256 is
`1b0494075aef2d959d3e6b0ae648b386870fde5caa684c9768b0a71bb115b931`.
The separate [12 GB coding recovery](qwen4_loopfix_2026_12_15.md) uses the
existing custom llama.cpp format. The direct-source checkpoint requires
the research loader. Free-running generation, coding loops and tokens per
second for this format remain unmeasured.
