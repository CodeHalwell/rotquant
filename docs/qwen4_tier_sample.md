# Recompressing Qwen4 expert weights from different source precisions

**Q4_K_XL is worth screening as a hybrid source.** On the measured expert
sample, moving from Q3_K_XL to Q4_K_XL reduced the mean layer error by
1.17 percentage points on mixed text and 0.40 points on code. Increasing
from Q4_K_XL to Q6_K_XL raised mixed error by 0.02 points and reduced code
error by 0.34 points. All comparisons use the same final IQ payload.

Compressing directly from BF16 beat the untouched UD-IQ1_S weights at
identical bytes by **5.50 points on mixed text and 1.36 on code**. Direct
compression also beat repacked Q4_K_XL and Q6_K_XL on code in seven and
six of the eight layers, respectively. This diagnostic measures local
reconstruction. It cannot establish perplexity, accuracy or the quality of
a complete 12 GB model.

## Measured error on selected experts

[Results and per-layer measurements](../research/results/qwen4_tier_sample.json)
include the original BF16 control and ten
[GGUF variants](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad).
Each source was decoded and scored, then separately compressed from its
own weights into the same **11,730,944-byte** sample. The first two
error columns measure the source directly. The last two measure the final
rounded IQ codes and scales. All four columns show mean layer normalised
squared error as a percentage of the BF16 contribution's energy. Lower
is better.

| Input | Sample MB | Mixed source | Code source | Mixed after IQ | Code after IQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 100.663 | 0.000% | 0.000% | 17.666% | 24.602% |
| UD-IQ1_S | 11.731 | 23.165% | 25.961% | 25.023% | 28.258% |
| UD-IQ2_M | 19.694 | 3.810% | 4.528% | 20.674% | 28.344% |
| UD-Q2_K_XL | 20.906 | 3.096% | 3.702% | 19.965% | 27.622% |
| UD-Q3_K_XL | 25.559 | 1.388% | 1.451% | 18.764% | 25.618% |
| UD-IQ4_XS | 27.263 | 0.760% | 0.924% | 18.034% | 25.268% |
| UD-Q4_K_XL | 34.177 | 0.260% | 0.266% | 17.597% | 25.214% |
| UD-Q5_K_S | 35.373 | 0.157% | 0.163% | 17.629% | 25.176% |
| UD-Q5_K_XL | 37.945 | 0.097% | 0.106% | 17.677% | 25.028% |
| UD-Q6_K_XL | 41.288 | 0.045% | 0.053% | 17.616% | 24.875% |
| Q8_0 | 53.477 | 0.006% | 0.006% | 17.386% | 24.578% |

IQ4_XS also merits a low-cost trial. Its sampled source matrices used
20.2% fewer bytes than Q4_K_XL and finished 0.44 points higher on mixed
text and 0.05 points higher on code. Both arms have the same final size.

The raw UD-IQ1_S sample already has the target layout. Its source columns
show the quality of keeping its bytes untouched. Re-encoding that arm
adds an unnecessary second quantisation, included to measure the damage.
Q8_0 is a separate reference from the dynamic XL family. For published
task results and complete download sizes see the
[Unsloth comparison](qwen4_unsloth_elbow.md).

## Why the precision label can mislead

The sampled Q4_K_XL model already uses Q5_K on four down projections
and Q6_K on the other twelve. Those twelve have **identical bytes** to
the corresponding Q6_K_XL down projections. Its gate and up projections
split evenly between Q4_K and Q5_K. Upgrading the whole source therefore
affects only a subset of these weights. The n-gram table, attention,
router and other tensors are outside this experiment.

For each layer, both selected experts receive the original BF16 inputs and
router scores. We sum their routed SwiGLU contributions per token before
squaring the difference against BF16. The layer score is the sum of those
squared differences divided by the sum of squared BF16 contributions.
Each active layer has equal weight in the table. The JSON also records
pooled scores. Layer 39 alone supplies 86.3% of mixed and 93.6% of code
reference energy, so pooling makes that layer dominate.

Before repacking, Q6_K_XL cut mean code error by 80.2% relative to
Q4_K_XL. After repacking, that relative reduction was 1.35%.
The mixed ordering flips if layer 39 is omitted.
For code, removing any one layer leaves a Q6_K_XL gain between 0.11 and
0.48 points. These are sensitivity checks on eight chosen layers.

## Sample and controls

* Layers 0, 8, 16, 23, 24, 31, 32 and 39 cover all three target layouts.
  Each contributes the highest-ranked code specialist and the other
  expert with the most router mass on pooled fit traces. Mass uses
  squared router scores, weighted 60% adaptive and 40% projection.
  This selects 16 experts out of 10,240 and 50,331,648 weights per source.
* Disjoint calibration selection rows supply 1,024 mixed tokens and
  128 code tokens, with 1,840 and 337 selected dispatches respectively
  across the eight layers. Some experts have very few dispatches.
  No fresh holdout was opened. Every arm uses the same original routes.
* Each source uses its own down importance and refit targets. Gate/up
  feedback uses the same 12,288 BF16 calibration inputs, damping 2,
  a pooled prior of 64 samples and a ridge penalty of 0.5. Rounded scale
  refits include 64 shared fit inputs drawn with seed 17. No per-layer
  selection between raw and refitted scales, sparse patches, gain profiles
  or integer search is included.
* The IQ gate/up and down layouts are IQ1_S and IQ2_XXS through layer 23,
  IQ1_M and IQ2_XXS through layer 31, then IQ2_XXS and IQ2_XS through
  layer 39. The direct BF16 control uses these same settings.

## What changed after optimising the gate and up codes together

We ran a [second offline experiment](../research/results/qwen4_tier_joint.json)
on six sources. All 48 starting layer results reproduced the earlier
measurements exactly. The optimizer fitted each source to its own outputs
on routed training rows plus 64 common rows. It compared the original
pair of packed blocks with changing the gate, up, or both to a uniform
importance encoding. The repacked down matrix stayed fixed. We used one
pass with penalty 0.25 for every layer and evaluated every result against
the original Qwen BF16 reference on the separate calibration panels.

| Input | Mixed after joint search | Code after joint search |
| --- | ---: | ---: |
| BF16 | 17.436% | 24.554% |
| UD-Q3_K_XL | 18.463% | 25.910% |
| UD-IQ4_XS | 17.917% | 25.232% |
| UD-Q4_K_XL | 17.428% | 25.104% |
| UD-Q6_K_XL | 17.260% | 24.832% |
| Q8_0 | 17.206% | 24.463% |

The Q3 to Q4 step bought 1.03 points on mixed text and 0.81 on code.
Q4 to Q6 bought 0.17 and 0.27. Q4 is a reasonable starting point for
the next hybrid comparison. Q8 had the lowest absolute error here.
Direct BF16 and Q4 were within 0.01 points on mixed text, while BF16
led Q4 by 0.55 points on code. The sample does not establish a universal
threshold. Pooling output energy instead of averaging layers puts Q4
ahead of Q6 on mixed text, largely because of layer 39.

Each set of 16 compressed experts occupied **11,732,224 bytes** in eight
safetensors files, including 1,280 bytes of headers. We verified every
file hash and payload size. Paths in the receipt are relative to the
private output folder. These are partial expert sets. No Unsloth tensor
entered the [direct model study](qwen4_joint_codes_2026_12_16.md).

## Replay

Use the [pinned llama.cpp build](../scripts/build_rotquant_llama_cpp.sh),
the local original Qwen BF16 cache or its lossless DFloat11 archive, and
the adaptive and projection runs containing the pinned calibration traces.
Set `ADAPTIVE`, `PROJECTION` and `BF16_CACHE` to those directories.
The range step requires HTTPS. The score step runs offline.

```sh
work=$(mktemp -d runs/qwen4-tier-sample-XXXXXXXX)
python -m scripts.qwen4_tier_sample prepare \
    --base "$ADAPTIVE" --run "$PROJECTION" --folder "$work/ranges"
python -m scripts.qwen4_tier_sample score \
    --base "$ADAPTIVE" --run "$PROJECTION" --folder "$work/ranges" \
    --cache "$BF16_CACHE" --pin 6f83b6118b6712533a77c624d84f3d48b3cf315aebe1f1cea155c4ba4e1c50b7 \
    --output "$work/sample.json"
python -m scripts.qwen4_tier_sample joint \
    --base "$ADAPTIVE" --run "$PROJECTION" --folder "$work/ranges" \
    --cache "$BF16_CACHE" --pin 6f83b6118b6712533a77c624d84f3d48b3cf315aebe1f1cea155c4ba4e1c50b7 \
    --output "$work/joint"
python -m pytest -q tests/test_qwen4_tier_sample.py
```

The pinned range manifest covers ten 11 MiB prefixes and 480 individual
expert matrices, **422,756,352 bytes** total. Each response must be HTTP
206 with matching range and shard length. SHA-256 digests cover the sampled
bytes only. All outputs use new paths and the score step verifies every
range, header, fit trace and source tensor against the recorded inputs.
