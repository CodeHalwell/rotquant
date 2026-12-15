# Rotated ternary and mixed precision

RotQuant can now spend the bytes saved by ternary projections on higher
precision elsewhere in the same block. On Qwen3.8-27B block 0, the recipe
under 100 MB used ternary for four projections, 3 bits for the attention
gate and 4 bits for the attention output. It reduced relative output MSE
by **43.1%** against uniform 2-bit and used 735,888 fewer bytes.

## What changed

* The [PrismML PTQ1_0 layout](https://github.com/PrismML-Eng/llama.cpp/blob/prism/ggml/src/ggml-quants.c)
  stores 128 signed ternary symbols in 26 bytes with a two-byte FP16 scale.
  That is 1.75 bits per weight for complete groups. RotQuant separately stores
  its randomised Hadamard signs, pads the last group in each row and counts
  both costs. RotQuant fits the scales and assignments from the source weights.
  The experiment used Qwen's BF16 release. It did not use a trained Bonsai
  checkpoint.
* `--bits ternary,2,3,4` lets packed trits compete with scalar quantisation.
  `--ternary-blocks 1024,128` tests two rotation sizes, each reduced to the
  greatest common divisor with the input width. The scale group stays at 128.
  The first rotation size applies to the vocabulary. Tied embeddings share a
  single packed matrix. Untied input and output matrices are fitted separately.
* `--block-trials 64` lets the allocator test substitutions in the decoder
  block and score combinations at several byte limits. The [automatic
  workflow](auto_compress.md) selects whole models using validation perplexity
  and checks the reloaded winner on held-out data.
* Mixed exports use RotQuant v4 safetensors. The PyTorch path decodes
  projections as needed. The checkpoint does not include a GGUF converter,
  native ternary kernels or runtime KV state. The selected cache settings
  appear in the run report.

## Qwen3.8-27B block 0

The [initial study](../research/results/qwen38_27b_hybrid_2026_12_12.json)
used four calibration prompts (69 tokens), 54 distinct block evaluations
and four held-out prompts (64 tokens). The [frozen replay](../research/results/qwen38_27b_hybrid_fresh_2026_12_12.json)
loaded the same fitted weights for 16 new prompts (265 tokens) without
changing the allocation. The prompts use token IDs in the cached embedding
range 11–14367. Both runs used FP32 CPU execution on the first Gated DeltaNet
block. The reference block holds 766,546,368 bytes at BF16.

| Recipe | Tensor bytes | Initial error | Fresh error |
| --- | ---: | ---: | ---: |
| Ternary, rotation 1024 | 85,268,928 | 5.6685% | 4.6517% |
| Uniform 2-bit | 100,267,088 | 2.8632% | 2.2893% |
| Ternary + 3/4-bit at the 2-bit limit | **99,531,200** | **1.7073%** | **1.3020%** |
| Uniform 3-bit | 148,109,408 | 0.5517% | 0.4941% |
| Mixed 2/3/4-bit | 145,487,968 | 0.4217% | 0.2704% |
| Ternary + 3/4-bit at the 3-bit limit | **147,365,760** | **0.4182%** | **0.2496%** |
| Ternary + 4-bit at the largest limit | 158,507,200 | 0.3588% | 0.2099% |
| Previous 3/4-bit mix | 167,115,520 | 0.1938% | 0.1691% |

Error is the sum of squared output differences over valid tokens divided by
the sum of squared reference outputs, expressed as a percentage. Bytes count
the fitted projection tiles and retained BF16 tensors. Whole-model perplexity,
file size, throughput and peak GPU memory remain unmeasured for this model.

The smaller hybrid beat uniform 2-bit on 16 of 16 new prompts. Its
`in_proj_qkv`, `gate_proj` and `up_proj` used 1024-wide rotations and
`down_proj` used 128. The 147 MB hybrid beat uniform 3-bit on all 16 and
the slightly smaller scalar mix on 11. The previous 3/4-bit mix won all 16
against the forced ternary recipe under the largest limit. Keep scalar
choices available at higher budgets.

### Reproduce the block experiment

From the repository root, use fresh output filenames and the same private
cache for both commands. The first fetches pinned, hashed byte ranges. Later
runs can omit `--fetch`. The replay pins the original study by SHA-256 and
checks every fitted tile identity. Its cache keys include PyTorch 2.15.0 and
Transformers 5.27.1 for these measurements.

```bash
python -m scripts.probe_qwen38_hybrid --fetch \
  --cache ~/.cache/rotquant/qwen38-probe --output hybrid.json
python -m scripts.replay_qwen38_hybrid \
  --cache ~/.cache/rotquant/qwen38-probe --output hybrid-fresh.json
```

## Whole-model planning

```bash
python -m rotquant compress Qwen/Qwen3.8-27B \
  --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
  --plan-only --bits ternary,2,3,4 --ternary-blocks 1024,128 \
  --vocabulary ternary --block-trials 64 --context-length 32768 \
  --target-device cuda --max-vram 14GiB --output runs/qwen38-trit-plan
```

The [metadata plan](../research/results/qwen38_27b_hybrid_plan_2026_12_12.json)
estimates **6.85 GB** of tensors with all 400 eligible projections and both
vocabulary matrices ternary, keeping vision dense. The two vocabulary
matrices account for 556 MB, down from 5.09 GB. The corresponding figure
for a hypothetical text-only model built from the same `text_config` is
**5.93 GB**. These are the lowest size estimates. Higher-precision allocations
increase them. The model class omits the source's multi-token prediction layers.

For the multimodal model, the 32,768-token rotated K4/V4 cache and recurrent
state add an estimated 727 MB. With a 256 MiB workspace allowance the total
is 7.85 GB. The full fitting run needs at least 101.02 GB of disk for source,
initial projection variants and one export, plus caches and temporary space.

## Reuse trained RotQuant ternary weights

For a completed 128-weight-group QAT projection, repack the saved ternary
symbols directly. This preserves its learned FP16 scales, rotation and bias.
It reduces storage from 34 to 28 bytes per complete group and rejects reserved
codes, unsupported group sizes and active training adapters.

```python
from rotquant.trits import TritLinear

# student is a trained rotquant.ternary.TernaryLinear
packed = student.to_quant_linear()
compact = TritLinear.from_quant_linear(packed)
```
