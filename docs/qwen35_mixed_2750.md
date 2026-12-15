# Qwen3.5-4B at 2.75 GB

Seed 0, 12 December 2026. [Measured results, per-document losses, winning recipe and SHA-256 hashes](../research/results/qwen35_mixed_2750_2026_12_12.json).

The best package uses **2,749,695,784 bytes** of serialized weights. It clears
the strict 2% text perplexity limit in both frozen C4 splits. The two long
documents individually increased by 1.51% and 1.80%. The result is limited to
one seed, 24 short documents and two long documents.

| Package | W3 / W4 / W5 projections | Bytes including vision | 512-token PPL | Change | 2,048-token PPL | Change |
|---|---:|---:|---:|---:|---:|---:|
| FP16 reference | — | 9,078,619,816 | 13.8313 | — | 23.4887 | — |
| W4 control, original vision | 0 / 200 / 0 | 2,989,702,112 | 14.0220 | +1.38% | 24.0719 | +2.48% |
| W3/W4, original vision | 98 / 102 / 0 | 2,749,837,216 | 14.2740 | +3.20% | 24.5026 | +4.32% |
| W3/W4, lossless vision | 11 / 189 / 0 | 2,749,699,076 | 14.0531 | +1.60% | 24.1269 | +2.72% |
| W3/W4/W5, lossless vision | 23 / 154 / 23 | 2,749,700,164 | 14.0663 | +1.70% | 24.0492 | +2.39% |
| **W3/W4/W5, rotated W8 vision** | **5 / 145 / 50** | **2,749,695,784** | **13.9873** | **+1.13%** | **23.8776** | **+1.66%** |

## What the size includes

The winning payload contains a 2,406,530,080-byte text GGUF and a
343,165,704-byte vision file. The GGUF includes tokenizer metadata and one
tied W6 vocabulary. External experiment logs, manifests, intermediate
checkpoints and the runtime are excluded. The FP16 size is the original
safetensors file. The GGUF requires the patched RotQuant runtime.

The text runtime only loads the GGUF. For vision use, reconstruct the sidecar
first. This takes the combined weight files to **3,073,591,232 bytes**.
The original FP16 sidecar and the W8 reconstruction have the same size and
different values. W8 stores 98 rotated vision matrices, including the merger,
with FP16 group scales. The relative L2 error after reload is 0.697%. All
199 other tensors are bit-identical. No image task was evaluated.

The lossless alternative reconstructs all 667,061,152 original bytes from
453,600,548 bytes. Each block stores the middle eight bits of each word
directly and compresses the high and low bit planes separately. The original
SHA-256 was recovered. It saves transfer space only.

## How precision was allocated

All 200 quantized backbone projections keep their own stored randomized
Hadamard signs, the original 128-wide rotation, fitted GPTQ codes, codebooks
and grouped scales. The optimizer uses the archived per-projection KL and
reconstruction errors at three relative weights (0.25, 0 and 1). It counts
both packed stream and codebook changes against the W4 export. We evaluated
12 allocations on 16 frozen selection documents. We tried two equal-cost
precision swaps per compressed-vision family, adding six more trials. The
winning trade improved selection perplexity from 13.2422 to 13.2369.

All eight full-attention value projections, six of eight key projections and
17 of 32 MLP down projections received W5. W3 went to the recurrent Z inputs
at layers 13 and 17, the full-attention query at 23, and the joint recurrent
QKV inputs at 26 and 29. The remaining weights outside these 200 projections
follow the W4 control. The exact per-projection donor map is in the results.

The best allocation for each family was fixed before scoring held-out tokens.
The evaluation used the original FP16 checkpoint and dequantized packed
weights in their rotated basis with Torch 2.15.0 and Transformers 5.27.1 on
Apple MPS. Each document starts at position zero. Token-weighted mean negative
log likelihood is exponentiated over 12,264 and 4,094 predicted tokens
respectively. The quality test uses ordinary unpadded causal SDPA, independent
of the bounded cache parity checks and the KV experiment.

The exported GGUF loaded on the patched CPU runtime. A four-token prefill and
one forced continuation agreed with the assembled checkpoint on both top
tokens, with mean absolute logit error 0.00240 and mean KL 0.00000545.
Native CUDA perplexity, vision quality, task accuracy and throughput remain
unmeasured. See [the separate rotated KV replay](kv_runtime.md).

## Reproduce from retained inputs

Use the directory containing the original `ternary_research_v1` and
`qwen35_allocator_v4` runs. The script verifies the four donor manifests
and their file hashes, the frozen data, the sensitivity table and the FP16
checkpoint. It requires a new output directory and pinned llama.cpp source.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --no-sync python -m scripts.run_qwen35_mixed \
  --root "$RETAINED" --output "$NEW_RUN" --device mps \
  --llama-cpp third_party/llama.cpp
```

Use `--source /path/to/model.safetensors` for an identical local FP16 copy.
The runner saves the search plans and selection lock, scores, standard
checkpoints, native exports, two-file payloads and a JSON report. To audit
or restore the W8 vision file in the winning directory, run

```sh
uv run --no-sync python -m scripts.pack_vision_w8 audit \
  "$WINNER/native/auxiliary.safetensors" "$WINNER/payload/vision-w8.safetensors"
uv run --no-sync python -m scripts.pack_vision_w8 unpack \
  "$WINNER/restored.safetensors" "$WINNER/payload/vision-w8.safetensors"
```


## FP16 cached decoding

The [seed-0 replay](../research/results/qwen35_fp16_cache_replay_2026_12_12.json)
uses the same eight prompt IDs and teacher continuations as the T4 run.
Both cached modes agreed exactly with full recomputation on all 98 distinct
decisions on MPS. All 16 additional transitions following the continuations
also matched exactly. The gate still uses the original 0.005 mean absolute
logit error limit. All candidate greedy histories matched the saved teacher
histories and were counted once.

The change applies only to bounded reference checks. The recurrence uses
the same sequential FP32 scan for multi-token and single-token calls. The
query and key L2 norms use fixed-size groups of rows. The GPU reference
also groups RMS norms and independent projections by row count and computes
attention in FP32 with masked scratch padding. Cache updates receive the
real tokens only. Grouped W2A8 uses its own arithmetic and records its
unpadded row counts. Reference files now bind the numerical policy and
the original diagnostic fingerprint. Use a fresh run directory.

An independent check compared the default Transformers cache against the
scoped reference at each prompt end and following one forced token. Both
agreed on top tokens and stop decisions at all 16 positions. The second
position of the stop case exceeded 0.005 with mean absolute error 0.005427.
This comparison measures how much the reference itself changed. It is
recorded separately from cache consistency.

To replay the archived cases with the pinned FP16 directory and diagnostics
file, use

```sh
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --no-sync python -m scripts.replay_qwen35_fp16 \
  --source "$FP16_DIRECTORY" --diagnostics "$T4_DIAGNOSTICS" \
  --device mps --output "$NEW_PARITY_RUN"
```

The historical T4 run remains intact. The [v7 replay on a T4](trit_cuda.md)
passed all 98 decisions and all 16 additional transition checks.
