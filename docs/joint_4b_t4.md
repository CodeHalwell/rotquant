# Qwen3.5-4B joint compression on a Colab T4

**The locked seed-zero checkpoint passed the 2.75 GB and <2% perplexity gates.**
Its complete directory contains 2,748,786,607 bytes, with 1,213,393 bytes to
spare. That is 4.84 bits per source parameter including metadata and tokenizer.
[Measurement record](../research/results/qwen35_4b_joint_t4_2026_12_13.json)

| Evaluation | Targets | FP16 PPL | Packed PPL | Change |
|---|---:|---:|---:|---:|
| 24 C4 windows, 512 tokens | 12,264 | 13.8314 | 13.9051 | +0.53% |
| 2 C4 windows, 2,048 tokens | 4,094 | 23.4885 | 23.8017 | +1.33% |
| Combined by target count | 16,358 | 15.7916 | 15.9073 | +0.73% |
| Separate cached continuation | 16 | 6.5241 | 6.4095 | −1.76% |

Combined perplexity exponentiates the token-weighted mean negative log
likelihood. The cached probe overlaps a long window and is excluded from
the combined row. Its measured peak PyTorch GPU allocation was 3,358,967,296
bytes including weights. The 32K projected serving estimate is 4,365,600,256
bytes with the configured workspace.

## Allocation

| Selection trial | Tensor bytes | Selection PPL change |
|---|---:|---:|
| Original GPTQ fits in smaller encodings | 2,613,589,132 | +0.767% |
| Optimised calibration error under cap | 2,728,314,909 | +0.547% |
| Prior plus precision upgrades, selected | 2,727,920,992 | +0.434% |
| Prior with half the upgrade budget | 2,670,692,688 | +0.677% |
| Block proposal including a ternary projection | 2,723,765,240 | +0.692% |
| Alternative budget | 2,701,135,836 | +0.688% |

The winner uses one W3, 107 W4, 88 W5 and four W6 scalar projections.
It keeps 154 prior projections and adds 42 fresh W5 fits and four
learned rate-constrained fits with six-bit indices before coding.
All 200 text projections use paged Huffman encoding. This reduces their
measured tensor cost from 2,011,872,992 to 1,970,636,128 bytes, including
tables and offsets. The 41,236,864-byte saving exceeds the remaining budget
margin. W6 vision reduces the 98 targeted weight matrices from 658,505,728
to 252,264,704 bytes. The W6 tied vocabulary costs 486,710,016 bytes.
Vision biases and non-target tensors are included in the full directory.

## What the optimiser compared

The source was the complete FP16 multimodal checkpoint from
`unsloth/Qwen3.5-4B` revision `3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636`.
Both public shards and the reconstructed 9,078,619,816-byte file passed their
hash checks. Transformers loaded 4,539,265,536 parameters. The optimiser
charged the packed text weights, W6 tied vocabulary, vision tower, dense
state tensors, tokenizer, processor, configuration and manifest against
2,750,000,000 decimal bytes.

The seed-zero C4 split has 128 calibration documents and 16 selection
documents, each 512 tokens long. The optimiser sampled 128 activation rows
per projection. It fitted three alternatives for each of the 200 text
projections and rescored the 200 original W3/W4/W5 GPTQ fits. Four sensitive
sites also received entropy-aware ternary training and rate-constrained GPTQ
at two target rates. Each of these 812 alternatives competed in its original
and paged Huffman representations. The optimiser measured 12 combinations
on decoder block 11 before comparing six complete models.

Only selection perplexity determined the winner. The test documents are
disjoint from the current calibration and selection splits. They are the
same frozen C4 windows as earlier experiments. Each test scores every
next-token target independently within the document. The separate cached
check scores the last 16 tokens of the first long window after a 2,032-token
prompt. The cache was held at FP16. A 32K cache budget is a projection.
The longest measured prompt plus continuation is 2,048 tokens.

## Reproduce

Use a Linux CUDA environment with the [evaluation dependencies](../README.md#install),
a C++17 compiler and matching `nvcc`. Supply the original FP16 Hugging Face
directory, frozen token file and prior scalar checkpoint. The runner pins
their hashes. Use a fresh output directory and a private cache.

```bash
python -m scripts.optimise_joint_4b \
  --model "$FP16_DIR" --data "$FROZEN_DATA" --prior "$PRIOR_DIR" \
  --output "$RUN" --cache "$CACHE_DIR"
```

The T4 run prepared the dense scores, activation samples and 600 first-pass fits
in the same cache while the prior was transferring. A cold run computes these
inside the optimiser. The optimiser report measures the final invocation.
The original checkpoint and earlier results stay untouched.

## Decoder measurements

The T4 path reads aligned words and decodes pairs of scalar symbols with
a shared lookup table. Large scalar layers prefetch the next word. Smaller
ones use a wider thread block. For prefill, a warp stages a tile in shared
memory and writes consecutive weights into a single temporary matrix for
the standard FP16 linear operation. Directly changing the matrix layout
presented to GEMM changed outputs and was dropped. Other GPU architectures
retain the original implementation.

```bash
python -m scripts.bench_entropy_sweep \
  --prior "$PRIOR_DIR" \
  --prior-manifest-sha256 2f8ab4b674e5a30326525b7244715f937262a66e6a80fdbfacecfbe0c3da5623 \
  --tensor model.language_model.layers.0.mlp.gate_proj \
    model.language_model.layers.0.linear_attn.out_proj \
    model.language_model.layers.0.mlp.down_proj \
  --rounds 5 --repeats 8 --output "$RUN/scalar.json"
python -m scripts.bench_entropy_sweep \
  --source "$FP16_DIR/model.safetensors" --kinds trit \
  --tensor model.language_model.layers.0.mlp.gate_proj.weight \
    model.language_model.layers.0.linear_attn.out_proj.weight \
  --rounds 5 --repeats 8 --output "$RUN/trits.json"
```

The projection benchmarks use real weights and seeded Gaussian activations.
Each cell below gives median milliseconds over five interleaved rounds with
eight timed repetitions. The baseline is the original fused Huffman decoder
on the same payload. The fixed-width column measures native packed kernels
on the same quantised values. All selected decoder outputs matched baseline
bits exactly.

| Layer 0 projection | Fit | Tokens | Baseline | Tuned | Speedup | Fixed width |
|---|---|---:|---:|---:|---:|---:|
| `gate_proj` | W4 | 1 | 1.1545 | 0.5273 | 2.19× | 0.3282 |
| `gate_proj` | W4 | 32 | 21.9328 | 1.3353 | 16.43× | 1.0152 |
| `out_proj` | W5 | 1 | 0.3695 | 0.2630 | 1.41× | 0.1457 |
| `out_proj` | W5 | 32 | 2.2630 | 0.6482 | 3.49× | 0.5041 |
| `down_proj` | W5 | 1 | 1.3498 | 0.6409 | 2.11× | 0.3390 |
| `down_proj` | W5 | 32 | 22.6046 | 1.3903 | 16.26× | 1.0056 |
| `gate_proj` | Ternary | 1 | 0.2883 | 0.2339 | 1.23× | 0.1277 |
| `gate_proj` | Ternary | 32 | 3.4520 | 1.0158 | 3.40× | 3.3156 |
| `out_proj` | Ternary | 1 | 0.2240 | 0.2174 | 1.03× | 0.1112 |
| `out_proj` | Ternary | 32 | 1.0532 | 0.3718 | 2.83× | 1.2841 |

The small ternary single-token case uses the baseline kernel in both arms.
Treat its 3% spread as noise. Fixed-width native scalar projections remain
faster in these tests.

## Whole-model comparison

```bash
python -m scripts.bench_joint_checkpoint --model "$RUN/model" \
  --data "$FROZEN_DATA" --output "$RUN/timing.json" --repeats 3 \
  --verify-replay --vision-source "$FP16_DIR/model.safetensors"
```

Each request used the same 128-token C4 prefix and eight teacher-forced
updates with a fresh cache. Timing uses synchronised wall time after an
untimed warm-up per mode. The order rotates over three rounds. Both fused
modes use the same native vocabulary and cache path. Replay preserves
PyTorch linear reductions and is the default for the selected checkpoint.

| Mode | Median prefill tokens/s | Median decode tokens/s |
|---|---:|---:|
| Original entropy decoder, fused | 42.52 | 4.71 |
| Tuned entropy decoder, fused | 405.73 | 8.47 |
| Tuned packed replay | 387.98 | 4.15 |

The tuned fused path improved prefill **9.54×** and decode **1.80×**.
All logits matched the original fused path bit for bit in these requests.
Against replay the two fused paths agreed on every top prediction, with a
maximum absolute logit difference of 0.046875. The perplexity result uses
replay. Timings cover one prompt shape and eight updates per round.

Tuned replay reproduced all 26 held-out per-document mean NLLs exactly. On
the three synthetic vision inputs (ramp, checkerboard and seeded noise)
the merger had 0.99754 mean token cosine similarity and 0.00524 relative
MSE against the FP16 vision tower. This is a numerical check only.
Image understanding accuracy remains unmeasured.

On the final build, 141 focused tests passed on Colab. Local checks passed
213 tests and skipped 15 CUDA-only cases. A separate replay of the optimiser
with the measured calibration and selection scores reproduced all 12 block
comparisons, six allocations and the selected recipe. The archived selection
lock, local checkpoint and benchmark share manifest SHA-256
`5d3fe2789eca5c113f5d00a3b59ea0fa8c5bea33509d772bd57492ba3a348564`.
