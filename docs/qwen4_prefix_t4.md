# Qwen4-35B-A3B on a Colab T4

Eight consecutive MoE branches occupy **2,888,358,185 bytes** including
their manifests, router weights and shared experts. Their source BF16
tensors occupy 12,943,654,912 bytes. The 77.69% saving applies to those
eight branches. We ran decoder blocks 0–7 and measured the incoming
router of block 8. No language model head or text generation was timed.

[Measurements and all timing samples](../research/results/qwen4_35b_a3b_prefix8_t4_2026_12_13.json) ·
[Previous single-layer experiment](qwen4_moe.md) ·
[Pinned Qwen4 weights](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)

## How much routing changed

On 1,024 held-out tokens, after eight compressed blocks the next router
retained **7,690 of 8,192** expert choices. Those choices carried 95.62%
of the original top-eight probability mass. The leading expert stayed
the same on 952 of 1,024 tokens. The entire set of eight stayed the same
on 578 tokens. Set overlap ignores order, while the leading-expert test
requires the first slot to match.

| Incoming router | Prior compressed blocks | Top-eight overlap | Same first expert | Same set of eight | Traffic control overlap |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 100% | 100% | 100% | 100% |
| 1 | 1 | 98.38% | 98.63% | 87.30% | 98.38% |
| 2 | 2 | 97.58% | 97.07% | 80.86% | 97.69% |
| 3 | 3 | 96.35% | 97.56% | 72.46% | 96.29% |
| 4 | 4 | 96.18% | 96.39% | 70.90% | 96.26% |
| 5 | 5 | 95.92% | 95.02% | 69.63% | 95.89% |
| 6 | 6 | 95.04% | 94.63% | 63.48% | 95.00% |
| 7 | 7 | 94.21% | 94.24% | 58.98% | 94.29% |
| 8 | 8 | 93.87% | 92.97% | 56.45% | 93.77% |

The optimiser chose 896 W4 and 1,152 W3 experts. Each routed expert
uses the same precision for both projections. The signed Hadamard
transform operates on 128-wide groups, with 8-bit affine scale storage.
Router weights and the shared path remain at source precision.

For each layer, the optimiser compares W3 and W4 on that layer's
original calibration activations. It upgrades up to half the active
experts, ranked by the reduction in squared output error after routing
weights are applied. Unseen experts stay W3. No test token determines
the ranking. The traffic control instead gives those same W4 slots
to the most frequently selected experts. The two allocations differed
by 90 W4 placements, had identical tensor sizes and differed by 22 bytes
including metadata.

The gain-based allocation retained eight more choices at router 8.
It won on four documents, tied on two and lost on two. The traffic control
kept the leading expert on one more token. The final residual-stream
relative RMSE was 6.15% for the gain rule and 6.19% for traffic, with
mean cosine 0.99807 for the gain rule. These small differences do not
establish a consistent routing advantage. No full-model perplexity or
task accuracy was measured.

## Measurement protocol

* The first eight calibration and eight test documents from the frozen
  C4 input were decoded and re-tokenised using the pinned Qwen4
  compatibility tokenizer. Each 128-token window started with fresh state.
  The 1,024 calibration tokens and 1,024 test tokens are disjoint.
* All eight fits were locked before scoring the test split. The reference
  used original BF16 weights promoted to FP32. All three paths ran the
  same Transformers attention, positional encodings and hyper-connections.
  Each path used its own evolving hidden states and computed its own routes.
  For the separate local MoE error measurement the same original input
  was passed to both branches.
* The source cache read 55.70 GB from the pinned checkpoint, including
  the n-gram table in block 1. Only 30,758 n-gram rows and 1,021 input
  embedding rows were retained for these 16 documents. The compact
  replay cache is specific to these windows. It omits original routed
  weights and supports the gain-based replay. Re-run preparation for a
  full source comparison.
* Local checks reloaded every selected expert, verified both sets of
  payload hashes and independently recomputed route overlap, first choice,
  full sets, retained mass and total variation from the saved IDs and scores.

## Fused CUDA inference

`rotquant.moe_cuda.FusedExperts` uses one device buffer and two descriptors
per expert. Each token sends its eight expert IDs and scores directly to
the GPU kernels. The code rotates the input for each route, decodes W3/W4
codes with their centroids and scales inside the gate/up matrix-vector
product, fuses SiLU with the second rotation, decodes the down projection
and combines the eight outputs in slot order. It never writes a dense
expert matrix. Scratch space is 96 KiB per token, tiled at 256 tokens.
`FusedMoE` also computes the original router and gated shared branch.

| Routed path | 1 token, ms | 16 tokens, ms |
|---|---:|---:|
| Fused W3/W4 | **0.305** | **4.936** |
| Grouped dense FP32 | 1.372 | 5.554 |
| Device-only FP32 gather and batched matmul | 1.511 | 23.825 |
| Portable packed PyTorch | 15.914 | — |

Each cell is the median of eight layer medians. Each layer used two
warmups and 16 synchronised wall-clock measurements per mode and batch,
rotating order. All paths received identical inputs and routing decisions.
The dense controls reconstructed the same quantised weights in FP32
before timing. Grouped dispatch copies IDs to the host. The batched
control gathers weights on the GPU in two-token tiles. These figures
exclude routing, shared MLP, attention and the rest of the language model.

The single-token ratio against grouped FP32 was **4.50×**. At batch 16
the ratio was 1.13× and the fused path won five of eight layers. Against
the portable packed output on the first held-out document per layer,
the worst layer relative RMSE was 4.57 × 10⁻⁷ and the worst token
relative RMSE was 7.13 × 10⁻⁷. These are numerical checks of the kernel.
Quantisation error relative to the original model is measured separately.

In a fresh process the eight compressed branches and their surrounding
blocks ran together. PyTorch allocated 4,353,029,120 bytes for the
resident prefix, including 2,824,921,088 bytes for the routed expert
buffers and descriptors. The timed prompt peaked at 4,443,535,360
allocated bytes. Median time over five warm 128-token forwards was
381.76 ms from input embeddings to the eighth residual output.
All IDs and scores matched the layer-wise run exactly across nine routers.

## Reproduce

Use the existing [frozen C4 inputs](joint_4b_t4.md#reproduce) and the
[pinned metadata audit](qwen4_moe.md#reproduce-on-cpu). The archived
`inputs.zip` contains `data.json` and `qwen/tokenizer.json`. The
`QWEN4_TOKENIZER` file is the pinned `tokenizer-compat/tokenizer.json`.
Use a new directory for R. The T4 used PyTorch 2.14.1+cu130, Transformers
5.27.1 and CUDA 13.0 with nvcc. Set `ROTQUANT_DISABLE_FAST_HADAMARD=1`.
The layer runner uses the native PyTorch attention fallbacks.

```bash
mkdir "$R"
export OMP_NUM_THREADS=2 ROTQUANT_DISABLE_FAST_HADAMARD=1
python -m scripts.prepare_qwen4_prefix --inputs "$INPUTS" \
  --tokenizer "$QWEN4_TOKENIZER" --records "$R/records.json"
python -m scripts.prepare_qwen4_prefix --records "$R/records.json" \
  --audit "$AUDIT" --cache "$R/cache" --layers 8
python -m scripts.optimise_qwen4_prefix --cache "$R/cache" --output "$R/fit"
```

Use the SHA-256 printed by the fitter as `LOCK`. Use the routing SHA-256
in the resulting report as `ROUTES`.

```bash
python -m scripts.evaluate_qwen4_prefix --cache "$R/cache" --model "$R/fit" \
  --lock-sha256 "$LOCK" --output "$R/eval"
python -m scripts.replay_qwen4_prefix --cache "$R/cache" --model "$R/fit" \
  --routing "$R/eval/routing.safetensors" --routing-sha256 "$ROUTES" \
  --lock-sha256 "$LOCK" --output "$R/replay.json"
```

The T4 passed 53 focused tests. The local run passed 49 with three
CUDA-only skips. The T4 suite also exercised a parametrised CUDA
comparison against the official Transformers decoder.
