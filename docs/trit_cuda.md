# Fused CUDA inference for rotated PTQ1_0

The optional [CUDA kernel](../rotquant/trit_kernel.cu) runs a RotQuant v4
`TritLinear` or `TritHead` directly from the packed projection. It decodes
PrismML's 28-byte groups in registers. The input sign flip and normalised
Hadamard transform share the same launch as the matrix product. The kernel
keeps a 1,024-column tile of activations in shared memory and accumulates in
FP32. A thread block handles 32 output rows and one token during decoding,
or up to four tokens during prefill. The steady-state path allocates the
output, any needed contiguous input copy and any dtype cast of the bias.

## Use the kernel

Run on Linux with NVIDIA CUDA, a compatible `nvcc` in `CUDA_HOME/bin`,
`CUDA_PATH/bin` or `PATH`, and a GPU of compute capability 7.5 or newer.
Use FP16 or FP32, power-of-two rotation widths up to 1,024 and at most
262,140 flattened tokens per call. Disable autocast and gradients.

```python
import torch
from rotquant.trit_cuda import fused_trits

# model and inputs already reside on the same CUDA device.
with torch.inference_mode(), fused_trits(strict=True):
    logits = model(**inputs, logits_to_keep=1).logits
```

Ordinary calls use the portable PyTorch implementation. Inside `fused_trits()`
unsupported calls use the same portable path. In strict mode they raise.
Compilation and execution errors always propagate. The first eligible call
builds a private shared object for the current GPU architecture. Later calls
reuse the loaded library in that process. The kernel uses the current PyTorch
stream and requires eager execution outside CUDA graph capture. The training,
dense screening, embedding lookup and llama.cpp paths are separate.

## Validate and measure

```sh
python -m pytest -q tests/test_trit_cuda.py
python -m scripts.benchmark_trit_cuda --output trit-cuda.json
```

The C++ host checks exercise the shared butterfly and packed-lane arithmetic.
Eight CUDA cases cover both dtypes, multi-tile input, tail groups, bias,
non-contiguous inputs, non-default streams and the vocabulary head. On
machines without the required CUDA toolchain those cases are skipped.
The benchmark checks numerical agreement, then records raw CUDA event
times, medians and peak extra Torch allocations for both paths. The
comparison is a synthetic 2,560 by 4,096 projection with 1 and 32 tokens.
The portable path materialises weights per call. Compilation and warm-up
are excluded. These timings cannot establish end-to-end model throughput.

## Recheck the seed-0 T4 histories

The [T4 notebook](../notebooks/qwen35_4b_trit_t4_colab.ipynb) uses the
versioned study's verified uploads, Torch identity checks and persistent logs.
Build a fresh source archive outside the checkout.

```sh
python -m scripts.build_qwen35_trit_t4_notebook \
  --inputs "${INPUTS:?Set INPUTS to the mixed-2750 input directory}" \
  --bundle "$(mktemp -d)/trit-t4-new.zip"
```

The input directory contains `original/config.json`, `t4-diagnostics.json`
and `original/model.safetensors`. Only the verified 88,736-byte metadata
header of the weights enters the ZIP. The builder verifies the archive by
extracting it and checking each SHA-256 digest before publishing it.

On a T4 runtime, run all cells, mount the intended Drive and upload this ZIP.
The default source is the previous read-only teacher. If unavailable the
notebook can rebuild it locally from the [pinned public shards](https://huggingface.co/unsloth/Qwen3.5-4B/tree/3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636)
and checks the final file digest. Use `TEACHER_MODE = "hub"` to bypass a
stalled Drive read. A verified local teacher can be reused across attempts.

Each setup creates a fresh `rotquant/ternary_research_v2/trit-t4/<source>-s0-<uuid>`
directory on Drive. The original FP16 replay checks eight saved histories.
A failure stops execution before the CUDA cases. A skipped CUDA case stops
the benchmark. Look for `complete.json` after a successful run. This is a
bounded FP16 replay and synthetic kernel check. The earlier full-model
native v2 parity study, long-context measurements and training have separate
results.

## T4 results, 12 December 2026

The [seed-0 T4 report](../research/results/qwen35_trit_t4_2026_12_12.json)
records the teacher and diagnostic digests, corrected reference source,
GPU, raw CUDA event samples and allocation counts. The original attempt
failed at the PyTorch backend setter before any decisions. The active
cuBLAS backend rejected disabling split-K. The v7 policy allows split-K,
keeps FP16 reduced-precision reductions disabled, and restores all previous
settings after the reference pass. No logit tolerances changed.

On a Tesla T4 with Torch 2.14.1+cu130, all eight saved cases passed.
All 98 cached and chunked generation decisions matched recomputation
with worst mean absolute logit error 0. All 16 extra continuation checks
passed. In the separate default Transformers audit, 2 of 16 rows exceeded
the logit tolerance (worst MAE 0.005566). The top token and stopping decision
agreed throughout. This run covers FP16 consistency. The full native
quantised model still needs a separate comparison.

All eight CUDA conformance cases ran and passed. The FP16 projection used
rotation width 512, three warm-ups and ten timed samples per implementation.

| Tokens | Portable median | Fused median | Speedup | Fused extra Torch allocation |
|---:|---:|---:|---:|---:|
| 1 | 8.764 ms | 0.251 ms | 34.96× | 8,192 bytes |
| 32 | 7.144 ms | 3.064 ms | 2.33× | 262,144 bytes |

The synthetic projection timing excludes the decoder. See the separate
[real 27B block measurements](streaming.md#t4-block-measurements) and
[32K KV stress test](kv_runtime.md#t4-long-context-replay).

To embed verified source in a fresh notebook and avoid the interactive
Drive mount and source upload, run

```sh
python -m scripts.build_qwen35_trit_t4_notebook --standalone \
  --inputs "$BASE" --bundle "$NEW/trit-t4.zip" --notebook "$NEW/seed0.ipynb"
```

Add `--probes` to include the three 27B block fits and both KV lengths
after the FP16 replay and projection tests. This fetches the pinned 27B
block ranges and reuses them across all three fits.
Here `BASE` is the local mixed-2750 directory. Standalone runs use the
pinned public teacher, a new local result directory and a 28-minute
subprocess budget. Save the downloaded ZIP before releasing the runtime.
