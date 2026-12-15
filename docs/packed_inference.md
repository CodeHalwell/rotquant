# Packed inference on NVIDIA GPUs

Use [`packed_inference`](../rotquant/inference.py) for one generation request
with a RotQuant Transformers checkpoint. This example takes a packed
Qwen3.5 model and a tokenized batch on the same GPU. Start Python with
`ROTQUANT_DISABLE_FAST_HADAMARD=1` to use the same rotation arithmetic
as the comparison on T4.

```python
import torch
from rotquant import load_packed_model, packed_inference
from rotquant.kv_adaptive import AdaptiveKVConfig

torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
model = load_packed_model(checkpoint, device="cuda", dtype=torch.float16).eval()
cache = AdaptiveKVConfig(target_bits=3, group_size=64, sink_tokens=4, recent_window=32)
with packed_inference(model, backend="cuda", kv_config=cache, strict=True, replay=True) as run:
    ids = model.generate(
        **inputs, **run.model_kwargs(model), use_cache=True,
        do_sample=False, num_beams=1, max_new_tokens=32,
    )
    print(run.scalar, run.kv)
```

The context enables inference mode. Keep autocast off. Pass the cache
explicitly and avoid concurrent forwards on this model. Omit `kv_config`
to keep the model's default cache. Set `attention=False` to use portable
rotated attention or `scalar=False` to use portable projections.
Unsupported calls fall back to PyTorch by default. With `strict=True`
they raise. Build and launch errors always propagate. Check the counters
for actual kernel use. Scalar counts cover linear projections and output
heads. KV counts cover single-token attention calls.

## Two CUDA execution paths

For models reporting `model.dtype == torch.float16`, the public
`packed_inference` context defaults to replay on native CUDA when scalar
projections are enabled. The benchmark CLI requires an explicit
`--replay`. The experimental fused path (`replay=False`) reads packed
weights directly in the matrix multiplication.
Single tokens use a warp reduction. FP16 batches of 16 or more tokens use
Tensor Cores. These reductions can round differently from the original
PyTorch operation. The dispatch option `strict=True` rejects unsupported
calls. The benchmark checks numerical parity separately.

With `replay=True`, CUDA reconstructs one FP16 weight matrix or vocabulary
chunk at a time, including the required rotation. PyTorch performs the
original linear operation with that tensor. CUDA also rotates queries,
packs new KV rows and reconstructs one FP32 key/value page at a time for
the original PyTorch attention reductions. Both paths retain the packed
weights and cache between steps. Neither retains a dense model or assembles
a dense KV history.

## Backend coverage

| Backend | Linux requirements | Execution |
|---|---|---|
| `auto` or `cuda` | NVIDIA SM75+ and compatible `nvcc` | Native scalar, [PTQ1_0](trit_cuda.md) and KV kernels. Includes T4. |
| `triton` | NVIDIA SM75+ with Triton | Scalar decode, tiled FP16 prefill and packed KV attention. Ternary projections and KV writes use the portable implementation. |

- **Scalar projections** accept FP16 or FP32 inputs, signed 128-wide
  Hadamard rotations, 2/3/4/5/6/8-bit scalar indices and 128-value groups.
  Scales use FP16 or affine 8-bit storage. Packed vocabulary chunks share
  one codebook and use FP16 scales. Both rotated and dense-equivalent head
  modes are supported. Dense fallback, activation quantisation, scale
  training, residuals, sketches and LoRA bypass the fused scalar path.
- **[Rotated KV](kv_runtime.md)** uses the model's normal prefill attention
  and recurrent layers. Decode reads packed pages and exact sink/recent
  rows. Supported dimensions are 64, 128 and 256 with aligned groups of
  32, 64 or 128, pages up to 256 tokens and 2–4-bit Gaussian K/V codes.
  Use one prefill followed by one token per step. Dynamic page descriptors
  require eager execution outside CUDA graph capture.

## Reproduce the benchmarks

Run from the checkout in the evaluation environment. Set `BASE` to the
[seed-0 mixed-2750 directory](qwen35_mixed_2750.md). Use fresh output paths.

```bash
NEW=$(mktemp -d)
export ROTQUANT_DISABLE_FAST_HADAMARD=1
python -m scripts.benchmark_packed_inference \
  --checkpoint "$BASE/w8mixed_1_step0/checkpoint" \
  --diagnostics "$BASE/t4-diagnostics.json" --backend cuda \
  --replay --prompt 128 --decode 4 --repeats 3 --output "$NEW/inference"
python -m scripts.benchmark_packed_kv --source "$BASE/original" \
  --diagnostics "$BASE/t4-diagnostics.json" --backend cuda --output "$NEW/kv"
```

The [full decoder benchmark](../scripts/benchmark_packed_inference.py)
compares portable, accelerated projections alone and both kernels on
identical greedy continuations. Omit `--replay` and use a separate output
directory to test the experimental fused path. Each run warms every path,
alternates timing order and checks full-vocabulary logits, dispatch counts
and greedy generation. The timed request includes prefill and four
single-token forwards, yielding five logit vectors. The separate
`generate` check requires all four generated IDs to match.
Inspect `summary.json` for parity, median-based throughput and peak Torch
allocation. The separate projection profile uses CUDA events outside
timed requests. The [KV probe](../scripts/benchmark_packed_kv.py) times
cache appends and attention for one FP16 teacher layer at 4K and 32K.
Its queries per second measure a single layer.

For Colab, build a self-contained notebook and run all cells on a T4.

```bash
python -m scripts.build_packed_inference_notebook --inputs "$BASE" --output "$NEW/t4"
```

`RotQuant-Inference-T4.ipynb` rebuilds the pinned teacher and uses a fresh
RMS fit with the archived bit allocation. This is the CLI's
`--source "$BASE/original"` alternative to loading the retained GPTQ
checkpoint. The fresh vocabulary uses 4,096 rows per chunk. The retained
GPTQ vocabulary uses 1,024. Check `result.json` in
the downloaded ZIP before interpreting timings.

## T4 measurements

The [seed-0 results](../research/results/qwen35_inference_t4_2026_12_12.json)
include the failed first build, two diagnostic runs and a separate
replay run. Tests used PyTorch 2.14.1+cu130, CUDA compiler 13.0.88 and
Transformers 5.27.1. The portable reference used the PyTorch Hadamard
transform. All runs used the same recurrent PyTorch implementation.

### Full Qwen3.5-4B text decoder

The model used five W3, 145 W4 and 50 W5 projections with a shared
dense-equivalent W6 vocabulary. A 128-token prompt and four forced
continuations exercised 1,000 linears, five output heads and 32 cached
attention operations per sample. The cache kept four sink tokens and
32 recent tokens in FP16. The short prompt fits in a single packed
page per layer. The longer layer tests exercise adaptive page choices.

The three timed runs alternate implementation order. Throughput uses
the median wall time, excluding model loading, compilation and profiling.
The four generated IDs must match the portable trajectory. For each of
the five full-vocabulary comparisons the limits are 0.005 mean absolute
error, 0.125 maximum absolute error and 0.0001 mean KL, with at least
0.99 argmax-set agreement.

| T4 implementation | Prefill tokens/s | Decode tokens/s | Prefill + 4 steps | Peak Torch allocation |
|---|---:|---:|---:|---:|
| Portable packed PyTorch | 67.71 | 0.565 | 8,969.81 ms | 2,922 MB |
| CUDA projection replay | 452.22 | 4.72 | 1,130.24 ms | 2,534 MB |
| CUDA projection and KV replay | 499.99 | 6.32 | 880.38 ms | 2,534 MB |

Together the kernels increased decode throughput **11.20×** and reduced
elapsed time by **90.2%** against the same portable packed model. Enabling
KV replay on top of projection replay raised decode throughput by 34%.
The maximum absolute logit difference was zero across the five positions
in each repeat. The four generated token IDs matched exactly.
These are short batch-one measurements. The peak is PyTorch allocation
during the timed request, excluding model setup and compiler memory.
The benchmark does not measure perplexity, sustained generation, GGUF
speed or the runtime of the archived GPTQ checkpoint.

**Rejected configurations.** Fused projections and fused attention
reached 8.22 tokens/s, with mean absolute error as high as 0.03927.
Replaying only the projections reached 6.63 tokens/s with fused attention,
but the last position reached 0.005697. Both generated the same four
tokens as the reference. Neither passed logit parity. Pairing replay
projections with portable attention gave zero error in the same run.

### Long-context attention

These are layer-3 measurements on the FP16 teacher. Each case uses the
same 207 cyclic prompt tokens, four forced queries, 256-token pages and
key rotation seed 6. Timings include cache appends and attention. The
dense reference repeats the grouped K/V heads explicitly before SDPA.
Storage counts retained cache tensors on that layer. The repeated text
does not measure long-document comprehension.

| Implementation | Queries/s at 4K | Queries/s at 32K | Retained bytes at 32K + 4 | Projected relative MSE at 32K |
|---|---:|---:|---:|---:|
| Dense FP16 | 437.53 | 63.26 | 134,234,112 | Reference |
| Portable adaptive 3-bit | 35.25 | 8.54 | 27,384,532 | 0.494% |
| CUDA replay | 87.22 | 16.33 | 27,384,532 | 0.494% |
| Experimental fused attention | 298.93 | 119.80 | 27,384,532 | 0.494% |

All packed paths saved **79.6%** of retained cache storage at 32K.
Replay matched portable attention exactly at both lengths. The fused
kernel reached 14.03× portable throughput at 32K, with a maximum
absolute output difference of 0.0004883. That passed the layer check
but did not establish full-model parity. Initial 32K cache writes took
1.015 seconds with portable packing, 0.661 with replay and 0.586 with the
fused path. The earlier [layer study](kv_runtime.md#t4-long-context-replay)
also compares multiple precision budgets.

## Conformance

```bash
python -m pytest -q tests/test_packed_inference.py tests/test_scalar_cuda.py \
  tests/test_kv_cuda.py tests/test_triton_inference.py
TRITON_INTERPRET=1 python -m pytest -q tests/test_triton_inference.py
```

The T4 passed 18 native scalar tests and nine native KV tests. Another
ten kernel cases passed on that T4 with Triton 3.8.0 after lowering the
device check from SM80 to SM75. They covered decode, prefill, vocabulary
and paged attention. The throughput tables above use native CUDA.
To time Triton use `--backend triton` without `--replay` on SM75 or newer.

The same ten interpreter cases passed with Triton 3.9.0 and Torch
2.15.0+cpu. Offline compilation produced SM80 binaries for 21 kernel
configurations. Inspect skipped tests on the target device for live
coverage.
