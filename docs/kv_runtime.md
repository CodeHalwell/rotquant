# Resident rotated KV for Qwen3.5

Use [`packed_qwen_cache`](../rotquant/kv_runtime.py) for one append-only
text-generation request. The caller supplies a loaded Qwen3.5 text or
conditional-generation model in evaluation mode and tokenized inputs on the
model's device. This path applies to full-attention layers. The Qwen4
llama.cpp Metal server uses its own cache. Studio's memory estimate for that
server does not enable rotated KV.

```python
import inspect

from rotquant.kv_cache import KVQuantConfig
from rotquant.kv_runtime import cache_storage_bytes, packed_qwen_cache

model.eval()
config = KVQuantConfig(bits=4, group_size=64, sink_tokens=4, recent_window=32)
argument = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
with packed_qwen_cache(model, config, page_size=256) as cache:
    output = model.generate(**inputs, **{argument: cache}, use_cache=True,
                            do_sample=False, num_beams=1, max_new_tokens=64)
    print(cache_storage_bytes(cache))
```

Keep all calls that use the cache inside the context. The context installs a
temporary attention route on this model's full-attention modules, then restores
their original configurations even on exceptions. Use one request at a time
per model. Discard a failed request's cache.

## Adaptive 2–4-bit cache

Pass `--kv-cache adaptive` to `python -m rotquant compress` for an explicit
three-bit **average** code budget on supported Qwen full-attention layers.
The `auto` mode compares dense, K4/V4 and adaptive where supported. It
screens cache candidates against the same quantised weights with dense KV
using teacher KL and top-1 agreement on positions that see packed tokens.
The smallest passing policy is frozen before independent verification.
Continuation perplexity is diagnostic. The report
records the measured width histogram in `runtime.precision` and estimates
capacity separately at the requested context length.

```python
from rotquant.kv_adaptive import AdaptiveKVConfig
from rotquant.kv_runtime import cache_precision, cache_storage_bytes, packed_qwen_cache

config = AdaptiveKVConfig(**report["cache_plan"]["packed_qwen_cache"])
with packed_qwen_cache(model, config, page_size=256) as cache:
    output = model.generate(**inputs, **{argument: cache}, use_cache=True,
                            do_sample=False, num_beams=1, max_new_tokens=64)
    print(cache_precision(cache))
    print(cache_storage_bytes(cache))
```

For independent experiments, set `AdaptiveKVConfig(target_bits=2.75,
sink_tokens=4, recent_window=32)`. The allowed range is 2 to 4. The budget
applies to packed codes. Storage totals also include full-precision rows,
FP16 scales, two sign vectors, the three Gaussian grids and recurrent state.
The policy uses one shared grid per width within each layer. The number of
elements per token across batch, KV heads and channels must divide into
whole 32-element groups to support every width.

1. Sample up to 32 evenly spaced positions per page, rotate K and V, then
   measure reconstruction error at all three widths. Estimate key damage
   by multiplying squared key error by the row's mean squared value.
2. During Qwen prefill the cache write and attention call share the same
   Q/K/V tensors. The route scores complete pages with up to 16 trailing
   prompt queries from the exact recent window. It weights pages by their
   relative squared attention mass with a 10% uniform component. The
   prefill attention operation itself stays dense. The policy sees no
   continuation queries.
3. Rank upgrades by predicted error saved per bit. Allocate keys and values
   separately across complete pages within each layer. Reserve a separate
   budget for a partial page so extending it cannot exceed the target.
   Its widths are locked on its first write. New pages during decode use
   reconstruction error only. Earlier rows never need repacking.

Calling `RotatedKVLayer.update` directly without `prefill_queries` uses
reconstruction error alone. The same applies when `probe_queries=0` or
`recent_window=0`. Use the model's forward or generation interface inside
`packed_qwen_cache` so that the matching attention call completes each write.

### Adaptive cache measurement on the 4B checkpoint

The [CPU replay](../research/results/qwen35_w8mixed_layer3_adaptive_kv_4100_cpu.json)
uses the first full-attention layer of the same mixed checkpoint as the
32-layer experiment below. Three preceding recurrent layers supplied hidden
states. The allocator sampled the last 16 prefill queries of the 4,096-token
prompt. Four separate continuation queries measured error against dense FP16
attention. Projected error is relative MSE after the gate and output projection.

| Cache | Retained layer KV bytes | Projected error | Decode queries/s |
| --- | ---: | ---: | ---: |
| Dense FP16 | 16,793,600 | Reference | 30.23 |
| K4/V4 | 4,569,724 | 0.0386% | 25.84 |
| Adaptive 3.5 | 4,049,620 | 0.0907% | 5.63 |
| K3/V3 | 3,529,276 | 0.2167% | 10.56 |
| Adaptive 3.0 | 3,529,428 | 0.2294% | 13.65 |
| Adaptive 2.75 | 3,238,612 | 0.5358% | 26.27 |
| K2/V2 | 2,488,860 | 1.6883% | 5.88 |

At a three-bit budget, 256/3,040/768 key positions and 1,024/2,528/512
value positions used 2/3/4 bits, respectively. This saved 22.8% of the layer's
retained KV storage against K4/V4. Uniform K3/V3 yielded lower projected
error at essentially the same size. Each timing covers appends and attention
only, with one warm-up and three timed repetitions in alternating order.
Concurrent workloads affected the timings. The recorded rates do not
establish a speed advantage or measure complete model throughput.

Run the [probe](../scripts/probe_kv_adaptive.py) with local paths as defined
below. Use a fresh output filename. Omit the two input paths to exercise
the synthetic 8,192-token case. `--device mps` or `--device cuda` moves
the attention replay to that device. The real prefix and projections run
on CPU outside the timed region.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python -B -m scripts.probe_kv_adaptive \
  --root "$ROTQUANT_ROOT" --checkpoint "$MIXED_CHECKPOINT" --output adaptive.json
```

## What stays resident

The first prefill uses the original dense attention and its existing causal
mask. As each full-attention layer writes post-RoPE keys and values, the cache
copies the sink and recent rows in their source dtype. It applies independent
randomized block Hadamard rotations to keys and values in the middle, then
stores Gaussian codes in 32-bit words with FP16 RMS scales. Each decode step
packs only the row that leaves the recent window. Extending a partial page
concatenates packed words and scales without requantizing prior rows.

Decode rotates the query into the key basis once. It scans all pages, with
FP32 online softmax and grouped query heads sharing each KV head. It applies
the inverse value rotation once to the weighted result. Reconstructed K/V
temporaries scale with page size. This path preserves dense attention coverage
and retains the native convolution and recurrent tensors in linear-attention
layers. The [quality simulator](../rotquant/eval/kv_cache.py) remains separate
and retains reconstructed dense K/V for its comparisons.

The reference runtime supports SDPA and eager prefill followed by single-token
decode. It rejects beam reordering, cropping, subsequent multi-token writes,
non-Gaussian grids, bias correction and non-FP16 scales. The packed codes for
one token across the batch and KV heads must occupy a whole number of 32-bit
words. It does not implement sparse retrieval, a fused decode kernel, or a
bounded-memory prefill algorithm. Prefill can still dominate peak memory.

## Full 32-layer mixed checkpoint on Apple MPS

The [mixed replay](../scripts/probe_kv_mixed.py) ran the complete Qwen3.5-4B
text decoder on the selected `w8mixed_1_step0` checkpoint. It used five W3,
145 W4 and 50 W5 matrices and the tied W6 vocabulary. It streamed one decoder
layer at a time and reconstructed vocabulary rows in chunks. Each arm ran
its own 4,096-token prefill and four subsequent single-token calls, carrying
independent native recurrent state. The input was the same stitched calibration
sequence as the single-layer probe below.

The [MPS result](../research/results/qwen35_w8mixed_1_step0_kv_4100_mps.json)
records the checkpoint digest, token hash and per-query metrics. Measured
storage after 4,100 tokens included all eight full-attention layers and
24 recurrent layers.

| Retained MPS tensor storage | Dense FP16 KV | Rotated K4/V4 |
|---|---:|---:|
| Full-attention KV including metadata | 134,348,800 B | 36,558,784 B |
| Recurrent and convolution state | 51,904,704 B | 51,904,704 B |
| Total | 186,253,504 B | 88,463,488 B |

Total cache storage fell **52.50%**, saving **93.26 MiB**. Prefill activations
were identical at every layer. The final vocabulary distributions had mean
KL of **0.001142 nats** from dense to packed, and all four top-1 token IDs
matched. These four fixed queries compare cache formats on the same mixed
weights. The run did not measure free generation, test-split quality, peak
memory, throughput or CUDA execution.

The MPS preflight checked all 16 Gaussian centroids, a 4-bit code roundtrip,
and streamed grouped attention against reconstructed dense pages. The maximum
absolute attention difference was 0.0001212. Packed words, scales, rotations,
codebooks and recurrent tensors stayed on MPS. The existing bitstream helpers
perform integer packing and unpacking on CPU, so page scans include transfers.
Storage figures count unique backing tensor bytes and exclude weights,
allocator overhead and temporary workspaces.

Set `ROTQUANT_ROOT` to the local study root and `MIXED_CHECKPOINT` to
the selected checkpoint directory.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python -B -m scripts.probe_kv_mixed \
  --root "$ROTQUANT_ROOT" --checkpoint "$MIXED_CHECKPOINT" --device mps
```

The default expected manifest SHA-256 is the recorded checkpoint's digest.
Reassembling the same recipe assigns a new generation ID. Supply its verified
digest via `--expected-manifest-sha256` for that replay. The original token
digest and matrix allocation are checked independently.

## Single full-attention layer on the W4 checkpoint

The optional [checkpoint probe](../scripts/probe_kv_qwen35.py) reads an
already-local study root containing the verified W4 backbone, W6 tied
vocabulary and frozen calibration windows. It uses two CPU threads. To
reproduce with the original study directory, set `ROTQUANT_ROOT` to its path.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  .venv/bin/python -B -m scripts.probe_kv_runtime --real-root "$ROTQUANT_ROOT"
```

The [measurement file](../research/results/qwen35_w4_v6_kv_layer3_calibration_cpu.json)
records the checkpoint manifest hash, token sequence hash and exact source
rows. The probe concatenated eight frozen 512-token calibration windows, then
took four continuation tokens from a ninth. It ran the three recurrent layers
in 256-token chunks, carrying the native recurrent state across boundaries.
It used the first full-attention layer (index 3) for every comparison.
All formats saw the same post-RoPE queries and keys and the same values.
The reference used those W4 projections with FP16 K/V and native SDPA.

Measured CPU tensor storage after 4,100 tokens was **16,793,600 bytes** for
FP16 K/V. The packed formats used 256-token pages, Gaussian codes, FP16 scales
per 64 elements, four exact sinks and 32 exact recent positions.

| Key / value bits | KV bytes | Dense / packed | Attention relative MSE | Relative MSE after gate and output projection |
|---|---:|---:|---:|---:|
| 8 / 8 | 8,733,180 | 1.92× | 0.00000650 | 0.00000233 |
| 4 / 4 | 4,569,724 | 3.67× | 0.000966 | 0.000333 |
| 4 / 3 | 4,049,592 | 4.15× | 0.002570 | 0.001131 |
| 3 / 4 | 4,049,592 | 4.15× | 0.002982 | 0.000993 |
| 3 / 3 | 3,529,276 | 4.76× | 0.004578 | 0.001683 |

Relative MSE divides summed squared error by the reference's summed squared
values over the four queries. The mixed pair with more key bits had lower
attention error. The pair with more value bits had lower error after the gate
and output projection. These four fixed queries on stitched calibration
windows cannot establish an allocation rule or end-to-end model quality.

The three preceding recurrent layers separately retained 6,488,088 bytes.
Adding this fixed state to both sides gives **2.11×** compression for the
measured four-layer prefix at K4/V4. The remaining 28 layers were outside
this single-layer probe. GPU peak memory was not measured.

## Random-model and synthetic measurements

```sh
OMP_NUM_THREADS=2 .venv/bin/python -B -m scripts.probe_kv_runtime
.venv/bin/python -B -m pytest -q tests/test_kv_runtime.py
```

The [probe](../scripts/probe_kv_runtime.py) ran on CPU with Torch 2.15.0,
Transformers 5.27.1, seed 0, FP16, K4/V4, groups of 64, four sinks, a
32-token recent window and 256-token pages. Both caches are measured by
deduplicating their tensors' underlying storage by device and address. Counts
include retained scales, rotations, codebooks and hybrid state. They exclude
temporary activations, allocator overhead, Python objects and model weights.
The probe holds a separate teacher for comparison. It does not measure process
memory, peak VRAM or throughput. Run with `--device cuda` to measure retained
tensor bytes on a CUDA device.

**Random two-layer Qwen3.5** used one linear and one full-attention layer.
Prefill logits were identical in all three cases. Each prompt was followed by
four fixed continuation tokens. Both caches retained 18,440 bytes of non-KV
state, included in the totals below.

| Prompt | Stored tokens | Dense bytes | Packed bytes | Dense / packed | Mean decode KL |
|---:|---:|---:|---:|---:|---:|
| 256 | 260 | 85,000 | 43,972 | 1.93× | 5.84e-6 |
| 1,024 | 1,028 | 281,608 | 99,268 | 2.84× | 2.64e-6 |
| 4,096 | 4,100 | 1,068,040 | 320,452 | 3.33× | 1.76e-6 |

**One synthetic full-attention layer** used random projections with the
[Qwen3.5-4B dimensions](../research/results/raw/qwen35_fresh_quality_d4292d6fdec6/replicas/b5_v6_s1/checkpoint/config.json)
of 16 query heads, four KV heads and head dimension 256. Relative attention
MSE compares one query against the original dense FP16 projections with FP32
reduction. No pretrained 4B weights were used.

| Stored tokens | Dense bytes | Packed bytes | Dense / packed | Relative attention MSE |
|---:|---:|---:|---:|---:|
| 512 | 2,097,152 | 665,980 | 3.15× | 0.01717 |
| 2,048 | 8,388,608 | 2,337,148 | 3.59× | 0.01924 |
| 8,192 | 33,554,432 | 9,021,820 | 3.72× | 0.01849 |

**Estimate for all eight full-attention layers.** Across these layers,
FP16 K/V needs 32,768 bytes per token. K4/V4 with FP16 group scales needs
8,704 bytes per packed token. Keeping 36 rows in FP16 gives an estimated
272.83 MiB versus 1,024 MiB at 32,768 tokens, excluding the fixed rotation,
codebook and recurrent state. This projects tensor payload only. Full-model
quality and GPU peak memory remain unmeasured.

The historical [cache simulator failure](change_report_2026-09-01.md)
involved shared recurrent state and incorrect ageing of recent rows. The
runtime tests use independent native caches, verify absolute-position tiers
against a dense oracle and check that decode KL decreases from 2 to 4 to 8
bits. Historical cache quality scores were excluded.

## T4 long-context replay

The [GPU measurements](../research/results/qwen35_fp16_kv_t4_2026_12_12.json)
use the original Qwen3.5-4B FP16 teacher. Eight archived prompts form a
207-token sequence repeated to fill the cache. Three real recurrent blocks
feed the first full-attention layer, index 3. Every policy sees identical
post-RoPE projections and the same four additional tokens. This stresses
memory and measures numerical error. Repeated text cannot establish
long-document comprehension or retrieval accuracy.

| Policy | Bytes at 4,096 + 4 | Bytes at 32,768 + 4 | Projected relative MSE at 32K | Decode queries/s at 32K |
|---|---:|---:|---:|---:|
| FP16 | 16,793,600 | 134,234,112 | — | 68.88 |
| K4/V4 | 4,569,848 | 35,764,984 | 0.196% | 10.03 |
| Adaptive 3.5 | 4,049,620 | 31,574,740 | 0.280% | 9.79 |
| K3/V3 | 3,529,336 | 27,384,440 | 0.782% | 7.43 |
| Adaptive 3 | 3,529,428 | 27,384,532 | 0.494% | 9.37 |
| Adaptive 2.75 | 3,238,612 | 25,258,708 | 0.763% | 9.76 |
| K2/V2 | 2,488,888 | 19,003,960 | 4.079% | 10.17 |

At 32K, adaptive 3 used 79.6% less retained cache storage than dense FP16.
It reduced projected MSE by 36.9% versus uniform K3/V3 at 92 additional
bytes. The result differs from the earlier CPU sample on compressed
weights. The portable packed implementation is slower than dense SDPA.
The [CUDA follow-up](packed_inference.md#long-context-attention) measures
fused attention and page replay separately. Timings
include appends and attention only, with one warm-up and two alternating
measurements. All sizes count retained tensors in one attention layer.
Peak process VRAM, model throughput and full-model PPL are separate.

Use a fresh result directory and the frozen inputs used for seed-0 parity.

```bash
python -m scripts.probe_qwen35_kv_cuda --source "$BASE/original" \
  --diagnostics "$BASE/t4-diagnostics.json" --output "$NEW/kv"
```
