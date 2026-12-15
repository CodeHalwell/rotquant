# Qwen half-precision baselines on one Colab T4

14 December 2026 · Batch one · Text generation · [All measurements](../research/results/qwen_half_speed_t4_2026_12_14.json)

**The fastest compressed T4 run reached 5.74 tokens/s.** Its FP16 dense layers and CUDA graphs improved decode by 18.4% over the 4.85 tokens/s control. Keep the FP16 option experimental pending a held-out quality check.

## How much time goes on loading weights?

On the original Qwen4-35B-A3B, each token selected **2.013 GB** of expert weights across 40 layers. All 40 banks were mapped from local storage on the host. The model took 257.13 seconds for 32 cached updates. Replaying each update with its selected weights already on the GPU took 5.54 seconds in total. The difference accounts for 97.85% of elapsed decode time in this setup. It includes storage reads, CPU gathering, transfers and warmer n-gram lookups. The measurement cannot separate those costs.

Each replay starts with a fresh copy of the same pre-step cache and recomputes routing. We verified all **10,240** route IDs in order and all 32 output distributions bit for bit. The replay relies on expert selection from the preceding real step. **5.78 tokens/s is diagnostic only.** It cannot generate independently or predict performance on a larger GPU.

## Measured speeds

All rates are tokens per second. The original checkpoints supply BF16 weights. FP16 converts the dense computation and active expert matrices for the T4. All 174 files in the [routing-aware export](qwen4_routing_l4.md), totalling 17,999,759,952 bytes, matched the original SHA-256 checksums. Its packed experts, router and rank-nine correction keep their existing FP32 computation.

| Model and execution path | Resident expert banks | Prefill | Decode |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B FP16, standard recurrence | Dense | 1,005.66 | 15.40 |
| Qwen3.5-4B FP16, Triton recurrence | Dense | 993.27 | 18.08 |
| Qwen4 original FP16, all expert banks on host | 0/40 | 0.75 | 0.124 |
| Qwen4 18 GB, FP32 dense layers | 10/40 | 46.74 | 4.85 |
| Qwen4 18 GB, FP16 dense layers | 27/40 | 71.48 | 5.24 |
| Qwen4 18 GB, FP32 dense layers, W6 output and graphs | 16/40 | 51.93 | 5.15 |
| Qwen4 18 GB, FP16 dense layers and CUDA graphs | 27/40 | 72.17 | 5.74 |
| Qwen4 18 GB, FP32 dense layers on previous L4 | 40/40 | 226.67 | 6.95 |

The L4 row comes from the earlier run. The compressed T4 control and L4 generated the same 32 tokens. The two placements differ, so that comparison alone cannot isolate GPU hardware speed. All Qwen4 trials use a host n-gram table with a bounded GPU row cache. The 4B dense control fits entirely in GPU memory and uses a different architecture.

## What changed

* **Dense 4B** — One weight load, four batches in standard, Triton, Triton, standard order. The median of six timed requests per implementation improved by 17.4% for decode. All 12 generated sequences matched. The 6,144 targeted calls, including warmups, used the fused path. This only changes single-token recurrence. The earlier stand-alone Triton run overlapped source preparation. Both initial trials are excluded.
* **Original Qwen4** — The optional Triton recurrence changed the ordered expert choices in 26 of 32 diagnostic steps. The replay discarded those timings. There is no valid aggregate speed for that variant.
* **Compressed Qwen4** — FP16 dense layers reduced host expert memory from 7.87 to 3.36 GB, improved prefill by 52.9% and decode by 8.1%. All 32 generated tokens matched the compressed control. On the eight cached checks, argmax agreement with the corresponding full forward was 8/8 for both. Relative logit RMSE rose from 0.00000116 to 0.0397. This is a within-mode cache comparison. Perplexity and task quality were not remeasured.
* **W6 output with CUDA graphs** — Reading the packed vocabulary projection directly and capturing the 16 resident branches allowed six additional expert banks on the GPU. Across warmup and timing, 2,048 replays ran with zero fallbacks. Generated IDs matched the control and all eight cache argmax checks passed. Relative logit RMSE was 0.00000090. These timings combine changes in memory placement, vocabulary projection and launch count.
* **FP16 dense layers with CUDA graphs** — Capturing the same 27 resident branches raised decode from 5.24 to 5.74 tokens/s (+9.5%). All 3,456 graph replays succeeded with zero fallbacks. The three timed rounds reached 5.29, 5.84 and 5.74 tokens/s. The generated IDs and cache metrics matched the FP16 run without graphs. Against the compressed FP32 control, the combined change improved decode by 18.4% and prefill by 54.4%.

## Where the compressed control spends time

A separate four-token diagnostic pass measured 206.3 ms/token uninstrumented and 233.6 ms/token with CUDA event hooks. The expert branches including routing and the shared expert accounted for 45.0% of the latter, recurrent attention 19.3%, dense attention 16.6%, hyper-connections 13.1% and the output head 3.4%. These fractions include host dispatch stalls. The Kineto trace measured 23,206 kernel launches for four tokens, 83.5 ms/token of GPU activity and 177.1 ms/token of gaps across its longer instrumented timeline. Gaps can include synchronisation, host work and profiler overhead.

The next hardware comparison needs the same FP16 and compressed Qwen4 workloads with every expert bank on the GPU. Colab returned HTTP 503 for G4, H100, A100 and L4 allocations during this run. On a T4, first reduce transfers and launch count in the routed branches. Keep the full-precision routing and cache checks when comparing variants.

## Reproduction

The run used PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 5.27.1 and the same 128 IDs from calibration row 15. Each decode step includes greedy selection and a full one-token forward. Timers synchronise CUDA at both ends. All trials ignore EOS. The resident 4B and compressed Qwen4 runs use one warmup per batch and three measured requests, each with a fresh cache. The original offload diagnostic uses one complete prefill and 32 separately synchronised real steps with replay and cache copies outside their clocks. Its reported decode rate is 32 divided by summed real step time. Source loading, downloads and verification are excluded. The offloaded run includes cold storage access, lookup misses and any first-use overhead within the forward pass.

The focused checks passed 53 tests on T4 with two native BF16 tests skipped. Locally, 40 passed with 15 CUDA tests skipped. Ruff and the complexity checks passed.

Use the pinned snapshot from [the 4B driver](../scripts/qwen35_half_speed.py), the Qwen4 source cache from [source preparation](../scripts/prepare_qwen4_full.py), the corresponding records JSON and the corrected model directory. Use a fresh output directory for every run.

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 ROTQUANT_DISABLE_FAST_HADAMARD=1 HF_HUB_OFFLINE=1
mkdir "$OUT"
python -m scripts.qwen35_half_speed --model "$Q35" --records "$RECORDS" --dtype fp16 --paired --output "$OUT/paired.json"
python -m scripts.qwen4_speed --records "$RECORDS" --cache "$CACHE" --resident 0 --dtype fp16 --replay --fast-recurrent --output "$OUT/original.json"
python -m scripts.qwen4_speed --records "$RECORDS" --model "$MODEL" --dtype fp32 --output "$OUT/control.json" --profile "$OUT/control.profile.json"
python -m scripts.qwen4_speed --records "$RECORDS" --model "$MODEL" --dtype fp16 --output "$OUT/mixed.json"
python -m scripts.qwen4_speed --records "$RECORDS" --model "$MODEL" --dtype fp32 --head w6 --graphs --output "$OUT/head.json"
python -m scripts.qwen4_speed --records "$RECORDS" --model "$MODEL" --dtype fp16 --graphs --output "$OUT/combo.json"
```
