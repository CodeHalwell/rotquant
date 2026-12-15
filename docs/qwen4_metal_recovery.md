# Qwen4-35B-A3B compression and Metal inference

14 December 2026 · [Measurement records](../research/results/qwen4_metal_recovery_2026_12_14.json) · [Previous 15 GB and 18 GB exports](qwen4_delta_t4.md)

## Result on unseen documents

The selected hybrid occupies **14,998,010,288 bytes**. It uses Unsloth's UD-IQ1_S backbone, recalibrated Q4_K output scales and a RotQuant mixed-precision n-gram table. It is a different model from the original 14,999,988,281-byte RotQuant export.

The hybrid met the size and quality targets. The entire 95% interval was below +2% and included zero, so this test does not establish a quality improvement.

| Evaluation | Value |
| --- | ---: |
| Original BF16 weights, streamed FP32 forward on a Colab T4 | 16.3167 PPL |
| Selected hybrid on Apple Metal | 16.2570 PPL |
| Paired change in perplexity | -0.366% |
| 95% paired document bootstrap interval | -1.496% to +0.798% |
| Unseen C4 documents | 256 |
| Next-token predictions | 32,512 |

The byte limit is decimal and covers the entire text model, including manifests, tokenizer metadata and all 128 table files. The model directory does not require a copy of the Unsloth GGUFs, a second body cache or any calibration files. RAM, KV cache and execution buffers are outside the file budget.

| Component | Bytes |
| --- | ---: |
| Backbone with fitted output projection | 9,265,292,384 |
| N-gram shards and table manifest | 5,732,717,614 |
| Package manifest | 290 |
| **Total** | **14,998,010,288** |

The two original Unsloth shards total 21,272,334,624 bytes. The hybrid saves 6,274,324,336 bytes (29.50%). Removing the unused 486,792,192 MTP bytes from the stock denominator gives a 27.84% saving.

## How we selected the checkpoint

[Input preparation](../scripts/qwen4_recovery_data.py) fixed the train, development and confirmation records before model selection. We used English C4 shards 00514, 00515 and 00516, respectively. The filter excluded duplicate URLs, prior labels and any shared 13-token span with available earlier windows or other selected rows. Before the new splits there were 506 archived documents with tokens and 32 more labels. For the confirmation split we compared with 602 earlier documents including training and development. The longest shared token span was eight. This establishes separation within the project. Pretraining overlap is unknown.

[Backbone extraction](../scripts/qwen4_hybrid_backbone.py) removed the MTP branch and split 140 packed projection descriptors for the pinned llama.cpp graph. The 1,021 resulting weight tensors were checked against the stock payload. [Table allocation](../scripts/qwen4_recovery_table.py) used the earlier E15 probe and a dynamic programme to minimise sampled squared error under the byte cap. We generated 32 replacement shards from the original weights on the T4. The initial layout had 24 ternary, 100 W2 and four W3 shards. The winning layout has one ternary, 112 W2 and 15 W3 shards.

[Calibration](../scripts/qwen4_recovery_calibrate.py) used only the 64 training windows. One Newton step on next-token cross-entropy gave a logit multiplier of 0.960709165. We scaled both FP16 superblock factors in the Q4_K output projection and measured the resulting GGUF. No sampler temperature adjustment is required.

| Candidate on 32 development documents | GB | PPL | Change vs original |
| --- | ---: | ---: | ---: |
| Original RotQuant with direct Metal experts | 15.000 | 17.1493 | +3.23% |
| UD-IQ1_S + original mixed table | 14.606 | 16.8270 | +1.29% |
| Same hybrid with RMS-based Q/K normalisation | 14.606 | 16.8486 | +1.42% |
| Original table + fitted output head | 14.606 | 16.7853 | +1.04% |
| Upgraded table | 14.998 | 16.7170 | +0.63% |
| **Upgraded table + fitted head** | 14.998 | 16.6774 | +0.39% |
| Upgraded table + fitted head + BF16 frequent rows | 15.000 | 16.7373 | +0.75% |
| Stock Unsloth UD-IQ1_S | 21.272 | 16.6430 | +0.19% |

The stock model is an over-budget comparator. The recurrent normalisation trial and the 7,000-row BF16 supplement both increased development perplexity relative to their parents. We kept the extra BF16 rows out of the selected model. The original RotQuant export was measured on development only in this experiment. Its separate [previous result](qwen4_delta_t4.md) was +5.32% on set B.

[Selection and comparison](../scripts/qwen4_recovery_eval.py) froze the development receipt, model manifest, tokenizer, token map, native scoring bridge and seven libraries. We scored one package on the final split. [The original reference](../scripts/qwen4_recovery_teacher.py) streamed all 40 layers and [the native scorer](../scripts/qwen4_recovery_score.cpp) reset the context for each document. Both used the same 128 IDs and 127 next-token targets per row. We checked exact ordered IDs, score digests, counts, finite FP32 losses and recomputed perplexity before comparing.

The point estimate is `100 × expm1(mean(candidate NLL − original NLL))`. All windows have equal length. We resampled paired documents 2,000 times with seed 17. The strict point threshold and the upper confidence limit are reported separately.

## Throughput on Apple M5 Max with 64 GB

| Server and model | Timed requests | Prefill tokens/s | Decode tokens/s | End-to-end generated tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Original RotQuant 15 GB, CPU | 3 | 20.19 | 2.71 | 1.79 |
| Same weights, separate Metal dispatch | 5 | 161.27 | 10.69 | 8.51 |
| Same weights, direct Metal graph, release build | 10 | 163.42 | 19.33 | 13.46 |
| Selected hybrid, direct GGUF experts and RotQuant table | 50 | 394.21 | 24.31 | 19.79 |
| Stock Unsloth UD-IQ1_S, Homebrew llama.cpp | 15 | 455.64 | 43.06 | 31.98 |

[Benchmark protocol](../scripts/qwen4_server_bench.py) used one slot, a fresh 128-token prompt, 32 generated tokens, greedy sampling, seed 0, EOS ignored and no prompt reuse. Each series discarded a warm-up. Decode is the server's generation rate. End-to-end divides the generated count by request wall time including prefill. Columns are separate medians. Stock used the Homebrew runtime and its original fused projections. The custom runtime is based on llama.cpp commit `17252c769a63c1cb650ce98ae309cf4de0da7778`. These are system-level comparisons on a shared Mac.

The [direct Metal path](../native/qwen4_metal.mm) keeps the six routed expert dispatches in ggml's command encoder, including input packing, rotations, packed projections, SiLU and the weighted sum with rank-nine correction. The scheduler split count fell from 162 to two. The development loss files matched byte for byte across the two Metal paths for the original RotQuant model. All 32 greedy IDs matched its CPU server. The first working graph build measured 23.70 tokens/s. The release build measured 18.43 during simultaneous packaging and 19.47 and 18.65 in two isolated repeats. The table pools those two isolated repeats. Direct graph decode was 7.12 times as fast as the matched CPU control.

The hybrid uses the ordinary Metal GGUF expert path. Its table gather runs on the CPU. The 8, 1, 2 and 4 decode thread trials measured 27.24, 28.74, 31.69 and 30.79 tokens/s respectively. Two threads measured 23.75 on a repeat and 23.20 on a further 30 requests. The table retains all 50 requests with two decode threads, including the tuning trial. All 80 requests across settings produced identical tokens. The Mac was under variable load. A separate 128 + 128 test at the selected setting measured 27.39 decode and 25.29 end-to-end tokens/s over five requests.

## Build and run

Use a fresh build directory. Set `HYBRID` to the complete selected directory. The UI argument uses the project's existing UI build.

```sh
.venv/bin/python -m scripts.build_qwen4_server --metal-experts --output "$BUILD" \
  --ui third_party/llama.cpp/build-rotquant/tools/ui/dist
BIN="$BUILD/build/bin"
clang++ -std=c++17 -O3 -I"$BUILD/src/include" -I"$BUILD/src/ggml/include" \
  scripts/qwen4_recovery_score.cpp -L"$BIN" -Wl,-rpath,"$BIN" \
  -lllama -lggml -lggml-base -o "$BIN/score"
.venv/bin/python -m scripts.qwen4_hybrid serve --model "$HYBRID" \
  --digest 19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb \
  --server "$BIN/llama-server" --alias rotquant-qwen4-35b-a3b-hybrid \
  --port 8098 --decode-threads 2
```

For the original split RotQuant export, add `--metal-graph` to the [existing launcher](qwen4_delta_t4.md#local-llamacpp-serving) with the new server binary and a free port. It still requires its additional 5.71 GB derived GGUF. `--metal-experts` selects the earlier synchronised version. The CPU path remains available.

The measured build reused existing CMake objects and recompiled the affected units. A fresh extraction and patch application matched all 864 checked files. The focused suite passed 112 tests, including CPU and Metal kernel checks against real layer data, hybrid integrity, calibration, selection and failure cases. Ruff checked 25 files. Local serving passed health, model identity, greedy completion and OpenAI-compatible chat checks.
