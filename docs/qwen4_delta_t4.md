# Qwen4-35B-A3B on a Colab T4 with fused recurrent attention

14 December 2026 · [Interactive comparison](../research/results/qwen4_delta_t4_2026_12_14.html) · [Timings, traces and losses](../research/results/qwen4_delta_t4_2026_12_14.json)

**Keep the 18 GB checkpoint for quality.** Its best repeated mode reached 20.30 decode tokens/s. The 15 GB model reached 20.09 tokens/s and fit all expert banks on the GPU. It gave up 2.81% perplexity relative to the 18 GB model on the same documents. Neither model has a confirmed sub-2% upper bound against the original.

## Unseen documents

| Checkpoint and set | Documents | Original PPL | Compressed PPL | Change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 18 GB · A, primary | 128 | 17.0736 | 17.2406 | +0.98% | −0.28% to +2.20% |
| 15 GB · B, primary | 128 | 14.6342 | 15.4124 | +5.32% | +3.42% to +7.37% |
| 18 GB · B, matched control | 128 | 14.6342 | 14.9916 | +2.44% | +1.00% to +4.06% |
| 18 GB · A and B, descriptive | 256 | 15.8069 | 16.0768 | +1.71% | +0.69% to +2.74% |

A and B have different source perplexities. The matched control on B compares the two models on identical token sequences. **The smaller model was worse on 88 of 128 documents.** Its overall increase relative to 18 GB was 2.81% (95% paired interval +1.53% to +4.11%). The median per-document increase was 2.78%. This loss extends beyond a few outliers.

The 18 GB model cleared the 2% target on the first point estimate. Its interval crossed the limit, and the second set missed on the point estimate. Both original comparisons were frozen before running the secondary 18 GB control on B. The 256-document result includes that follow-up and is descriptive. No scored windows were dropped or used for fitting. These windows now belong in regression testing.

[Set A](../scripts/qwen4_unseen.py) and [set B](../scripts/qwen4_unseen15.py) use separate English C4 train shards 00512 and 00513, with the first 128 tokens of each retained document. The selection procedure screened the prior compression and evaluation archive, rejected repeated URLs and shared 13-token spans, and checked B against A. The longest observed shared span was eight tokens. Unseen refers to this project’s calibration and selection data. Pretraining exposure is unknown.

[Quality scoring](../scripts/qwen4_speed_holdout.py) used original BF16 weights streamed in FP32 and the compressed model in eager FP16, with 127 teacher-forced next-token targets per document. It computes 100 × (exp(mean paired NLL difference) − 1) over all targets. Each primary comparison has 16,256 targets. Intervals use 2,000 paired document resamples with seed 17. The speed kernels run during cached generation and receive independent parity checks. The perplexity numbers do not measure the Mac server or the fused decode kernel in isolation.

## Warm T4 throughput

| Checkpoint | Mode | MiB per host bank | Requests | Prefill tok/s | Decode tok/s | Min–max | Peak allocated GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 GB | `baseline` | 82 | 3 | 85.34 | **15.25** | 15.24–15.27 | 13.964 |
| 18 GB | `recent_joint` | 82 | 6 | 81.11 | **20.09** | 19.42–20.61 | 14.065 |
| 18 GB | `direct8` | 82 | 6 | 80.47 | **20.25** | 18.90–20.92 | 14.065 |
| 18 GB | `direct16` | 82 | 6 | 79.20 | **20.13** | 18.80–20.30 | 14.065 |
| 18 GB | `baseline` | 78 | 3 | 86.82 | **15.24** | 15.16–15.28 | 13.964 |
| 18 GB | `direct8` | 78 | 6 | 81.85 | **20.30** | 19.43–21.09 | 14.010 |
| 18 GB | `hyper8` | 78 | 6 | 81.76 | **20.21** | 19.93–20.92 | 14.095 |
| 18 GB | `hyper16` | 78 | 6 | 81.05 | **20.28** | 19.49–20.38 | 14.095 |
| 15 GB | `baseline` | — | 6 | 93.92 | **18.45** | 17.47–18.82 | 13.494 |
| 15 GB | `joint` | — | 6 | 92.48 | **19.62** | 18.56–20.04 | 13.494 |
| 15 GB | `direct` | — | 6 | 91.35 | **20.09** | 19.00–20.33 | 13.494 |

For the 18 GB model, use **`direct8` with 78 MiB per host bank**. It reached 20.30 tokens/s, 34.6% above the previous 15.08 measurement, and used 14.010 GB of peak PyTorch allocations. Five of six individual requests exceeded 20 tokens/s. The slowest was 19.43. The 82 MiB configuration was within 0.05 tokens/s and used more memory. The 78 MiB run finished without the earlier allocator warning.

Capturing the ten indexed hyper-connections reduced CPU launch API calls from 605 to 385 per token in separate four-step traces. It used another 85 MB of PyTorch allocations on the 18 GB model. Neither graph variant improved on the 78 MiB direct-state median, and their timing ranges overlap. The extra capture remains opt-in.

The 15 GB model reached 20.09 tok/s across six direct-state requests. The separate convolution and recurrence kernels reached 20.14 in a shorter three-request screen. An additional 15 GB indexed-graph run had started loading when the Colab connection failed. The session was absent from the live session list on reconnect. No results from that extra run are included.

## What changed in the T4 runtime

The previous [GPU expert selection experiment](qwen4_decoder_graphs_t4.md) measured 15.08 tokens/s. Repeating its `mapped_combined` path at the start of the 82 MiB sweep gave 15.25. All 40 layers and the model’s own top-eight routing are active. The 18 GB model places the first 27 expert banks on the GPU. The remaining 13 use mapped host memory with GPU-side selection.

1. **One CUDA update per recurrent layer.** [The joint kernel](../scripts/qwen4_speed_joint.py) performs the four-tap causal convolution, SiLU, Q/K normalisation, decay, recurrent matrix update and output in one grid. Blocks own disjoint value columns. They read the same old convolution history and write a separate next history. FP16 rounding, a lookup for SiLU and the FP32 reduction order preserve the eager reference. The profiler counted 120 joint calls in four steps across 30 recurrent layers.
2. **One copy of the active state.** During graph replay the kernel reads the address of the current request’s 32 × 128 × 128 FP32 recurrent matrix. This avoids copying 2 MiB into and out of the shadow state per recurrent layer per token, or 120 MiB of logical copies per token. The convolution and length states still use graph buffers.
3. **Spend memory on the experts used by this prompt.** [The embedding adapter](../scripts/qwen4_speed_embedding.py) moves the untied input vocabulary to registered host memory after verifying every one of its 248,320 BF16 rows through the CUDA mapping. The output head stays on the GPU. [The staging kernel](../scripts/qwen4_speed_stage.py) keeps frequently selected experts using this request’s prefill and retains recent misses in a bounded FIFO. Prefill clears the old slots. No future routes are supplied.
4. **Capture the fixed part of indexed attention.** The `hyper` modes add ten graph captures for the input hyper-connections. KV append, mask construction, attention over the growing history and the n-gram lookup stay outside those graphs. The replay consumes the outputs on the caller’s stream.

At 82 MiB per host bank, `direct8` served 2,895 out of 3,328 selected expert slots from device memory on the last request. Staging read 452.64 MB of expert weights from host memory across 32 steps, or 14.15 MB per token. The prompt cache used 1,117,782,016 bytes in total. It displaced the input embedding and used some remaining headroom. A logged CUDA allocator retry occurred on restoring the embedding after the timed run. The process exited successfully and the completed receipt verified. The later code returns unused allocator blocks before restoration.

### Timing method and controls

Colab Tesla T4, PyTorch 2.14.1+cu130, Transformers 5.27.1, FP16 dense operations and FP32 expert arithmetic. Batch one, one fixed 128-token calibration prompt and 32 greedy updates per request. Each measurement includes argmax and a forward pass for every step including the last, ignoring EOS. Every request starts a new KV cache. The bounded n-gram row cache persists. Compilation, graph capture, profiling, loading and the first warmup per mode occurrence are outside the timed samples. Timings use synchronised wall time.

The initial 18 GB sweep at 72 MiB per offloaded bank used three timed requests per mode. The baseline was 15.28 tok/s, convolution alone 15.10, the recurrent update alone 15.45, both separate 15.81, the joint kernel 15.89, prompt retention alone 17.43, joint with retention 18.85 and joint with 16 recent slots 19.69. **Fusing the recurrent work alone did not deliver the full gain.** Reusing selected weights accounted for most of it. The larger cache and direct state access were tested next.

The follow-up sweeps reversed the order of the repeated modes. Each six-request figure is the median of the six individual rates. Ranges show all requests. For example, 18 GB `direct8` at 82 MiB had a median of 20.25, a range of 18.90–20.92 and 80.47 prefill tokens/s. Single-prompt warm throughput can change with expert reuse, prompt length and hardware. Allocations here are peak PyTorch bytes during the measured requests. They exclude the host buffers, driver and CUDA context.

Each measured mode also ran against its own eager FP16 model on 128- and 17-token prompts. The checks compare 46,400 prefill router IDs and scores, bit patterns of logits, state hashes of the 102 cache tensors, and greedy continuations. The initial sweep checked eight updates, the 82 MiB sweep twelve, and the 78 MiB and 15 GB sweeps sixteen. Timed requests check all 32 generated IDs. The 18 GB sequence also matched the previous eager run. The graphs were tested with interleaved request histories on a single stream.

## The 15 GB export

| Included text-model files | 18 GB bytes | 15 GB bytes |
| --- | ---: | ---: |
| 40 MoE layers including routers and shared experts | 10,917,380,768 | 8,397,619,872 |
| 128 compressed n-gram shards and metadata | 5,005,201,151 | 4,525,190,392 |
| W6 dense body and vocabulary | 2,062,201,276 | 2,062,201,276 |
| Rank-nine correction | 1,659,048 | 1,659,048 |
| Tokenizer | 13,305,274 | 13,305,274 |
| Model manifest | 12,435 | 12,419 |
| **Total** | **17,999,759,952** | **14,999,988,281** |

Both totals cover 174 files including all 10,240 experts. They exclude the separate MTP layer, calibration traces, runtime caches and binaries. The smaller checkpoint is 11,719 bytes under the decimal cap. All 40 smaller expert banks fit on the T4 for timed decode with the input embedding and n-gram table on the host. Its independent quality run used 35 resident banks and five staged banks.

[The allocation](../scripts/qwen4_fifteen.py) starts from earlier eight-window projection errors. It adjusts squared routing mass using the 20 training windows, regularises with 16 typical calls, bounds the ratio to 0.5–2.0 and mixes in a 42% prior. It uses the next router’s estimated sensitivity and reserves all fixed costs before selecting projection widths. The T4 training traces were regenerated and locked separately from the earlier L4 traces. The teacher-guided fit reduced aggregate training squared error by 6.78%. That gain did not establish held-out quality.

The smaller model uses ternary codes in 19,711 of 30,720 routed projections, versus one in the previous model. Its [n-gram table](../scripts/qwen4_fifteen_table.py) uses 122 ternary and six two-bit shards, versus 58 and 70. The 3.00 GB reduction splits into about 2.52 GB from the layer files and 0.48 GB from the table. The matched comparison measures their combined effect. It cannot attribute the quality loss to either one alone.

## Reproduce the speed runs

Use the pinned text export directories and the existing calibration `records.json` with prompt ID SHA-256 `80b502aa301ab81cf3cc9424a7dab05f20458d74b47ed4e11a0100789f2dfb46`. Choose fresh output directories. The CLI refuses to replace one. Use NVIDIA CUDA, nvcc and Triton.

```sh
export ROTQUANT_DISABLE_FAST_HADAMARD=1
python -m scripts.qwen4_speed_decode --model "$M18" --records "$RECORDS" \
  --output "$NEW/speed2" --resident 27 --cache-mib 82 --check-updates 12 \
  --modes baseline recent_joint direct8 direct16 direct16 direct8 recent_joint --trace direct8
python -m scripts.qwen4_speed_decode --model "$M18" --records "$RECORDS" \
  --output "$NEW/speed3" --resident 27 --cache-mib 78 --check-updates 16 \
  --modes baseline direct8 hyper8 hyper16 hyper16 hyper8 direct8 --trace hyper8
python -m scripts.qwen4_speed_decode --model "$M15" --records "$RECORDS" \
  --output "$NEW/decode15" --resident 40 --host-embedding --check-updates 16 \
  --manifest-sha256 b2a66343496ffea831c914b6762d4c68d19f75edd3fd5fd34b47492fc8dc2ed4 \
  --artifact-bytes 14999988281 --cache-mib 160 --modes baseline both joint direct direct joint baseline --trace joint direct
```

The 15 GB command uses no expert staging or additional prompt cache. The 18 GB runner requires manifest `8d924388f166bcc2fc558e608039a32e634f66cf5db74531eac1516c7cce26af`. Inside a Python inference driver, enter `scripts.qwen4_speed_decode.accelerated` on the loaded model before an unpadded multi-token prefill. Keep the model frozen, use one CUDA stream and retain the scope through decode.

### Reproduce the matched quality comparison

The replay kit includes `holdout/records.json` (A) and `holdout15/records.json` (B), their verified shard prefixes, the per-window losses, and the original commands. The source model revision is `c93e56b88723044caa5fb44d752795e41f7a0cc8`. With the prepared original weight cache, the two pinned checkpoints and fresh output paths, the following runs all three comparisons. Reuse the original scores on B for the control.

```sh
python -m scripts.qwen4_speed_holdout original --cache "$CACHE" \
  --records "$A" --output "$NEW/original18" \
  --also-records "$B" --also-output "$NEW/original15"
python -m scripts.qwen4_speed_holdout candidate --mapped --model "$M18" \
  --records "$A" --output "$NEW/candidate18"
python -m scripts.qwen4_speed_holdout candidate --mapped --model "$M15" \
  --records "$B" --output "$NEW/candidate15" --holdout15 \
  --manifest-sha256 b2a66343496ffea831c914b6762d4c68d19f75edd3fd5fd34b47492fc8dc2ed4 \
  --artifact-bytes 14999988281
python -m scripts.qwen4_speed_holdout candidate --mapped --model "$M18" \
  --records "$B" --output "$NEW/control18" --holdout15 --control18
```

Use the `compare` subcommand with the matching records, `--original` and `--candidate` directories, their printed `--original-sha256` and `--candidate-sha256` receipt hashes, and a fresh `--output` file. Repeat the corresponding holdout and checkpoint flags from each candidate command. The reader checks the token IDs, document order, source and candidate pins, target count and tensor hashes. The [result JSON](../research/results/qwen4_delta_t4_2026_12_14.json) includes the paired document mean losses for independent recomputation.

## Local llama.cpp serving

The custom [llama.cpp patch](../integrations/llama.cpp/rotquant-qwen4.patch) loads the packed routed experts, route correction and compressed n-gram rows with [native CPU code](../native/qwen4_llama.h). A shared **additional 5,707,249,856-byte GGUF** holds the expanded dense body and common protected weights. The template supplies metadata and the tokenizer. The weights come from RotQuant. Both launches verify their checkpoint, protected tensors and the body cache before starting. This Mac path uses CPU inference with an expanded BF16 body. The T4 throughput and perplexity measurements apply to the separate CUDA implementation.

The two loopback servers use one slot apiece, 2,048 context tokens and eight CPU threads. The OpenAI-compatible endpoints use `/v1/chat/completions`. Both returned Paris for the capital completion and 4 for the API arithmetic test. Both web chats returned 42 for six times seven. The 18 GB web chat needed a retry explicitly excluding tools after it requested an unrelated clock lookup. Short, separate eight-token completion probes reported 1.86 and 2.06 tok/s on the Mac. They are smoke tests.

Build into a new directory from llama.cpp revision `17252c769a63c1cb650ce98ae309cf4de0da7778`. This run used the locally cached Web UI after the prebuilt download failed. The checked-out llama.cpp files are left in place.

```sh
python -m scripts.build_qwen4_server --output "$BUILD" \
  --ui third_party/llama.cpp/build-rotquant/tools/ui/dist
python -m scripts.qwen4_gguf_body --model "$M18" --template "$QWEN4_GGUF_SHARD_1" \
  --output "$BUILD/body.gguf" --digest "$MANIFEST18"
# Use the digest printed by the body export for BODY_SHA256.
python -m scripts.qwen4_serve --server "$BUILD/build/bin/llama-server" \
  --body "$BUILD/body.gguf" --body-sha256 "$BODY_SHA256" --model "$M18" \
  --digest "$MANIFEST18" --alias rotquant-qwen4-35b-a3b-18gb --port 8094
```

For the second server, use the same body and binary with the 15 GB model, its manifest hash, alias `rotquant-qwen4-35b-a3b-15gb` and port 8095. Use the saved launchers in the run directory to restart existing builds.

## Checks

Focused checks passed on the T4 (193 passed, four skips requiring native BF16) and the Mac (182 passed, 57 hardware-dependent skips). The local checks included the two real checkpoints. Ruff and the Git whitespace check passed.
