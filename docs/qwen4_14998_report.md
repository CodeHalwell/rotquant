# Qwen4-35B-A3B at 14.998 GB

14 December 2026 · RotQuant text model · [Reproducible measurements](../research/results/qwen4_14998_report_2026_12_14.json)

**Serving update** · [Low reasoning and the 60 tokens/s tests](qwen4_metal_60.md) cover the current release. The chat measurements below preserve the earlier server and its original reasoning default.

The complete text checkpoint fits **14,998,010,288 bytes** (13.968 GiB), leaving 1,989,712 bytes under the 15 GB limit. It saves **96.038 GB** against the original text tensors, a **7.40× compression ratio**. On 256 English C4 documents the hybrid's perplexity was **0.366% lower** than the higher-precision reference. The upper end of the paired 95% interval was **+0.798%**, within the +2% limit.

## Where the bytes went

The 35B name describes the backbone. The model also stores 20.48 billion n-gram embedding values. Each token selects eight of 256 routed experts per layer, but the checkpoint must store all experts and all lookup rows. Counting all 55.52 billion text weights gives **2.161 effective bits per weight** for the complete package.

| Component | Original weights | Original tensor bytes | Deployed bytes | Reduction | Bits/weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text backbone and output head | 35,037,607,040 | 70,075,214,360 | 9,265,292,384 | 86.78% | 2.116 |
| N-gram table and its manifest | 20,480,458,752 | 40,960,917,504 | 5,732,717,614 | 86.00% | 2.239 |
| Package manifest | — | — | 290 | — | — |
| **Complete text model** | **55,518,065,792** | **111,036,131,864** | **14,998,010,288** | **86.49%** | **2.161** |

The [source inventory](../research/results/qwen4_35b_a3b_layer0_2026_12_13.json) covers all 33 original safetensors files. Their 113.647 GB includes vision, multi-token prediction (MTP) and file headers. The comparison above counts the corresponding BF16 text weights and 35 integer lookup entries. Deployed bytes include tokenizer metadata, scales, codebooks and manifests. Runtime buffers, KV cache and server binaries are separate. GB uses decimal units.

### What changed

- **Backbone.** The hybrid uses Unsloth's mixed-precision UD-IQ1_S weights across 40 layers. [Backbone extraction](../scripts/qwen4_hybrid_backbone.py) removes the unused MTP branch. [Calibration](../scripts/qwen4_recovery_calibrate.py) fits a 0.960709 multiplier on 64 training windows and folds it into the Q4_K output scales.
- **Table.** [RotQuant's allocation](../scripts/qwen4_recovery_table.py) assigns one shard to ternary, 112 to two-bit and 15 to three-bit quantisation. The table accounts for 38.22% of the deployed model.
- **Comparison with Unsloth.** The two stock GGUFs total 21.272 GB. The hybrid saves 6.274 GB (29.50%). Removing the 486,792,192 bytes of MTP weights from the stock denominator gives a 27.84% saving. The [development comparison](qwen4_metal_recovery.md#how-we-selected-the-checkpoint) measured 16.6430 perplexity for stock and 16.6774 for the hybrid on 32 documents. These are separate from the confirmation results below.

## Perplexity against the original model

| Measure | Result |
| --- | ---: |
| Original BF16 weights, FP32 forward pass on a Colab T4 | 16.31671 |
| Hybrid, Apple M5 Max with Metal | 16.25701 |
| Absolute difference | −0.05970 |
| Relative difference | −0.366% |
| 95% paired document bootstrap interval | −1.496% to +0.798% |

The interval includes zero. The evidence supports meeting the aggregate quality target, while a quality improvement remains unproven. Results varied by document. Perplexity fell on 134 of 256 windows and rose by at least 2% on 95, including 24 with increases of 10% or more.

The [evaluation](../scripts/qwen4_recovery_eval.py) used matching token IDs and 127 next-token predictions per 128-token window, totalling 32,512 predictions. It exponentiated the mean negative log likelihood and resampled paired document differences 2,000 times with seed 17. The [split](../scripts/qwen4_recovery_data.py) used separate C4 shards for calibration (00514), selection (00515) and confirmation (00516). The [Metal regression replay](../research/results/qwen4_metal_40_2026_12_14.json) reproduced every per-token loss on the same windows. This measures short-context English text prediction. Chat reasoning, long-context accuracy and pretraining overlap remain unmeasured by this test.

## Sustained reasoning chat on Apple M5 Max

On the [live server](http://127.0.0.1:8098/), the browser generated **430 tokens in 9.04 seconds** for “what is the meaning of life” after “hello”. The UI displayed **47.56 tokens/s**. Prompt processing took another 0.22 seconds. Both the reasoning section and a completed answer appeared. The previous example generated 434 tokens at 25.65 tokens/s. Those are two different sampled responses under different system loads. The matched test below isolates the runtime change more closely.

### Same requests and responses

| Workload | Previous Metal | Updated Metal | Updated incl. prompt and HTTP |
| --- | ---: | ---: | ---: |
| Completed 552-token follow-up, twice per build | 51.65 | 53.84 | 52.67 |
| Six 512-token reasoning streams per build | 53.01 | 55.51 | 52.53 |
| **All eight longer requests per build** | **52.64** | **55.06** | **52.57** |

The updated runtime gained **4.6%** across the longer requests. Both builds exceeded 40 tokens/s during the controlled session. The Mac was shared, and earlier sessions were slower. The two completed follow-ups measured 54.62 and 53.08 tokens/s on the update. The 512-token requests ended during reasoning, so they measure throughput only.

[Raw timing records](../research/results/qwen4_chat_metal_2026_12_14.json) cover two passes per build in previous, updated, updated, previous order. Every request and reconstructed response, including reasoning, had the same SHA-256 across all four passes. Each pass started “hello” with an empty cache and reused 53 tokens for the 17-token follow-up. Three independent prompts then tested long streams. The measured path was localhost streaming chat completions, one slot, 2,048 context, 128 batch, two decode threads and eight prompt threads. Sampling used the model defaults with seed 1 for conversation and seed 0 for the long streams.

Rates are total decode transitions divided by total decode time, counting N−1 per request because the prompt produces the first token. The UI uses N. End-to-end rates count all generated tokens over full client elapsed time. All rates include reasoning tokens. Time to the first visible answer can be much longer than time to the first reasoning token.

### How often did the answer finish?

I sent the same five questions to the live chat endpoint twice with seed 1. Both runs enabled reasoning and allowed 1,900 total output tokens per answer. The second run used the UI’s Low setting, which sets aside up to 512 tokens for reasoning. The server default was left unchanged.

| Reasoning | Completed | All output tokens | All streams, tokens/s | Completed answers, tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Default | 2/5 | 7,601 | 55.18 | 55.02 |
| Low | 5/5 | 6,140 | 53.71 | 53.71 |

The five questions covered rainbows, travel, Python, heating and the Moon. With default reasoning, the travel and Moon responses used the allowance entirely on reasoning. The heating response began an answer but ran out of tokens. A longer answer can still hit the cap even with a thinking budget. These are completion counts, not a rating of answer accuracy.

| Question | Default output tokens | Default first answer | Low output tokens | Low first answer |
| --- | ---: | ---: | ---: | ---: |
| Rainbow | 848 | 4.48 s | 848 | 3.48 s |
| Edinburgh | 1,900 (capped) | No answer | 1,276 | 9.71 s |
| Python | 1,053 | 3.75 s | 1,053 | 3.88 s |
| Heating | 1,900 (capped) | 22.02 s | 1,682 | 9.90 s |
| Moon | 1,900 (capped) | No answer | 1,281 | 9.79 s |

The first-answer column measures the time from sending the request to the first nonempty answer chunk, excluding any earlier reasoning from what counts as an answer. A separate seed-0 pilot of the two-turn chat reached its 1,024-token limit during reasoning. It is preserved with the earlier trials.

### What changed in the runtime

- The [new UI defaults](qwen4_chat_ui.md) omit two optional browser tool definitions from fresh conversations. A reload and new chat reduced “hello” from 231 to 23 input tokens on the same running build. The measured prompt times were 482 and 244 ms. Existing saved preferences, tools selected by the user and direct API requests remain independent.
- The six-second host sample during 512 generated tokens found 620 of 1,117 main-thread samples waiting for Metal, 321 in command encoding and 111 in n-gram decode. The [Metal patch](../integrations/llama.cpp/rotquant-qwen4-chat-metal.patch) gives the four encoder workers successively larger chunks after the first 128 nodes. It skips debug labels outside captures and overlaps independent reads for the 16 n-gram rows.
- In a separate 256-token trace, the mean GPU gap between the initial and first worker buffers fell from 2.85–3.12 ms in the two controls to 0.84 ms. Final GPU completion is still required before sampling the next token. A serial encoder and a synchronous host copy were tested and excluded. The experimental recurrent writeback did not activate.
- The released runtime matched 63,569,920 cached FP32 logits bit for bit. It also reproduced all 4,064 development and 32,512 confirmation losses exactly on the same records. These checks tested the runtime against the existing quantised checkpoint.

## Reproduce the size and quality figures

The [report script](../scripts/qwen4_14998_report.py) checks the saved results against their SHA-256 hashes, reconstructs the package manifest and recomputes the paired interval from the [archived document scores](../research/results/qwen4_metal_recovery_2026_12_14.json). It runs offline without loading weights.

```sh
.venv/bin/python -m scripts.qwen4_14998_report | diff -u research/results/qwen4_14998_report_2026_12_14.json -
```

Package manifest SHA-256 `19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb`

## Reproduce the chat measurements

Follow the [UI build steps](qwen4_chat_ui.md). Build the [pinned server](../scripts/build_qwen4_server.py) with `--metal-chat`. Use `--metal-hybrid` instead for the previous runtime. The [benchmark](../scripts/qwen4_chat_bench.py) refuses existing output directories. Its private files include model text. The published results contain only metrics and hashes.

```sh
OUT=$(mktemp -d "$HOME/qwen4-metal-chat.XXXXXXXX")
MODEL="${MODEL_DIR:?Set MODEL_DIR to the verified 14.998 GB model directory}"
DIGEST=19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb
.venv/bin/python -m scripts.build_qwen4_server --metal-chat --output "$OUT/runtime"
.venv/bin/python -m scripts.qwen4_hybrid serve --model "$MODEL" --digest "$DIGEST" \
  --server "$OUT/runtime/build/bin/llama-server" --port 8116 --decode-threads 2 \
  --alias rotquant-qwen4-35b-a3b-hybrid --reasoning-budget -1 --chat-ui "$UI_BUILD/tools/ui/dist"
```

In another terminal, once the loopback server is ready, run the following from the repository root.

```sh
RUN=$(mktemp -d "$HOME/qwen4-chat-bench.XXXXXXXX")
.venv/bin/python -m scripts.qwen4_chat_bench --port 8116 --output "$RUN/matched"
.venv/bin/python -m scripts.qwen4_chat_bench --port 8116 --everyday --output "$RUN/default"
.venv/bin/python -m scripts.qwen4_chat_bench --port 8116 --everyday --low --output "$RUN/low"
```
