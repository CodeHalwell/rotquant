# Qwen4 on the Mac with Low reasoning

14 December 2026 · Apple M5 Max · 64 GiB · AC power · [Measurements and hashes](../research/results/qwen4_chat60_metal_2026_12_14.json)

## Live chat with the default settings

**Low is the default** on the [local server](http://127.0.0.1:8098/). In a fresh browser chat the reasoning menu showed Low. The following llama-ui readings include thinking tokens. The first conversation used the same native server before the desktop menu was exposed. The client sampled these responses independently from the repeatable benchmark.

| Browser prompt | Generated tokens | Displayed tokens/s |
| --- | ---: | ---: |
| hello | 54 | 85.00 |
| what is the meaning of life | 719 | 62.87 |
| Two rainy days in Edinburgh by train | 1,073 | 74.75 |
| hello | 73 | 95.26 |
| what is the meaning of life | 573 | 83.22 |

Across the three longer replies, the UI averaged **72.37 tokens/s** over 2,365 generated tokens. Each whole reply cleared 60. One of the nine logged three-second samples fell to **57.37** during the first 719-token follow-up. All six samples in the final UI stayed above 60. The raw browser replies varied with sampling. Use the controlled test below to compare runtimes.

Five additional requests to this listener omitted the budget completely. **All five finished**, producing 6,140 tokens at **69.93 tokens/s** with a range of 69.69–70.62. Including the prompt and local HTTP, throughput was **68.51 tokens/s**. The first visible answer text arrived after 2.71–7.77 seconds. Each response including reasoning was identical to its explicit Low counterpart.

Two more automated conversations tested a cold greeting and the cached follow-up “what is the meaning of life”. Both completed. Follow-ups averaged 67.56 tokens/s over 1,477 tokens. The greeting is a separate latency measurement because it produces so few tokens.

On the Edinburgh question, Low returned a complete answer in 1,276 tokens. Explicit Max matched the archived unlimited run and spent all 1,900 tokens on reasoning without a visible answer. Off returned an answer with zero reasoning text. An explicit 64-token budget also took precedence over the unlimited alias.

## Same checkpoint, same responses

The new Metal runtime generated **72.44 tokens/s** over ten completed chat answers. The previous runtime generated **67.93 tokens/s** on the same requests, a **6.65%** gain. Both cleared 60 during the controlled session. These rates count reasoning and answer tokens together.

| Pass in execution order | Complete answers | Tokens | Decode tokens/s | Including prompt and HTTP |
| --- | ---: | ---: | ---: | ---: |
| Previous A1 | 5/5 | 6,140 | 72.81 | 71.37 |
| New B1 | 5/5 | 6,140 | 74.54 | 72.88 |
| New B2 | 5/5 | 6,140 | 70.46 | 68.98 |
| Previous A2 | 5/5 | 6,140 | 63.66 | 62.43 |
| **Previous pooled** | **10/10** | **12,280** | **67.93** | **66.60** |
| **New pooled** | **10/10** | **12,280** | **72.44** | **70.88** |

The new runtime produced 848–1,682 tokens per answer at 69.55–77.28 tokens/s. All 50 approximately three-second samples logged during the two new passes were above 60. The slowest was 68.24. The server omits partial tails from those samples. Whole-request rates include them.

Every server started fresh and used one conversation slot, a 2,048-token context, 128-token batches and microbatches, two decode threads and eight prompt threads. The [five questions](../scripts/qwen4_chat_bench.py) cover rainbows, travel planning, Python, heating and astronomy. All four passes explicitly selected Low, used seed 1 and allowed 1,900 output tokens. Each prompt started with an empty cache. All 20 responses finished normally, with matching SHA-256 hashes for each question’s requests and outputs including reasoning.

The Mac slowed during testing. The original listener measured 83.96 tokens/s in an earlier pilot, then the two new processes using that same runtime measured 72.81 and 63.66. The outer and inner passes balance run order. The 6.65% figure describes this comparison. Earlier [47.56 tokens/s browser](qwen4_14998_report.md) and 53.71 tokens/s Low measurements were made under different conditions.

Decode rates divide the sum of generated token counts minus one per request by total decode time. The prompt produces each first token. The UI counts all tokens over decode time. The HTTP measurement counts all generated tokens over total client elapsed time, including prompt processing and streaming.

## What changed

Low gives the model up to 512 tokens to reason before answering. Generation still shares the 2,048-token context with the prompt and previous messages. The server uses 512 when the request omits the budget. The [UI](qwen4_chat_low.md) starts unconfigured chats on Low, preserves saved choices, and sends −1 when the user explicitly selects Max. Off disables thinking. Reload an already open browser tab to pick up the new UI.

The [Metal patch](../integrations/llama.cpp/rotquant-qwen4-low-server.patch) changes how a single conversation carries state from one generated token to the next.

* **Recurrent attention** writes the updated state directly into the previous state buffer once each lane has finished reading its elements. The encoder verifies the shapes, graph uses, buffer addresses and intervening operations before skipping a copy. A split across command buffers keeps the ordinary copy.
* **Convolution** reads the active row directly and copies the strided tail into a matching view. The first attempt removed the last use of the remap input and crashed during a cached continuation. The released graph keeps that input allocated. Resets, multiple slots, snapshots and multi-token prompt batches keep the indexed path.

The screen used 19 configurations, a 32-token warm-up and two timed 384-token continuations apiece. All timed streams matched the same response digest. The first direct-write experiment fell back when an unrelated operation appeared before the copy. After checking for overlapping memory, the second experiment handled this order within an encoder. I retained the previous command-buffer schedule and separate expert projections. All trial settings and timing samples are in the results. The full comparison measures the two state changes together.

## Size and perplexity

The [size and quality report](qwen4_14998_report.md) counts the 35.04B backbone and 20.48B n-gram weights. The complete text package occupies **14,998,010,288 bytes**, down from 111,036,131,864 bytes of corresponding higher-precision tensors. That saves **86.49%** at **2.161 effective bits per weight**. No checkpoint, scale, tokenizer or routing change was made.

| Perplexity on 256 English C4 documents | Value |
| --- | ---: |
| Original BF16 weights with FP32 evaluation | 16.31671 |
| Compressed hybrid on Metal | 16.25701 |
| Absolute difference | −0.05970 |
| Relative difference | −0.366% |
| Paired 95% interval for the relative difference | −1.496% to +0.798% |

Lower perplexity means the model assigned higher probability to the observed text. The compressed model’s point estimate was better. The interval includes zero and its upper bound stays below the +2% limit. Perplexity fell on 134 of 256 windows. This test measures next-token prediction on 128-token windows. It cannot establish that chat answers or reasoning improved.

The new runtime matched all 63,569,920 cached logits over 256 continuation positions in four documents. It also reproduced all 32 development windows and each of the 32,512 archived confirmation losses bit for bit. The comparison reuses the original T4 scores on the same documents. This is a runtime regression check on an existing holdout.

## Reproduce the comparison

Use an Apple Silicon Mac and the complete verified checkpoint. Build the [UI](qwen4_chat_low.md) separately. Start one runtime at a time on an unused loopback port. These commands assume the RotQuant repository root.

```sh
OUT=$(mktemp -d "$HOME/qwen4-chat60.XXXXXXXX")
MODEL="${MODEL_DIR:?Set MODEL_DIR to the verified 14.998 GB model directory}"
DIGEST=19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb
.venv/bin/python -m scripts.build_qwen4_server --metal-chat --output "$OUT/A"
.venv/bin/python -m scripts.build_qwen4_server --metal-chat-low --output "$OUT/B"
.venv/bin/python -m scripts.qwen4_hybrid serve --model "$MODEL" --digest "$DIGEST" \
  --server "$OUT/B/build/bin/llama-server" --alias rotquant-qwen4-35b-a3b-hybrid \
  --decode-threads 2 --port 8116 --chat-ui "$UI_DEST/dist"
```

For the prior server use `$OUT/A/build/bin/llama-server` with `--reasoning-budget -1` and omit the UI. Keep the same value of `OUT` in the benchmark terminal. Run once per fresh server, setting `PASS` to a1, b1, b2 and a2 in order. With the new server running, repeat without a per-request budget. The [comparison script](../scripts/qwen4_chat_compare.py) reads the local streams and verifies complete answers, the exact prompts, response hashes including reasoning, token counts and cache use. Keep the raw streams private.

```sh
.venv/bin/python -m scripts.qwen4_chat_bench --port 8116 --everyday --low --output "$OUT/$PASS"
# After all four passes, on B
.venv/bin/python -m scripts.qwen4_chat_bench --port 8116 --everyday --output "$OUT/default"
.venv/bin/python -m scripts.qwen4_chat_bench --port 8116 --rounds 2 --count 0 --output "$OUT/turns"
.venv/bin/python -m scripts.qwen4_chat_compare "$OUT/a1" "$OUT/b1" "$OUT/b2" "$OUT/a2" --live "$OUT/default"
```
