# Qwen4-35B-A3B on M5 Max Metal

14 December 2026 · [Measurement records](../research/results/qwen4_metal_40_2026_12_14.json) · [Checkpoint selection](qwen4_metal_recovery.md)

## Result

The fastest short trial with identical tokens reached **46.62 decode tokens/s** across seven requests. The selected server reached **31.13 tokens/s** across 120 requests with 32 generated tokens and **32.50** across 32 requests with 128 generated tokens. The 40 tokens/s target remains open. 12 of the 120 short requests reached 40.

The original server and the optimised build used the same 14,998,010,288 bytes. The launch verifier checked the complete directory, including the n-gram shards. Its manifest SHA-256 was `19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb`.

| M5 Max, 64 GiB | Requests | Median prefill | Median decode | Aggregate decode | Median end to end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old runtime, first pair of controls | 16 | 329.28 | 25.32 | 23.87 | 19.96 |
| Fused build, first block | 30 | 352.10 | 39.00 | 34.41 | 27.27 |
| Old runtime, second pair of controls | 14 | 277.97 | 17.16 | 17.17 | 14.09 |
| Fused build, confirmation | 30 | 313.67 | 34.01 | 31.35 | 23.86 |
| Fused build, one server | 30 | 222.22 | 26.39 | 26.26 | 18.12 |
| Fused build, after compilation | 30 | 236.94 | 29.61 | 28.66 | 20.00 |
| **Fused build, all four blocks** | 120 | 279.15 | 31.13 | 29.87 | 21.48 |
| **Fused build, 128 generated tokens** | 32 | 309.95 | 32.50 | 32.03 | 29.61 |

All speeds are tokens/s. Each block discarded one warm-up for timing and retained it for parity. The server used one slot, a 2,048-token context, the same uncached 128-token prompt, greedy sampling, seed 0 and EOS ignored. The first output comes from prompt evaluation. Decode counts the remaining N−1 transitions. The aggregate rate divides all transitions by total decode time. End to end includes prefill and localhost HTTP overhead.

The control pairs bracket the first two short blocks. The speedups against the median of the surrounding controls were **1.54×** and **1.98×**. The original build also ran at 35.06 tokens/s earlier in the session. Other workloads were active, and speeds varied substantially. The last block started after three samples with low compiler CPU use. There were no running Rust compilers in the recorded samples. This was still a shared Mac.

The 128-output medians were 37.35, 30.01, 33.11 and 31.93 in the same order. The earlier long-output baseline was 34.66. These longer runs do not demonstrate a consistent speedup. The one- and two-thread sweep was separate from confirmation. It ran in 1, 2, 2, 1 order with six requests per block and eight prompt threads throughout. Two decode threads won, 25.85 against 24.25.

## Quality and selection

* The four-document cached check compared 256 vocabulary vectors, or 63,569,920 FP32 logits. Both thread settings matched every bit. Every measured reply from the selected build matched the original token IDs, including warm-ups.
* The 32 development documents matched every previous per-token loss. The selected runtime, token map and libraries were locked before replaying the 256 previously held-out C4 documents. All 32,512 losses were byte-identical to the earlier hybrid evaluation. Perplexity was 16.2570 versus the preserved original BF16 reference at 16.3167. The difference was −0.366% with a paired 95% bootstrap interval of −1.496% to +0.798%. This was a regression check on the same documents.
* A separate port of the same checkpoint to llama.cpp 1.1.1 with ggml 1.2.0 reached 50.11 tokens/s across six requests. Its greedy output diverged at token 27, including during warm-up. It was excluded. No change was made to the weights, vocabulary or sampling rule.
* 71 focused tests and Ruff passed. The live server passed health, model listing, raw completion, chat and web UI retrieval checks.

## What changed

The opt-in [hybrid Metal patch](../integrations/llama.cpp/rotquant-qwen4-hybrid-metal.patch) leaves the GGUF and all 128 PLE shards intact. It applies over the existing Qwen4 graph patch at llama.cpp revision `17252c769a63c1cb650ce98ae309cf4de0da7778`.

* For a causal single slot with capacity at most 2,048, the index would select every available key. The model uses the existing causal attention path directly. Larger contexts retain index history from the first token. Start with a fresh cache when changing runtime or context size.
* During decode, the CPU resolves the 16 PLE rows when it computes the token hashes. The recurrent layers can read row zero directly for a single live state. Resets and snapshots retain the gather.
* The GGUF contains 140 adjacent pairs of projection descriptors. When compatible, a single product reads the original rows and exposes two views. The fallback handles separate mappings, multiple input rows and adapters.
* For K = 256, the Q4_K mixer kernel uses four groups of eight lanes. For K = 512, the selected IQ2_XS and IQ2_XXS expert down projections use two groups of 16. Each group works on different rows. Incomplete tiles and other shapes use the original path.
* Two Metal kernels compute the four gated residual streams and scatter the update. The code preserves multiplication and addition order. The single-token graph fell from 6,448 nodes to 6,007 with the initial optimisations, then to 4,637 with the custom kernels. Four workers encode the remaining commands after the initial 128 nodes. Prefill is measured separately.

## Reproduce on Apple Silicon

Run from the repository root. Use an unused port and a new output directory. The optional `--ui` argument points to a local llama.cpp UI distribution. The recorded build reused unchanged Release object files. A clean extraction reproduced the 14 affected sources and headers byte for byte.

```sh
export WORK="${WORK:?Set WORK to the recovery archive with bench-records.json}"
export RUN="${RUN:?Set RUN to the comparison archive with the benchmark baselines}"
export MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the verified 14.998 GB model directory}"
export SHA=19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb
export MODEL=rotquant-qwen4-35b-a3b-hybrid
export OUT="$(mktemp -d)/metal-replay"
export PORT=8110
.venv/bin/python -m scripts.build_qwen4_server --metal-hybrid --jobs 6 \
  --ui "$WORK/metal/src/tools/ui/dist" --output "$OUT"
.venv/bin/python -m scripts.qwen4_hybrid serve --model "$MODEL_DIR" \
  --digest "$SHA" --server "$OUT/build/bin/llama-server" \
  --port "$PORT" --alias "$MODEL" --decode-threads 2
```

In a second shell with the same variables, run the following commands after the server reports ready.

```sh
for n in 32 128; do
  rounds=30
  if [ "$n" = 128 ]; then rounds=8; fi
  .venv/bin/python -m scripts.qwen4_server_bench --alias "$MODEL" --port "$PORT" \
    --records "$WORK/bench-records.json" --rounds "$rounds" --n-predict "$n" \
    --output "$OUT/bench$n"
  reference=base
  if [ "$n" = 128 ]; then reference=base128; fi
  .venv/bin/python -m scripts.qwen4_metal_compare bench --baseline "$RUN/$reference" \
    --candidate "$OUT/bench$n" --output "$OUT/compare$n.json"
done
```

The scorer's optional `--cached` mode uses 64 prompt tokens and 63 teacher-forced decode steps per 128-token document. The first vocabulary vector comes from the last prompt token. Use the same input IDs and vocabulary map for each build.

```sh
.venv/bin/python -m scripts.qwen4_hybrid verify --model "$MODEL_DIR" --digest "$SHA"
export RQ4_NGRAM_DIR="$MODEL_DIR/ngram"
export RQ4_NGRAM_SHA256=d8b2f2a1b09dd05d6f4bc5878d8cafad505c5e02b7400b6932b648514f5c60c8
"$OUT/build/bin/score" "$MODEL_DIR/backbone.gguf" "$RUN/cache.i64" \
  "$WORK/plusfitdev/tokens.bin" 99 2 4 --cached > "$OUT/cached.f32"
.venv/bin/python -m scripts.qwen4_metal_compare cached \
  --baseline "$RUN/baseline-cache.f32" --candidate "$OUT/cached.f32"
```
