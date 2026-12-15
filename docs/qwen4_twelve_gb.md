# Qwen4-35B-A3B under 12 GB

14 December 2026 · Apple M5 Max · [Measurements and hashes](../research/results/qwen4_twelve_gb_2026_12_14.json) · [10 GB experiment](qwen4_ten_gb.md) · [14.998 GB release](qwen4_14998_report.md)

**The text model fits in 11,986,648,454 bytes**, saving 3,011,361,834 bytes (20.08%) over the release. It stores all 160,003,584 n-gram rows. Each row gets 17 bytes, including its own scale.

## Quality on the same 256 documents

Perplexity increased **2.995%** against BF16. The paired 95% interval ran from **+1.47% to +4.66%**. The point estimate and the upper bound both miss the 2% target, so the 14.998 GB model remains the default.

Compared directly with the 10 GB trial, the extra 1.987 GB reduced perplexity by 7.86% and improved 219 of 256 windows. That closes 74.58% of the 10 GB model’s perplexity gap to BF16. Compared with the 14.998 GB release, the new model scored 3.37% worse, with a paired interval of +2.51% to +4.35%.

| Text model | Size in decimal GB | Perplexity ↓ | Relative to BF16 |
| --- | ---: | ---: | ---: |
| Original BF16 text tensors | 111.0361 | 16.3167 | — |
| Calibrated release | 14.9980 | 16.2570 | −0.37% |
| **Dense vector trial** | **11.9866** | **16.8054** | **+2.995%** |
| Sparse trial | 9.9997 | 18.2391 | +11.78% |

The reference is the existing FP32 evaluation of BF16 weights on a Colab T4. The compressed models ran on Metal. All comparisons use identical next-token targets, with 127 predictions on each of 256 English C4 windows, 32,512 predictions in total. These are the same held-out documents as the two earlier comparisons. They were excluded from the 22-way search. The 95% intervals use 2,000 paired document resamples with seed 17. This measures short English text prediction. Long-context and reasoning accuracy remain unmeasured.

## What changed

The calibrated 40-layer UD-IQ1_S backbone from the 14.998 GB release is unchanged apart from the digest that binds it to its table. The table was rebuilt from the verified IQ4_NL source in the second Unsloth GGUF shard. Starting from that source avoids trying to recover omitted rows from the 10 GB trial.

The [encoder](../scripts/qwen4_dense17.py) samples every 153rd row per shard to fit a 128-dimensional mean and a [learned codebook](../scripts/qwen4_dense_vq.py) with 256 eight-dimensional entries. It subtracts the mean and divides each embedding into 16 groups. Each group selects one byte-sized index. The 17th byte selects a least-squares scale for that row. The [native reader](../native/qwen4_body.h) fetches only the requested rows and reconstructs each group as its codebook vector times the scale plus the corresponding slice of the mean.

| Component | Bytes |
| --- | ---: |
| Calibrated backbone and tokenizer | 9,265,292,384 |
| Dense n-gram indices and scale indices | 2,720,060,928 |
| 128 learned codebooks | 1,048,576 |
| Scale tables | 131,072 |
| Means | 65,536 |
| Shard headers and table manifest | 49,668 |
| Package manifest | 290 |
| **131 files** | **11,986,648,454** |

The package leaves 13,351,546 bytes under 12 GB. This is 11.1634 GiB, a 9.26× reduction from the 111,036,131,864 original text bytes and 1.727 effective bits per original text weight including the n-gram table. The logical size counts the full GGUF even when APFS shares blocks. It excludes runtime binaries, working memory, the KV cache, vision and multi-token prediction.

## How the search worked

Each development trial ran the full model on the same 32 C4 windows. A test-only loader supplied the 58,291 distinct rows those prompts requested and failed on any missing lookup. The requested addresses determined what was materialised for screening. Codebook fitting sampled the underlying table independently of the prompts. Frequency-based variants used only the earlier 9,558-document training histogram. This allowed 22 trials with just one complete export.

| Development variant | Perplexity | Change vs BF16 |
| --- | ---: | ---: |
| Sign bits with one scale per row | 17.4980 | +5.33% |
| Structured E8 codebook, shared scale and IQ4_NL overrides | 17.2869 | +4.06% |
| Learned codebook, shared scale and IQ4_NL overrides | 17.2708 | +3.97% |
| Learned codebook, row scales and projection-based error correction with overrides | 17.2711 | +3.97% |
| Learned codebook, row scales and IQ4_NL overrides | 17.2267 | +3.70% |
| **Learned codebook with one scale per row** | **17.1912** | **+3.49%** |
| Best split using two-bit frequent rows and smaller vector indices elsewhere | 17.5539 | +5.67% |

The development BF16 perplexity was 16.6121. The learned codebook at unit gain had the lowest development loss. The runner-up used gain 0.90 and measured +3.57%. This small gap does not establish that unit gain will always win. The mixed variants used 4, 5, 6 or 7 bits per group of eight values on less frequent rows.

The selected export reproduced all 58,291 decoded row vectors byte for byte and all 4,064 development losses exactly. The final comparison locked the model, tokenizer, runtime libraries, 12-billion-byte cap and development receipt. The 256-document run and chat test used the sealed package, without the screening loader.

## Local chat and verification

The exported checkpoint completed both turns of a seeded chat with Low reasoning. After “hello”, the follow-up “what is the meaning of life” reused 52 cached tokens. Its 616 generated tokens took 7.014 seconds to decode. That gives **87.69 tokens/s** for 615 decode transitions, or **86.06 tokens/s** over the whole HTTP request. Counts include reasoning. This one exchange checks serving and cache reuse. It does not establish sustained throughput or a speed difference from the release.

The working server stayed on port 8098. The trial used an isolated loopback server on port 8117. The release runtime reused unchanged compiled objects. The 22 relevant source files matched a fresh preparation of llama.cpp revision `17252c769a63c1cb650ce98ae309cf4de0da7778`. The focused suite passed 189 tests, including native row decoding on the exported checkpoint, legacy format checks, mask and scale errors, checksum failures, the byte limit and evaluation locking.

## What to try next

The gain sweep and the higher-precision overrides all lost to the unmodified learned codebook in this sample. The next experiment should keep the 17-byte row and fit the codebook against the original model’s projected outputs on separate calibration text. Measure the candidates on fresh development documents before repeating a locked comparison on a new holdout.

## Rebuild

Use the verified 14.998 GB release for `SOURCE`, the original IQ4_NL second shard for `IQ4`, and a new directory for `RUN`. The exact model manifest SHA-256 for this run was `07590afe157224e3fee169f237d8adbc21dcb7ed0c0e08c8c570e71ad14453de`.

```sh
VECLIB_MAXIMUM_THREADS=1 python -m scripts.qwen4_dense17 \
  --source "$SOURCE" --iq4 "$IQ4" --workers 4 --output "$RUN/vector"
PIN=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$RUN/vector.lock.json")
python -m scripts.qwen4_hybrid verify --model "$RUN/vector" --digest "$PIN"
python -m scripts.build_qwen4_server --metal-chat-low --output "$RUN/runtime"
python -m scripts.qwen4_hybrid serve --model "$RUN/vector" --digest "$PIN" \
  --server "$RUN/runtime/build/bin/llama-server" --port 8117 \
  --alias rotquant-qwen4-35b-a3b-hybrid --decode-threads 2 --reasoning-budget 512
```
