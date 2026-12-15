# Qwen4-35B-A3B under 10 GB

14 December 2026 · Apple M5 Max · [Measurements and model hashes](../research/results/qwen4_ten_gb_2026_12_14.json) · [14.998 GB release](qwen4_14998_report.md)

**The complete text model fits in 9,999,739,337 bytes.** This saves 4,998,270,951 bytes (33.33%) against the current release. The cost is an **11.78% increase in perplexity** against the original higher-precision model, well beyond the 2% limit. The 14.998 GB model remains the chat default.

## Matched evaluation

All models scored the same 32,512 next-token targets from 256 English C4 documents, one 128-token window per document. Lower perplexity is better. This reuses the release evaluation windows, which were held out from sparse table construction and candidate selection. They had already been evaluated for the previous release.

| Text model | Decimal GB | Perplexity | Change from BF16 | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Original BF16 weights, FP32 computation on a Colab T4 | 111.0361 | 16.3167 | — | — |
| Current Metal release | 14.9980 | 16.2570 | −0.37% | includes zero |
| Sparse Metal trial | 9.9997 | 18.2391 | +11.78% | +9.27% to +14.56% |

Against the 14.998 GB release directly, the smaller model scored **12.19% worse** (95% interval +10.19% to +14.46%). It improved on only 36 of 256 windows. The intervals use 2,000 paired document resamples with seed 17. Perplexity is the exponential of mean token loss. These results cover short English text prediction. They do not measure reasoning accuracy or long-context quality.

## Where the bytes went

The trial keeps all 40 layers of the calibrated UD-IQ1_S backbone. Only the digest that links it to the new table changes in the GGUF. The 5.733 GB n-gram table shrinks by 87.19% to 734,446,667 bytes. The 131 files include the tokenizer metadata, masks, signs, scales and both manifests. The size counts the full logical length of every file, including bytes shared on disk. It excludes binaries, working memory, the KV cache, training counts, vision and multi-token prediction.

| Component | Bytes |
| --- | ---: |
| Backbone, output head and tokenizer | 9,265,292,384 |
| 37,450,240 detailed rows × 18 bytes | 674,104,320 |
| Two-bit fallback indices | 40,000,896 |
| Row membership masks | 20,000,768 |
| Four fallback vectors per shard | 262,144 |
| Rotation signs | 16,384 |
| Shard headers and table manifest | 62,155 |
| Package manifest | 286 |
| **Total** | **9,999,739,337** |

The package has 260,663 bytes to spare under a decimal 10 GB cap. This is 9.313 GiB, 11.10× smaller than the 111,036,131,864 source text bytes, or 1.441 effective bits per original text weight. The denominator includes the 20.48 billion n-gram embedding values in addition to the 35.04 billion backbone weights.

### What the runtime reconstructs

- [Training counts](../scripts/qwen4_ten_frequency.py) cover 9,558 complete documents from the first 8 MiB of C4 training shard 00514. The tokenizer produced 4,460,494 tokens with 16 lookups per token. Development and evaluation use different shards.
- The [packer](../scripts/qwen4_sparse_ple.py) gives 48% of the detailed row budget to the first 64 shards and 52% to the last 64. Within each shard it ranks rows by training count plus 0.05, multiplied by the squared source scale. A kept row stores 128 rotated sign bits and one FP16 scale. This is a lossy conversion from the release codes.
- For other rows, [two principal components](../scripts/qwen4_ten_projection.py) are fitted under a metric that balances the model's value and weighted key projections. Two bits select one of four 128-dimensional reconstructions. The [native decoder](../native/qwen4_body.h) adds deterministic signed offsets of magnitude 0.10, keyed by shard, row and coordinate. Repeated lookups return identical values. No dense table, frequency file or external weight cache is needed at inference.
- The detailed rows cover 98.56% of the training lookups. At the scored positions of the 256-document evaluation they cover **65.50%** of lookups, including **80.26%** of bigrams and **50.74%** of trigrams. The rest rely on the fallback. This gap makes training coverage an unreliable indicator of quality.

## Selection on 32 development documents

The development BF16 reference was 16.6121 over 4,064 predictions. Each row below is a separate sealed checkpoint. Multiple settings changed between some trials. Only the first two isolate the effect of replacing zeros with a mean.

| Candidate | Row encoding | Bigram budget | Missing row | PPL | Change |
| --- | --- | ---: | --- | ---: | ---: |
| retained | Release codes | 56% | Zero | 27.2722 | +64.17% |
| shared | Release codes | 56% | Shard mean | 22.5956 | +36.02% |
| mixed | Release bigrams, binary trigrams | 52.5% | Shard mean | 21.5038 | +29.45% |
| ranked | Mixed, learned ranking | 43% | Weighted mean | 21.1214 | +27.14% |
| binary | Binary | 48% | Shard mean | 19.9402 | +20.03% |
| wide | Binary, learned ranking | 33.5% | Weighted mean | 19.9742 | +20.24% |
| bigram | Binary, learned ranking | 65% | Weighted mean | 20.8159 | +25.31% |
| signed | Binary | 48% | Shard mean and signed offset | 19.0608 | +14.74% |
| **projected** | **Binary** | **48%** | **Two-bit projection and signed offset** | **19.0204** | **+14.50%** |

Six additional development probes tested the signed offset. On the binary checkpoint, magnitudes 0.10, 0.14, 0.18 and 0.24 gave +14.74%, +14.76%, +15.26% and +16.13%. At 0.10 the mixed and wide checkpoints gave +18.05% and +15.56%. Saving the 0.10 setting inside the signed checkpoint reproduced the probe's complete loss tensor byte for byte. The two-bit projection gave a further 0.24 percentage point improvement on development data. Only the lowest-perplexity sealed candidate went through the final comparison.

The selection locked the 10,000,000,000-byte limit, model digest, engine, libraries, tokenizer and development receipt before the 256-document run. The [receipt](../research/results/qwen4_ten_gb_2026_12_14.json) includes all development comparisons, paired document losses, selection and timing summaries.

## Chat on the Mac

Both checkpoints ran sequentially on the same custom Metal build on an isolated loopback port. Each received “hello” then “what is the meaning of life” with Low reasoning, seed 1, one slot, 2,048 context, batch 128 and two decode threads. Both produced reasoning and completed both answers. The second turn reused cached history.

| Follow-up | Tokens including reasoning | Decode tokens/s | End-to-end tokens/s |
| --- | ---: | ---: | ---: |
| 14.998 GB | 552 | 101.43 | 98.82 |
| 9.9997 GB | 522 | 101.68 | 98.95 |

The answers differed. This single conversation per model shows comparable speed in a short test. It does not establish a sustained speedup. Decode counts N−1 transitions over the server's decode seconds. End-to-end counts all N tokens over client wall time.

## Reproduce the trial

Use the verified 14.998 GB release for `SOURCE`, its matching tokenizer JSON for `TOKENIZER`, and the frozen C4 records root for `HELD`. Set `RUN` to a fresh output path. The model manifest SHA-256 in this run was `d018ad95b6f4f11fb7fb88c9de59dcc15a416522967f722dace1c9bc85a4b2f8`.

```sh
python -m scripts.qwen4_ten_frequency --train-prefix "$HELD/train/shard-prefix.bin" \
  --tokenizer "$TOKENIZER" --backbone "$SOURCE/backbone.gguf" --output "$RUN"
VECLIB_MAXIMUM_THREADS=1 python -m scripts.qwen4_sparse_ple --source "$SOURCE" \
  --frequency "$RUN/frequency.u32" --output "$RUN/projected" \
  --encoding binary --share 0.48 --power 2 --fallback projected --amplitude 0.10
PIN=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$RUN/projected.lock.json")
python -m scripts.qwen4_hybrid verify --model "$RUN/projected" --digest "$PIN"
python -m scripts.build_qwen4_server --metal-chat-low --output "$RUN/runtime"
python -m scripts.qwen4_hybrid serve --model "$RUN/projected" --digest "$PIN" \
  --server "$RUN/runtime/build/bin/llama-server" --port 8117 \
  --alias rotquant-qwen4-35b-a3b-hybrid --decode-threads 2 --reasoning-budget 512
```

The measured build reused compiled objects for unchanged files. The 22 relevant source and patch outputs matched a fresh preparation of llama.cpp revision `17252c769a63c1cb650ce98ae309cf4de0da7778`. The sparse format needs the updated native headers. The previous chat service continues using the original release.
