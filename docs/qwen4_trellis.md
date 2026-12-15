# Qwen4-35B-A3B under 12 GB with trellis coding

14 December 2026 · [Scores, hashes and paired document losses](../research/results/qwen4_trellis_2026_12_14.json) · [Previous 12 GB checkpoint](qwen4_twelve_gb.md) · [14.998 GB release](qwen4_14998_report.md)

The best **11,987,501,544-byte** text checkpoint scored **+1.340%** on the original English C4 evaluation and **+2.315%** on a second set. Pooling the 65,024 predictions gives **+1.826%** relative to BF16. The second set remains above the 2% target. Both are replays for this version, which includes an English vocabulary adjustment. The general chat default remains the 14.998 GB release.

## Latest expert adjustment

| Evaluation | BF16 perplexity | Previous 12 GB | Latest 12 GB | Latest change vs BF16 | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Original 256 documents | 16.3167 | 16.8054 | 16.5353 | +1.340% | −0.19% to +3.01% |
| Second 256 documents | 15.2649 | 15.9083 | 15.6182 | +2.315% | +0.92% to +3.78% |
| Pooled 512 documents | 15.7820 | 16.3507 | 16.0702 | +1.826% | +0.85% to +2.99% |

We first locked the English model below and evaluated it on the second set. After seeing that result, we tried 12 changes to the routed experts, shared experts, attention and input embeddings on the two development sets. We chose the lowest pooled development loss among adjustments that improved both sets. The winner multiplied routed output by 0.925 and shared output by 1.025. It reduced perplexity by 0.282% on the 64 calibration windows.

The [exporter](../scripts/qwen4_trellis_recover.py) folds the gains into FP16 scales for the 40 routed and 40 shared down projections. This preserves integer codes and adds no runtime operations. FP16 rounding changed pooled development perplexity from 16.5017 in the pilot to 16.5044 after export, down from 16.5849 in the English parent. We locked the exported checkpoint and scored it without pilot overrides.

Relative to its English parent, the adjustment reduced replay perplexity by **0.423%** (paired 95% interval −0.568% to −0.275%), improving 306 of 512 documents. The pooled comparison with BF16 is descriptive. A new, untouched evaluation is needed to establish generalisation below 2%. [Full replay results, development trials, hashes and overlap checks](../research/results/qwen4_trellis_balance_2026_12_14.json)

## First locked comparison on 256 new documents

| Model | Perplexity ↓ | Change vs BF16 | Paired 95% interval |
|---|---:|---:|---:|
| BF16 reference | 15.2649 | — | — |
| Previous 12 GB vector model | 15.9083 | +4.215% | +2.70% to +5.82% |
| Trellis and router scaling | 15.7453 | +3.147% | +1.74% to +4.61% |
| Trellis, router scaling and English prior | 15.6838 | +2.744% | +1.33% to +4.20% |

The new encoding and router scaling together reduced perplexity by **1.02%** compared with the previous 12 GB model. The English prior reduced it by a further **0.39%** relative to the routing-only checkpoint. The combined change versus the previous model was **−1.41%** (paired 95% interval −2.09% to −0.78%), with lower mean loss on 161 of 256 documents.

## Regression check on the original 256 documents

| Model | Perplexity ↓ | Change vs BF16 | Paired 95% interval |
|---|---:|---:|---:|
| BF16 reference | 16.3167 | — | — |
| Previous 12 GB vector model | 16.8054 | +2.995% | +1.47% to +4.66% |
| Trellis and router scaling | 16.6734 | +2.186% | +0.64% to +3.86% |
| Trellis, router scaling and English prior | 16.6063 | +1.775% | +0.24% to +3.44% |

This is the benchmark previously reported for the 10, 12 and 15 GB experiments. It is a separate replay. All comparisons use the same next-token predictions within their respective test set.

## How we chose the checkpoint

1. On 32 development documents, three projection-aware refinements improved a reconstruction metric but raised perplexity from 17.1912 to 17.3051–17.4067. Restoring source rows that were absent from the training counts reduced the gap to 1.07%. Restoring rows with at least four observations left it at 3.46%. Both interventions exceed the size cap and only diagnose where information was lost.
2. We kept every row at 17 bytes. The [encoder](../native/qwen4_trellis.cpp) selects 128 circular bits and a least-squares scale byte for each centered 128-value vector. The [decoder](../native/qwen4_trellis.h) indexes a shared 2,048-entry lookup table using each bit and the previous ten, wrapping around at the beginning. The codebook and bias live in each shard. Dynamic programming runs during compression. Inference uses shifts, lookups and multiply-adds.
3. With 10 state bits the development perplexity was 17.0294. Eight and twelve bits scored 17.1979 and 17.2563 respectively. Multiplying all 40 router matrices by 0.85 before expert selection gave 16.9215. With the same layer input a positive multiplier preserves the expert ordering while changing the combination weights. Downstream hidden states can still change the routing.
4. The optional [English prior](../scripts/qwen4_trellis_prior.py) uses counts from 4,460,494 tokens on training shard 00514. We fitted two vocabulary coefficients with a nuisance temperature on 64 training windows (8,128 targets) using the previous vector model. A train-only replay reproduced the rounded coefficients. We retained the existing temperature. For an ordinary token with training count `c`, the stored logit bias is `0.0263 * (ln(c + 0.3) - 3) - 1.2887 * (c == 0)`. Special and padding IDs have zero bias. The model incorporates these values directly into the GGUF. This changes the model's token preferences, particularly for tokens absent from English training. Multilingual, coding, reasoning and long-context quality remain unmeasured.
5. The two complete candidates scored 16.6937 without the prior and 16.5849 with it across two 32-window development sets, pooling token losses before exponentiation. The latter won on each set. We froze the primary choice, runtime and controls before scoring new test data. The full router checkpoint reproduced all 8,128 development losses exactly. All 58,291 and 59,796 preview row vectors matched the respective exported rows exactly.

## Measurement protocol

The [additional split](../scripts/qwen4_recovery_extra.py) uses fixed C4 English shard prefixes 00515 and 00516 for development and test. The new test selection checked 890 earlier documents for matching row labels, source URLs and shared 13-token spans. It rejected 743 short candidates and two with shared spans. The longest match against the earlier selected documents was nine tokens.

A separate check compared all 512 test windows with all 9,558 complete documents used to estimate the English unigram frequencies. No URL matched. One window in the second set shared a 14-token sequence with training document 297. All scores in the main tables retain this window. Omitting it leaves the first English candidate at +2.744% after rounding and changes the later expert adjustment from +2.315% to +2.312%. Model pretraining overlap is unknown.

Each test has 256 independent windows of 128 tokens, with 127 predictions per window and 32,512 paired targets. The original BF16 weights ran with streamed FP32 computation and cross entropy on a Colab Tesla T4. The compressed models ran via the custom llama.cpp Metal runtime on an Apple M5 Max. Perplexity is the exponential of the pooled mean negative log likelihood. The two-sided 95% intervals resample paired documents 2,000 times with seed 17. We kept all test documents and scored controls on the same IDs.

## Storage and local inference

| Component | Logical bytes |
|---|---:|
| Calibrated text backbone including tokenizer and routers | 9,265,292,384 |
| 160,003,584 rows × 17 bytes | 2,720,060,928 |
| 128 codebooks and means | 1,114,112 |
| Table metadata, shard headers and table manifest | 40,517 |
| Optional English output bias | 993,280 |
| Top-level manifest with expert adjustment | 323 |
| **English checkpoint with adjusted experts** | **11,987,501,544** |

The 131 files count in full even where APFS shares blocks. The text package is 9.26× smaller than 111,036,131,864 source text bytes, a reduction of 89.20% and 1.727 effective bits per original text weight. It leaves 12,498,456 bytes under the decimal 12 GB limit. The original English package is 11,987,501,535 bytes with a 314-byte manifest. The routing-only package is 11,986,508,252 bytes. All exclude binaries, the KV cache, working buffers, vision and multi-token prediction.

A two-turn chat using the Low default (512-token reasoning budget) completed both turns on an isolated local port. The expert-adjusted model reused 92 cached tokens on the follow-up and generated 858 tokens including reasoning at **89.88 decode tokens/s** or **88.40 tokens/s** over the HTTP request. The original English model generated 694 tokens at 86.16 decode tokens/s. The routing-only model generated 731 tokens at 87.77 decode tokens/s. These single exchanges check cached chat. Sustained throughput remains unmeasured. The focused suite passed 200 tests including native checks on all four exports. Ruff passed.

## Reproduction

Start from the verified 14.998 GB hybrid in `SOURCE`, the IQ4_NL second shard in `IQ4`, the pinned C4 prefix in `TRAIN_PREFIX`, and the original Qwen4 tokenizer in `TOKENIZER`. Use a fresh `RUN`. The runtime needs the trellis header and output-bias patch.

```sh
python -m scripts.qwen4_dense17 --source "$SOURCE" --iq4 "$IQ4" \
  --method trellis --state-bits 10 --workers 12 --output "$RUN/tcq"
PIN=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$RUN/tcq.lock.json")
python -m scripts.qwen4_trellis_recover --source "$RUN/tcq" --digest "$PIN" --output "$RUN/router"
python -m scripts.qwen4_trellis_recover --source "$RUN/tcq" --digest "$PIN" \
  --prefix "$TRAIN_PREFIX" --tokenizer "$TOKENIZER" --output "$RUN/english"
python -m scripts.qwen4_trellis_recover --source "$RUN/tcq" --digest "$PIN" \
  --prefix "$TRAIN_PREFIX" --tokenizer "$TOKENIZER" --balance-experts --output "$RUN/balanced"
python -m scripts.build_qwen4_server --metal-chat-low --output "$RUN/runtime"
```

Use `scripts.qwen4_recovery_extra prepare` to rebuild the split and `teacher` with the pinned CUDA source cache to generate the BF16 scores. Run `score --split dev`, then `lock --limit-bytes 12000000000`, then `score --split final` and `compare` with the frozen selection hash. For the previous evaluation use `scripts.qwen4_recovery_eval`. The [machine-readable report](../research/results/qwen4_trellis_2026_12_14.json) retains model and runtime hashes, both selection receipts, calibration and per-document results.
