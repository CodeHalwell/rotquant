# Qwen4-35B-A3B · Fresh holdout evaluation

On 15 December 2026 the **15 GB** release cleared the predefined +2% limit by 0.0057 percentage points at the one-sided upper bound. The **12 GB** result remains unconfirmed. Both packages had higher perplexity than BF16 on these fresh samples. Each release uses its own English C4 documents and BF16 reference. Compare each row with its paired teacher or control.

| Release | GB | Compression | Bits/weight | BF16 PPL | Release PPL | Δ PPL % [95% CI] | Upper 95% | <2% gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 GB | 11.994 | 9.26× | 1.728 | 15.5037 | 15.7331 | +1.480 [+0.384, +2.550] | +2.359% | **Unconfirmed** |
| 15 GB | 14.998 | 7.40× | 2.161 | 16.4280 | 16.6354 | +1.262 [+0.412, +2.132] | +1.994% | **Pass** |

The gate requires both the observed increase and its one-sided 95% upper bound to be strictly below 2%. A failed gate means this test did not confirm that target. Brackets show two-sided 95% intervals. Negative changes mean lower perplexity.

Decimal GB includes the complete text package. Compression uses the original 111.036 GB of text tensors. Effective bits per weight include the n-gram table in the 55.518 billion text weights. Vision, multi-token prediction and serving buffers are excluded.

## Why the scores changed

The earlier and current receipts match on package size and manifest SHA-256 for both releases. Both evaluations use 127 predictions per document and calculate perplexity by exponentiating the mean next-token loss. KL and top-1 are separate measurements. Neither changes the perplexity calculation.

| Checkpoint and execution | Documents | BF16 PPL | Release PPL | Change vs BF16 | Documents with lower release PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| [12 GB earlier, T4](../research/results/qwen4_blind_2026_12_14.json) | 512 | 15.2053 | 15.5057 | +1.975% | 238/512 (46.5%) |
| 12 GB fresh, T4 | 512 | 15.5037 | 15.7331 | +1.480% | 234/512 (45.7%) |
| [15 GB earlier, Metal](../research/results/qwen4_metal_recovery_2026_12_14.json) | 256 | 16.3167 | 16.2570 | −0.366% | 134/256 (52.3%) |
| 15 GB fresh, T4 | 512 | 16.4280 | 16.6354 | +1.262% | 220/512 (43.0%) |

**12 GB.** Raw perplexity increased 1.47%, but the teacher’s increased 1.96% on the new documents. The relative gap narrowed by 0.496 percentage points. The old headline used the point estimate alone. Applying the new one-sided rule to the old losses also leaves the target unconfirmed. The earlier [same-window Mac and T4 replay](qwen4_blind.md) differed by just 0.0017 percentage points for this package.

**15 GB.** The relative gap widened by 1.628 percentage points. On the earlier documents 24 of 256 windows (9.4%) were at least 10% worse than BF16. On the new ones 95 of 512 (18.6%) were. The earlier interval included zero, so the small apparent advantage was uncertain. Both the documents and the execution of the compressed model changed. The earlier result used the native Metal server. This run used streamed FP32 replay on the T4. Replaying the identical token windows on both runtimes would isolate the execution difference. The 12 GB comparison cannot establish runtime parity for the 15 GB encoding.

As an exploratory check, independently resampling the earlier and fresh document sets gives 95% intervals for the shift of **−2.04 to +1.02 percentage points** for 12 GB and **+0.16 to +3.11** for 15 GB. For each release, initialise NumPy’s default generator with seed 17. Draw 20,000 samples with replacement at each set’s original size, earlier first. For each draw compute `100 * expm1(mean(release_nll - teacher_nll))` with teacher and release paired within each document. Subtract each earlier draw from its fresh counterpart and take the 2.5th and 97.5th percentiles. This describes sampling variation within the available documents. It cannot attribute the observed difference to a specific cause or qualify another checkpoint.

### Decoder spot check

On the Mac, the [native C++ n-gram decoder](../native/qwen4_llama.h) and [streamed lookup](../scripts/qwen4_hybrid_teacher.py) produced identical FP32 values on **24 rows** from the published 15 GB package. All 3,072 values matched bit for bit. The check verified the package, table and sampled shard hashes and used local rows 0, 1, 127, 4099, 314159, 625014, 1250026 and 1250027 in shards 0 (2-bit), 5 (3-bit) and 77 (ternary). This checks reconstruction at specified addresses. It does not check which addresses the model chooses, expert routing or backbone arithmetic.

## Paired controls

| Release · control | Control PPL | Control vs BF16 % [95% CI] | Release vs control % [95% CI] |
| --- | ---: | ---: | ---: |
| 12 GB · Without output calibration | 15.8998 | +2.555 [+1.436, +3.645] | -1.049 [-1.145, -0.956] |
| 12 GB · Stock Unsloth UD-IQ1_S | 15.4937 | -0.065 [-0.847, +0.671] | +1.545 [+0.784, +2.347] |
| 15 GB · Without output calibration | 16.7060 | +1.692 [+0.851, +2.552] | -0.423 [-0.498, -0.342] |
| 15 GB · Stock Unsloth UD-IQ1_S | 16.4866 | +0.357 [-0.482, +1.164] | +0.902 [+0.524, +1.283] |

The first control restores the original output projection and removes output corrections while retaining internal model changes. The stock control uses the original UD-IQ1_S weights and IQ4_NL table. Each comparison uses the same document windows.

Output calibration reduced perplexity by 1.049% for 12 GB and 0.423% for 15 GB relative to the corresponding uncalibrated model. Both uncalibrated controls missed the gate. Relative to the 21.272 GB stock control the packages saved 43.6% and 29.5% of storage, respectively, at the cost of higher perplexity on each matched sample.

## Agreement with the teacher

| Release · variant | Teacher KL, nats [95% CI] | Top-1 agreement [95% CI] |
| --- | ---: | ---: |
| 12 GB · Deployed | 0.31113 [0.29758, 0.32446] | 73.88% [73.35%, 74.40%] |
| 12 GB · Without output calibration | 0.30523 [0.29165, 0.31872] | 74.09% [73.54%, 74.61%] |
| 12 GB · Stock Unsloth UD-IQ1_S | 0.24578 [0.23674, 0.25507] | 76.03% [75.52%, 76.51%] |
| 15 GB · Deployed | 0.26926 [0.25973, 0.27898] | 75.16% [74.63%, 75.63%] |
| 15 GB · Without output calibration | 0.26300 [0.25362, 0.27280] | 75.13% [74.60%, 75.59%] |
| 15 GB · Stock Unsloth UD-IQ1_S | 0.24698 [0.23902, 0.25575] | 75.75% [75.25%, 76.22%] |

KL uses the teacher’s 64 most probable tokens and one tail bucket, giving a lower bound on full-vocabulary KL. Top-1 compares full-vocabulary argmax IDs.

Calibration improved perplexity but increased KL on both packages. In the 12 GB sample, 11,598 of the 65,024 teacher predictions (17.84%) had a gap of at most five percentage points between the most probable two tokens. In the 15 GB sample the count was 11,854 (18.23%). A small change in their order counts as a full disagreement. The [student experiment](qwen4_student_distillation.md) therefore uses full-vocabulary KL for fitting, checks top-1 agreement and perplexity on development data, and keeps these two fresh samples out of selection.

## Teacher-forced evaluation throughput

| Release · pass | Seconds | Targets/s | Peak PyTorch GiB |
| --- | ---: | ---: | ---: |
| 12 GB · BF16 teacher | 1411.0 | 46.08 | 7.90 |
| 12 GB · Deployed | 855.7 | 75.99 | 7.90 |
| 15 GB · BF16 teacher | 1417.0 | 45.89 | 7.90 |
| 15 GB · Deployed | 897.0 | 72.49 | 7.90 |

Timings include model setup, replay and logit metrics. Candidate timings exclude controls. Chat generation speed requires a separate benchmark.

## Procedure and receipts

The [evaluation code](https://github.com/CodeHalwell/rotquant/tree/e2b9bb345911c98b59a1cbeada5dd13d97ef1054) ran the [fidelity recipe](qwen4_fidelity.md) with both controls. The local audit checked the frozen inputs, teacher tensor hashes, per-document scores and paired intervals against the SQLite ledger. All 2,048 URL and token-window reservations matched. The samples shared zero URLs, windows or 13-token spans. The audit used recorded candidate and control losses rather than recomputing their logits.

[12 GB results](../research/results/qwen4_fidelity_12gb_2026_12_15.json) · [15 GB results](../research/results/qwen4_fidelity_15gb_2026_12_15.json) · [Historical and fresh results](catalogue_fresh_2026_12_15/README.md)

Each frozen release was evaluated on 512 windows of 128 tokens, giving 65,024 next-token targets. The protocol excludes earlier URLs and overlapping 13-token spans, then checks document and window reservations. The BF16 source runs an FP32 forward pass. PPL is the exponential of mean next-token loss. Paired intervals resample documents 2,000 times with seed 17. Freshness covers tracked experiments. Pretraining overlap is unknown.

- **12 GB** · 11,994,454,509 bytes · `en/c4-train.00517-of-01024.json.gz` · streamed FP32 replay · teacher on Tesla T4 with PyTorch 2.14.1+cu130 · report SHA-256 `c292374b048f11daf6d23fd8ea3432bf9e5cbb32e89137b10a99daf58ba3949a`
- **15 GB** · 14,998,010,288 bytes · `en/c4-train.00518-of-01024.json.gz` · streamed FP32 replay · teacher on Tesla T4 with PyTorch 2.14.1+cu130 · report SHA-256 `bfd59b1632cdd424ef99fdcfb68c346666d368fa2d5da8222e5bee2c1e8de912`
