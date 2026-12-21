# Muse Glimmer 1.5 30B at 11.5 GB on Apple Metal

The saved text checkpoint fits in **11,499,843,869 bytes**. Its 4,911-byte
manifest brings the pair to **11,499,848,780 bytes**, 151,220 bytes below
the decimal 11.5 GB budget. Across 160 fresh multilingual passages,
perplexity rose **0.88%** and the model matched **4,904 of 5,120** teacher
top choices. Each of the two independent panels cleared the 2% threshold
including its one-sided 95% upper bound.

The [reference](../recipes/muse-glimmer-1.5-30b-ud-q4.json) is Unsloth's
15,686,273,120-byte UD-Q4_K_XL text GGUF. The weight file saves 4.186 GB
(26.69%) against this quantised teacher. A BF16 comparison remains open.
The measurements cover text weights and tokenizer. Vision, KV state and
inference scratch space are outside the file budget.

## Try the saved checkpoint

Run from the project root on the Mac with the project's evaluation environment
and Homebrew llama.cpp. Keep `model.rqmx` and `model.json` together. The
RotQuant Metal reader consumes this format directly. Stock llama.cpp expects
a GGUF file.

```bash
py=.venv/bin/python
model=runs/glimmer-115-PtyFFeNN/mild
"$py" -B -m scripts.glimmer_chat "$model" \
    "Explain Rayleigh scattering in two sentences." --limit 144
```

Pass multiple quoted prompts to reuse the weight cache for independent
requests. The command uses Glimmer's embedded template, low reasoning and
greedy sampling. It prints the final reply. The total input and generated
context is limited to 2,048 positions by this decoder.

## Fresh multilingual quality

| Panel | Passages | Q4 PPL | RotQuant PPL | Change | Upper 95% | Top-1 agreement | Forward KL, nats |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 80 | 9.4814 | 9.5288 | +0.500% | +1.112% | 95.74% | 0.010785 |
| B | 80 | 9.0482 | 9.1626 | +1.264% | +1.803% | 95.82% | 0.010539 |
| Pooled | 160 | 9.2623 | 9.3439 | **+0.881%** | **+1.288%** | **95.78%** | **0.010662** |

We scored the text passages from a [pinned Belebele revision](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b).
All eight languages shared the same 488 source links. Each passage link
appears only once across the 32 calibration, 32 development and 160
confirmation documents, including translations. The [lock](../research/results/glimmer_multilingual_2026_12_20/lock.json)
pins the model, data and evaluation code. The [reservation](../research/results/glimmer_multilingual_2026_12_20/reservation.json)
recorded zero overlap with the experiment ledger before scoring. Freshness
applies to RotQuant experiments. Pretraining exposure is unknown.

Each panel contained ten passages per language. Each document started with
a fresh context and contributed the last 32 predictions in a 64-token prefix
including BOS. We used full-vocabulary next-token losses, teacher-to-student
KL and greedy agreement. The [scores](../research/results/glimmer_multilingual_2026_12_20/scores.json)
include per-document values. Relative perplexity is 100 times the exponential
of the mean paired loss difference minus 100. The one-sided upper limits use
2,000 paired document bootstrap samples with seed 17. The pooled two-sided
95% interval is +0.40% to +1.36%. This evaluation measures passage
perplexity. Multiple-choice accuracy and long-context quality remain untested.

| Language | Q4 PPL | RotQuant PPL | Change | Upper 95% | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| English | 10.9380 | 11.0191 | +0.74% | +1.77% | 97.34% |
| Spanish | 10.0316 | 10.1512 | +1.19% | +2.41% | 96.09% |
| French | 6.7434 | 6.8055 | +0.92% | +1.86% | 95.47% |
| Hindi | 7.1182 | 7.1430 | +0.35% | +1.59% | 96.25% |
| Arabic | 8.3898 | 8.4573 | +0.80% | +2.45% | 95.47% |
| Russian | 8.0687 | 8.1476 | +0.98% | +2.15% | 96.09% |
| Simplified Chinese | 14.7051 | 14.9144 | +1.42% | +2.43% | 94.84% |
| Japanese | 10.3312 | 10.3977 | +0.64% | +1.74% | 94.69% |

Every language point estimate was below 2%. With just 20 documents per
language, Spanish, Arabic, Russian and Chinese still have upper bounds above
2%. These are exploratory slices of the two panels. The next language-specific
confirmation should use additional independent sources and a frozen model.

## How the model reached the budget

The [previous 11.997 GB experiment](glimmer_metal_2026_12_20.md) used
technical text. Its scores are on a different corpus. The new checkpoint
saves a further **497,234,054 bytes**. It retains rANS entropy coding,
48-bit metadata for the protected attention gates and 18-bit metadata per
256 weights elsewhere. The evaluator verified bit-identical reconstructed
attention gates in all 52 layers. The quantisation steps are lossy.

* Pair adjacent Q4 codes for embedding and output rows with IDs 73,728
  through 196,607. Those IDs covered 16.42% of the multilingual input tokens.
* Rank the two feed-forward projections jointly within each layer using
  teacher activations, the local SwiGLU derivative, row norms and downstream
  projection energy. Pair only the least sensitive rows. Each pair shares
  a midpoint reconstruction with a 0.98 scale adjustment.
* Adapt the count for the remaining layers to measured packet sizes.
  The final [masks](../research/results/glimmer_multilingual_2026_12_20/masks.json)
  select 516,823 feed-forward gate rows and 100,585 up rows out of 1,038,336
  each. These feed-forward gates are distinct from the protected attention
  gates. The file includes all 259,584 mask bytes.

The [development screen](../research/results/glimmer_multilingual_2026_12_20/screen.json)
used original block metadata to compare a vocabulary-only control and
three allocations. The selected allocation had the highest agreement
(94.63%) and lowest KL (0.01281) among the three smaller candidates.
Its development estimate of −0.47% PPL became +0.88% on the packed
checkpoint and fresh data. Only the latter measures the final artifact.

## Metal speed on the 64 GiB M5 Max

The fast path unpacks the rANS streams once into 4-bit codes plus two FP32
coefficients per block. The resident weights occupy **14,802,731,008 bytes**.
The driver reported 17.47 GB allocated after the paired chat run, including
allocator overhead and other GPU buffers. This is an end measurement.
Peak memory was not measured. Batched prompt processing temporarily expands
individual matrices for GEMM. Direct streaming remains available for the
smaller footprint.

| Decode path | Timed tokens | Tokens/s |
|---|---:|---:|
| Stream files, verify packets and run rANS GEMV each step | 3 | 0.13 |
| Cache 4-bit weights, rebuild attention state | 64 | 9.39 |
| Reuse rotated local keys, fuse attention and SwiGLU | 64 | 15.67 |
| Incremental control in the alternating comparison | 256 | 17.05 |
| Group projections and fuse residual normalisation in that comparison | 256 | **18.21** |

The [first run](../research/results/glimmer_multilingual_2026_12_20/speed.json)
used a two-token “Hello” prompt. The direct path includes disk access,
hashing, GPU transfer and stream validation. Cached rates exclude setup
and prompt processing. All paths matched the direct prefix. The
[paired test](../research/results/glimmer_multilingual_2026_12_20/grouped.json)
alternated order for four 64-step pairs after warmup on the same resident
weights. Grouping Q/K/V/attention-gate and feed-forward gate/up projections
improved throughput **6.76%** overall and won all four pairs. All greedy
outputs matched. Maximum relative logit L2 error in these pairs was
below 0.000001. Rates use total timed tokens divided by total decode time.

### Two real text chats

| Prompt | Generated tokens | Serial first token | Batched first token | Serial decode | Batched decode |
|---|---:|---:|---:|---:|---:|
| English, capital of France | 29 | 7.23 s | 2.64 s | 21.96 t/s | 20.79 t/s |
| Spanish, why the sky looks blue | 119 | 7.61 s | 1.72 s | 21.06 t/s | 22.68 t/s |

Both prompts were 165 tokens after applying the template. The [paired run](../research/results/glimmer_multilingual_2026_12_20/batch.json)
reversed the order for the second request. Both methods returned identical
token hashes and stopped normally. The English reply was “Paris” and the
Spanish reply explained Rayleigh scattering in two sentences. First-token
time starts with resident weights and includes prompt computation. It ends
at the first generated token, which can precede visible answer text. Reading
and verifying the file, tokenising both prompts and preparing the cache took
22.41 seconds once. Decode rates count all generated tokens after the first,
including reasoning and the stop token.

The [earlier serial run](../research/results/glimmer_multilingual_2026_12_20/chat.json)
measured 16.56 and 16.43 tokens/s under different system load. The consistent
gain from batching is lower prompt latency. Two short chats provide limited
evidence for sustained performance.

## Reproduce

The [manifest](../research/results/glimmer_multilingual_2026_12_20/model.json)
identifies the file by SHA-256
`18ea277fcd60918898116fd209cd646895a31483f978e340b2b5d3ca5b4ad8b2`.
The local run is `runs/glimmer-115-PtyFFeNN`. The temporary Q4 staging
shards were verified and removed after evaluation, reclaiming 15.686 GB.
Earlier runs, their ledger entries and all benchmark results remain intact.

```bash
py=.venv/bin/python
results=research/results/glimmer_multilingual_2026_12_20
model=runs/glimmer-115-PtyFFeNN/mild
"$py" -B -m scripts.glimmer_verify "$results"
"$py" -B -m scripts.glimmer_verify "$results" --ledger --checkpoint "$model/model.rqmx"
```

The first check works from saved receipts. The second requires the original
`runs/holdouts.sqlite3` and local weights. To reconstruct the model, use
a new workspace with at least 34 GB available plus room for system swap.
The frozen recipe checks the final digest. Rebuilding downloads the pinned
teacher and leaves its temporary staging shards in the new workspace.

```bash
root=$(mktemp -d runs/glimmer-115-XXXXXXXX)
"$py" -B -m scripts.glimmer_cache "$root"
"$py" -B -m scripts.glimmer_mixed "$root" "$root/mild" --cut 73728 --frozen "$results/masks.json"
"$py" -B -m scripts.glimmer_speed "$root/mild" "$root/speed.json" --direct 3 --cached 64
"$py" -B -m scripts.glimmer_grouped "$root/mild" "$root/grouped.json" --steps 64 --repeats 4
"$py" -B -m scripts.glimmer_chat "$root/mild" \
    "What is the capital of France? Reply with just the city." \
    "Explica en dos frases por qué el cielo se ve azul." \
    --limit 144 --prefill compare --report "$root/batch.json"
```

For another independent search, start with a fresh staging directory
after `glimmer_cache` and retain the original ledger. The following steps
consume new documents. Stop on exhaustion.

```bash
"$py" -B -m scripts.glimmer_languages "$root"
"$py" -B -m scripts.glimmer_select "$root"
"$py" -B -m scripts.glimmer_screen "$root"
# Review the development screen before freezing the policy.
"$py" -B -m scripts.glimmer_mixed "$root" "$root/selected" --cut 73728
"$py" -B -m scripts.glimmer_confirm "$root" "$root/selected" "$root/held"
```
