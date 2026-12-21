# Glimmer at 10.993 GB on fresh multilingual articles

**Keep this model experimental.** It fit the 11 GB text budget. The
perplexity increase exceeded 2% on both fresh Wikipedia panels against
Unsloth UD-Q4_K_XL. The teacher is already quantised, and this test
does not measure BF16 fidelity.

| Sample | Q4 PPL | 11 GB PPL | Change | Upper 95% | Top-1 | KL, nats |
|---|---:|---:|---:|---:|---:|---:|
| A | 6.5402 | 6.7271 | +2.857% | +3.575% | 91.28% | 0.04547 |
| B | 6.0632 | 6.2292 | +2.738% | +3.401% | 92.11% | 0.03844 |
| Pooled | 6.2972 | 6.4734 | +2.797% | +3.291% | 91.70% | 0.04195 |
| English | 6.7275 | 6.9207 | +2.872% | +4.367% | 92.14% | 0.03603 |
| Spanish | 4.8268 | 5.1279 | +6.239% | +7.562% | 90.43% | 0.04494 |
| French | 6.0240 | 6.2088 | +3.068% | +4.109% | 92.29% | 0.03364 |
| Hindi | 5.1365 | 5.2187 | +1.599% | +2.610% | 93.85% | 0.02872 |
| Arabic | 5.6949 | 5.9532 | +4.536% | +6.382% | 91.46% | 0.05292 |
| Russian | 5.3821 | 5.4357 | +0.996% | +2.279% | 91.80% | 0.04591 |
| Simplified Chinese | 10.1068 | 10.2284 | +1.203% | +2.696% | 90.33% | 0.04916 |
| Japanese | 7.9443 | 8.1013 | +1.977% | +3.357% | 91.31% | 0.04433 |

The [document scores](../research/results/glimmer_confidence_2026_12_20/scores.json)
cover 16,384 scored predictions with 15,024 matching top choices. The
pooled two-sided interval is +2.23% to +3.40%. Spanish and Arabic had
the largest changes. Each language row uses 64 articles and 2,048
predictions. All eight language-level upper bounds exceeded 2%.

## What changed

The [previous 11 GB model](glimmer_11gb_2026_12_20.md) kept a contiguous
prefix of token IDs at the higher precision. That proved a poor proxy for
which multilingual tokens occur frequently. This trial retained the first
49,152 rows and the tail from 196,608 onward. The other rows competed for
space by calibration frequency with a preference for lower IDs. The same
permutation applies to both the input embedding and output projection.
The reader converts external token IDs to physical row numbers and restores
the original order of logits before sampling.

The [allocation results](../research/results/glimmer_confidence_2026_12_20/vocab.json)
cover two layouts. The 73,728-row option would have shifted the backbone
by 24,856 bytes with the new map. The 65,536-row layout kept the 52 layers
at their original offsets so the Mac could share the unchanged file extents
with the previous checkpoint. The resulting file includes 6,582,771 bytes
of padding. The smaller layout promoted 1,577 formerly paired rows and
demoted 9,769 previously protected rows. On 64 selection articles, the
fraction of tokens using higher-precision rows rose from 84.84% to 88.35%.
Japanese rose from 83.01% to 86.13%. English fell from 90.23% to 88.67%.
These coverage figures do not predict perplexity on their own.

| Text artifact | Bytes |
|---|---:|
| Pinned Unsloth UD-Q4_K_XL | 15,686,273,120 |
| Previous 11 GB package | 10,999,823,630 |
| RQGLMV1 weights, tokenizer and mapping | 10,993,239,961 |
| Manifest | 5,133 |
| Complete text package | **10,993,245,094** |

The new package is 29.92% smaller than the [Q4 reference](../recipes/muse-glimmer-1.5-30b-ud-q4.json).
It excludes vision, KV cache and runtime buffers. The weight file SHA-256
is `555749f8a4e7062041906d8da14bfd3ffc2caddbdb5e4d094aeb8b5b179aeabe`.
Every backbone packet matched the previous digest and offset. All 52
attention gates were checked bit for bit against Q4 during evaluation.

## Evaluation design

The [lock](../research/results/glimmer_confidence_2026_12_20/lock.json)
pins the [Wikimedia snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa)
and records source identifiers, panel membership, tokenizer, model and
scorer hashes. The study used 256 calibration articles and 64 selection
articles. Two separate panels each held 32 articles in each of eight languages.
Panel A and B used different shards in each language. The
[reservation](../research/results/glimmer_confidence_2026_12_20/reservation.json)
covered 512 documents and 2,048 fingerprints. No article ID, normalised
title, article text hash or exact token window matched the existing ledger.
This check does not exclude differently titled translations or pretraining
exposure. These are Wikipedia passages, so differences from previous
Belebele runs cannot be attributed solely to the new vocabulary allocation.

Each article starts with a reset context. Both models score the last 32
targets of the first 64 tokens using full-vocabulary FP32 logits. The same
physical vocabulary permutation is applied to teacher rows and targets.
The score is 100 times the exponential of the mean paired loss difference
minus 100. Each one-sided 95% bound uses 2,000 bootstrap samples of whole
articles with seed 17. Both individual panel estimates and upper bounds
must be below 2%. The pooled score cannot override a missed panel.

## Teacher-guided recovery

Both corrections lost on perplexity, so neither is installed in the
checkpoint. The [development comparison](../research/results/glimmer_confidence_2026_12_20/recovery.json)
used 64 calibration articles to fit residual corrections after each of
the 52 transformer blocks. It scored 2,048 predictions on the separate
64 selection articles. The Q4 teacher scored 6.7500 perplexity here.
These results are separate from confirmation.

| Correction | PPL | Change | Top-1 agreement | KL, nats |
|---|---:|---:|---:|---:|
| None | 6.9364 | +2.762% | 92.63% | 0.04387 |
| Mean shift | 7.0010 | +3.719% | 92.63% | 0.04322 |
| Gain and shift | 7.0138 | +3.908% | 92.58% | 0.04405 |

The fitter estimates the teacher minus student residual per channel,
optionally regressing it on the student activation. The gain change is
clipped to ±0.1 before damping both terms by 0.8. Position zero is
excluded from fitting and application. Each FP16 coefficient file occupies
1,384,448 bytes. A small reduction in KL with the mean shift did not
translate to better next-token likelihood.

Against the unchanged checkpoint on these same articles, the mean shift
raised perplexity by 0.93% (paired 95% interval +0.54% to +1.33%) and the
gain plus shift raised it by 1.12% (+0.71% to +1.52%). This rules out
both fitted corrections for this candidate.

## Inference on the M5 Max

No run reached 36 tokens/s with 11 GB of Metal memory. The fastest
512-step standalone test used the aligned weight buffers. A 512-token
story response with the same backend ran at 24.87 tokens/s. For a tight
memory budget, use the indexed entropy decoder with a shared error flag
and serial prompt processing. It is much slower.

| [Backend](../research/results/glimmer_confidence_2026_12_20/speed) | Steps | Decode tokens/s | Weight cache GB | Decode driver GB | After short prompt GB | Short reply tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Tuned native | 128 | 29.96 | 13.159 | 15.310 | 16.421 | 30.38 |
| Aligned native (`arena`) | 512 | 26.97 | 12.573 | 13.708 | 13.754 | 29.03 |
| Parallel attention (`split`) | 512 | 24.16 | 12.573 | 13.708 | 13.754 | 21.72 |
| Paged rANS | 16 | 1.24 | 10.496 | 11.678 | 13.846 | 1.24 |
| Indexed rANS (`jump`) | 64 | 2.23 | 10.622 | 11.913 | 14.081 | 2.11 |
| Shared flag, batched prompt | 64 | 2.26 | 10.622 | 10.755 | 14.031 | 2.12 |
| Shared flag, serial prompt | 512 | 1.87 | 10.622 | 10.822 | 10.839 | 1.70 |

The [benchmark](../scripts/glimmer_sustained.py) warmed up once, used
a two-token input of `Hello` and timed greedy batch-one continuation
including CPU logit transfer, finiteness checks and argmax. It continued
for a fixed number of steps regardless of EOS. The joint target requires
at least 512 steps with every 64-step interval at or above 36 tokens/s,
and all sampled driver allocations at or below 11 billion bytes. Decode
driver memory is the maximum of the initial, every 32nd and final samples
from the timed sequence. The short prompt column is a separate reading
after prompt processing and before releasing scratch space. All GB values
are decimal. MPS driver snapshots exclude host allocations and can miss
transient peaks. These numbers do not establish a process memory ceiling.

The short chat used a 165-token templated prompt and 36 generated tokens
including reasoning and control tokens. The visible answer was Paris.
Chat rates exclude time to the first token. Both 512-token story runs
hit their length limit with matching output hashes. The parallel attention
run generated the story at 21.18 tokens/s. The short 128-step result for
the tuned backend cannot establish sustained throughput.

### What changed on Metal

* The aligned backend packs mixed 3-bit and 4-bit codes and scale data
  into large buffers with 256-byte offsets passed to the native command
  encoder. It and the entropy decoders keep a 19,173,636-byte host index
  and fetch individual verified embedding rows from the file, retaining
  up to 32 hot rows. The tuned control keeps the whole embedding on Metal.
* The [indexed decoder](../native/glimmer_jump.metal) adds rANS state and
  byte positions every six 256-weight blocks within a stripe. Parallel
  partial dot products check the terminal state at each boundary. The
  extra indexing cost 126 MB of weight cache. Sharing one sticky error
  flag per token instead of concatenating error arrays reduced sampled
  driver allocation by 1.158 GB in the matched 64-step test.
* The [attention variant](../native/glimmer_step.metal) uses eight SIMD
  groups per query head. Each scans every eighth position and the groups
  combine their softmax numerators and denominators at a common maximum.
  In separate runs, the original aligned backend declined from 28.87 to
  25.37 tokens/s between its first and last 64 steps. Parallel attention
  declined from 28.11 to 21.64. System load varied across runs.

The [serial prompt run](../research/results/glimmer_confidence_2026_12_20/speed/serial.json)
kept all sampled phases within 10,838,818,816 bytes. The highest reading
during the 512 timed decode steps was 10,822,025,216 bytes. Processing
the prompt one token at a time avoided expanding full matrices for batched
prompt ingestion. First-token latency rose from 3.97 seconds in the
batched shared-flag run to 93.37 seconds. Across all seven tests the
short chat and every shared fixed-length greedy prefix matched exactly.

### Comparing attention at the same context lengths

In the [alternating trial](../research/results/glimmer_confidence_2026_12_20/speed/paired.json),
four decoders shared the same weights and used independent KV buffers.
Each processed the same 512 steps in 16 blocks of 32. The order rotated
so each variant went first four times. Each block began with an empty
hot embedding cache. These interleaved rates describe relative kernel
performance and are separate from single-session throughput.

| Attention | Projection threads | Tokens/s | Blocks faster than control |
|---|---:|---:|---:|
| Original | 64 | 15.88 | Control |
| Original | 128 | 15.86 | 7 of 16 |
| Parallel | 64 | **16.70** | **13 of 16** |
| Parallel | 128 | 16.69 | 12 of 16 |

Parallel attention with 64 projection threads improved throughput by
5.17% against the matched control. Every greedy token matched. The
maximum relative L2 difference in full-vocabulary logits was 0.00000739.
There was no consistent gain from doubling the projection threadgroup
width. The measured 5.17% applies only to the alternating trial. Applying
that percentage to the faster standalone run would overstate the evidence.

### What to try next

Keep the [11.5 GB checkpoint](glimmer_multilingual_2026_12_20.md) available
for quality. It passed on different passages. Before the next fresh test,
compare the two 11 GB vocabulary layouts against an unchanged backbone
on the same development articles. The frequency swap improves coverage
but has no demonstrated gain in likelihood. Rank candidate layer changes
using development perplexity along with teacher KL. For inference, the
fast weight cache alone exceeds the 11 GB budget by 1.57 GB. Further
attention work cannot close that gap. The largest opportunity is to reduce
the work per decoded weight on the entropy path.

## Run and verify

Use the existing project Python environment on Apple Silicon with MPS,
the Apple command line tools and `/opt/homebrew/bin/llama-tokenize`. The
reader needs both files in the model directory. It accepts external token
IDs and uses the source chat template. Positions are capped at 2,048,
including the prompt.

```bash
py=.venv/bin/python
results=research/results/glimmer_confidence_2026_12_20
run=runs/glimmer-confidence-mSYgzHbT
model="$run/model"
"$py" -B -m scripts.glimmer_chat "$model" "Explain how tides work." --backend arena --limit 256
"$py" -B -m scripts.glimmer_chat "$model" "What is the capital of France? Reply with just the city." \
  --backend split --projection-threads 128 --limit 48
"$py" -B -m scripts.glimmer_chat "$model" "What is the capital of France?" --backend shared --prefill serial
"$py" -B -m scripts.glimmer_confidence_report "$results"
"$py" -B -m scripts.glimmer_sustained "$results" "$results/speed" verify
"$py" -B -m scripts.glimmer_paired "$results" "$results/speed" --verify
"$py" -B -m scripts.glimmer_confidence_report "$results" --ledger \
  --checkpoint "$model/model.rqmx" --corrections "$run/recover" --run "$run"
```

To reproduce the speed measurements use fresh output paths. Run one
backend at a time. The verification command compares greedy prefixes
and the short chat across modes. Driver readings are snapshots from the
same run as each timing, and do not bound the process peak.

```bash
timing=$(mktemp -d runs/glimmer-speed-XXXXXXXX)
"$py" -B -m scripts.glimmer_sustained "$model" "$timing" arena --steps 512 --story
"$py" -B -m scripts.glimmer_sustained "$model" "$timing" split --steps 512 --story
"$py" -B -m scripts.glimmer_sustained "$model" "$timing" jump --steps 64
"$py" -B -m scripts.glimmer_sustained "$model" "$timing" paged --steps 16
"$py" -B -m scripts.glimmer_sustained "$model" "$timing" tuned --steps 128
"$py" -B -m scripts.glimmer_sustained "$model" "$timing" shared --steps 64
"$py" -B -m scripts.glimmer_sustained "$model" "$timing" serial --steps 512
"$py" -B -m scripts.glimmer_paired "$model" "$timing"
"$py" -B -m scripts.glimmer_sustained "$model" "$timing" verify
```

### Rebuild without reusing test articles

The exported file is standalone. Its efficient rebuild uses the previous
[11 GB package](glimmer_11gb_2026_12_20.md) and the saved 24,576-byte
[row mask](../research/results/glimmer_confidence_2026_12_20/mapping.bin).
The staging command retrieves only the pinned Q4 header, vocabulary and
output norm. A replay verifies the original parent SHA-256 and final
manifest. Keep both directories on the same APFS volume for a shared
copy of the unchanged transformer layers.

```bash
work=$(mktemp -d runs/glimmer-vocab-XXXXXXXX)
"$py" -B -m scripts.glimmer_stage "$work" "$results/cache.json"
"$py" -B -m scripts.glimmer_vocab "$work" runs/glimmer-110-CxLJMEZK/model --replay "$results"
"$py" -B -m scripts.glimmer_confidence_report "$results" --checkpoint "$work/model/model.rqmx"
```

The local research run kept previous models and results. Temporary Q4
shards were removed after verifying their individual digests. For new
experiments keep the ledger, reserve new article IDs and use additional
row groups if the current groups are exhausted. Never rerun these
confirmation documents as fresh data.
