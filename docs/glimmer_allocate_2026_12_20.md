# Muse Glimmer 1.5 30B at 10.993 GB

20 December 2026 • Apple M5 Max • text inference

The new model averaged **+1.81% perplexity** on 512 fresh articles. Its
one-sided 95% upper bound was **+2.23%**. Neither panel passed the
requirement that the upper bound stay below 2%. Keep the
[11.5 GB checkpoint](glimmer_multilingual_2026_12_20.md) for the earlier
validated result on Belebele. That study used a different corpus.

Prefetching made the entropy decoder **23.0% faster** on matched tokens.
It sustained **2.63 tokens/s** with a maximum **10.76 GB** sampled during
decode. The 36 tokens/s objective remains open. A smaller prompt batch
reduced time to first token from 63.4 seconds to 11.1 seconds while
keeping the largest observed driver allocation below 11 GB.

The checkpoint and manifest total **10,993,236,705 bytes**, 4,693,036,415
bytes (29.92%) smaller than the
[pinned Q4 teacher](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/2f2d818a542e31d00203291df69713c8fbbf11bf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf).
All 52 attention gate matrices matched the teacher exactly. The file
format is `RQGLMB1`. The [manifest](../research/results/glimmer_allocate_2026_12_20/model.json)
records the weight file digest, parent checkpoint and per-layer precision counts.
The complete [results](../research/results/glimmer_allocate_2026_12_20)
include the document-level losses and the holdout reservation.

## Fresh multilingual evaluation

| Sample | Articles | Q4 PPL | RotQuant PPL | Change | Upper 95% | Top-1 | Teacher KL (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 256 | 6.4447 | 6.5840 | +2.16% | +2.78% | 93.13% | 0.03071 |
| B | 256 | 5.6075 | 5.6890 | +1.45% | +2.11% | 93.97% | 0.02783 |
| Combined | 512 | 6.0115 | 6.1202 | +1.81% | +2.23% | 93.55% | 0.02927 |

The pooled two-sided 95% interval was +1.29% to +2.34%. The decision uses the one-sided bound on each panel. The KL calculation includes all 202,048 logits.

| Sample | Articles | Q4 PPL | RotQuant PPL | Change | Upper 95% | Top-1 | Teacher KL (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| English | 64 | 5.6752 | 5.8539 | +3.15% | +5.15% | 93.21% | 0.03664 |
| Spanish | 64 | 5.6502 | 5.8035 | +2.71% | +3.88% | 94.58% | 0.02496 |
| French | 64 | 6.1899 | 6.3633 | +2.80% | +3.96% | 94.53% | 0.02607 |
| Hindi | 64 | 4.3326 | 4.3995 | +1.54% | +2.24% | 94.73% | 0.02017 |
| Arabic | 64 | 5.0326 | 5.0442 | +0.23% | +1.47% | 93.26% | 0.03133 |
| Russian | 64 | 4.9888 | 5.0800 | +1.83% | +3.11% | 94.14% | 0.02844 |
| Chinese | 64 | 11.4247 | 11.5441 | +1.05% | +2.16% | 91.70% | 0.03572 |
| Japanese | 64 | 6.9145 | 6.9962 | +1.18% | +2.47% | 92.24% | 0.03083 |

The first panel exceeded 2% even on its point estimate. The second
missed by 0.11 percentage points at the upper confidence bound. Top-1
agreement reached 93.55%, compared with 91.70% in the preceding study.
Those scores used different articles. Only the development comparisons
below isolate the precision change on the same text. English, Spanish
and French had the largest perplexity increases here. The higher
vocabulary coverage did not guarantee good likelihood for every language.

## What changed on development data

The [seven comparisons](../research/results/glimmer_allocate_2026_12_20/development.json)
used the same 2,048 target tokens. The first two isolate the earlier
vocabulary and feed-forward losses. The remaining rows combine them.
The screen used the teacher's scale metadata to simulate code changes.
The block screen used the previous vocabulary and approximate byte costs.
Only the separate confirmation run scored the actual packaged candidate.

| Development variant | PPL change | Upper 95% | Teacher KL | Top-1 agreement |
|---|---:|---:|---:|---:|
| Earlier vocabulary only | +0.44% | 0.88% | 0.00396 | 98.68% |
| Earlier feed-forward changes only | +2.35% | 3.63% | 0.04005 | 92.19% |
| Earlier feed-forward rows, contiguous vocabulary | +2.59% | 4.02% | 0.04405 | 92.43% |
| Earlier feed-forward rows, frequency vocabulary | +2.73% | 4.12% | 0.04382 | 92.53% |
| Joint gate and up row selection | +1.99% | 3.34% | 0.03886 | 92.97% |
| Joint row selection weighted toward worst batch | +2.02% | 3.28% | 0.03914 | 92.77% |
| **Block selection** | **+1.38%** | **2.60%** | **0.03624** | **93.55%** |

With the same frequency vocabulary, block selection reduced perplexity
by 1.31% relative to the earlier row policy on the selection set.
It won on 38 of 64 articles. The advantage varied by language. Spanish
worsened by 0.52% relative to the earlier row policy, while Russian
improved by 3.47%. Selection data had only eight articles per language.

The final encoder used 3-bit codes in 32,477,806 of 53,993,472 gate and
up blocks (60.15%). The rest use 4-bit codes. The feed-forward packets
contain 1,300,433 bytes of padding across the 52 layers. Neither precision
applies to the whole model. The size includes the tokenizer and manifest.
The [development masks](../research/results/glimmer_allocate_2026_12_20/precision.bin)
and [vocabulary mapping](../research/results/glimmer_allocate_2026_12_20/mapping.bin)
are also retained separately for rebuilding.

## Design

The starting point was the [10.993 GB Glimmer text model](glimmer_confidence_2026_12_20.md).
The teacher remained the pinned Unsloth UD-Q4_K_XL text GGUF. Its
15,686,273,120 bytes include the tokenizer. This comparison cannot establish
the difference from BF16 or the footprint of a vision-enabled application.

### Feed-forward projections

The [allocation screen](../scripts/glimmer_allocate.py) used 64 calibration
articles and 64 separate selection articles from the preceding development
split. It did not fit to the earlier holdouts. For each of the 52 layers
the search computed the error in the product of the SiLU gate and the up
projection under three choices. It paired adjacent integer codes on the
gate alone, on the up projection alone and on both. This measures cancellation
that independent gate and up rankings miss. The score incorporates the
down projection, the following normalisation weights and the magnitude of
the teacher output. Calibration omits the repeated first position.

The joint row policy sorts the marginal costs of changing one or both
inputs to each neuron. The guarded variant puts extra weight on the
worst calibration batch. The block variant scores each 256-weight group
using measured input energy and the squared error of the paired codes.
It scales these scores by neuron sensitivity and selects low-cost groups
across the two projections of the layer. This experiment kept the prior
byte budget per layer. It did not redistribute precision between layers.

The [new packet format](../native/glimmer_rans.cpp) uses one extra bit
per 256 weights to signal 3-bit or 4-bit precision. The other 18 bits
encode the scale and zero point. Two sets of 16 probability tables
separate the alphabets. The builder measures the actual rANS packet
size and, where necessary, drops additional low-cost bits to fit. It
zero-pads the remaining space so all other packets stay at their
original file offsets. A copy-on-write clone shares unchanged data on
APFS. Each precision choice is embedded in the model. The separate
[precision mask](../research/results/glimmer_allocate_2026_12_20/precision.bin)
is for replay.

The fast Metal path repacks each block into 24 or 32 words. Its
metadata stores a row start offset and a within-row offset so each
SIMD group can address both widths. The memory-constrained path keeps
entropy-coded weights resident and accumulates dot products directly
from the compressed stream.

### Spanish and Arabic

The [new vocabulary ranking](../scripts/glimmer_frequency.py) uses
3,225,867 tokens from 10,737 additional articles. Each language supplies
a normalised frequency histogram. The ranking adds a bonus for tokens
concentrated in one language, protects the first 8,192 IDs and retains
the special-token tail. It exchanged 27,996 higher-precision rows while
keeping the same row count. Input and output share a permutation.
Neither development selection nor confirmation articles contribute
to this frequency histogram.

| Higher-precision token coverage on selection | Previous | New |
|---|---:|---:|
| All eight languages | 88.35% | 98.14% |
| Spanish | 89.26% | 96.68% |
| Arabic | 90.63% | 99.22% |

Coverage measures how often the protected rows are used. It cannot
establish a change in perplexity. The previous confirmation passages
remain retired. New results on different articles cannot isolate the
effect of vocabulary changes.

### Confirmation protocol

The [source snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa)
is the same revision as before. All 16 source groups changed. A sparse
Chinese group had only 26 eligible articles, so the sampler advanced
to a larger group before scoring. Every panel has 32 articles per
language. The two panels use distinct shards per language. Article
identifiers, normalised titles, text hashes and token-window hashes are
checked against the shared ledger. This tests freshness within RotQuant.
It cannot rule out pretraining exposure or differently titled translations.

Both models start each article with a reset context and score the last
32 targets in a 64-token window. Perplexity change is 100 times the
exponential of the mean paired loss difference minus 100. The one-sided
95% upper bounds use 2,000 paired document resamples with seed 17.
Each panel must independently have a point estimate and upper bound
below 2%. Language figures are descriptive. All 52 attention gates
are checked bit for bit against the Q4 teacher.


## Metal measurements

The [decoder](../native/glimmer_jump.metal) keeps indexed rANS packets
resident. It prefetches four bytes at a time and uses a shift and a mask
to consume zero, one or two bytes per code. It checks each interval's
terminal state and cursor. A truncated or mismatched stream fails the
check. Paired dot-product and expansion tests use the C++ reference,
including rare symbols, short tails and a deliberately corrupted restart.

### Projection timings

The [first screen](../research/results/glimmer_allocate_2026_12_20/speed/micro.json)
used 8,192 by 6,656 real Q4 embedding weights with a synthetic block mask.
Each variant had 12 trials, with seven projections timed per trial. At a
six-block interval, median time fell from **8.40 ms to 6.37 ms**, or
24.2% less time for this matrix. The four-block interval measured
8.00 ms and 6.77 ms respectively.

A [second screen](../research/results/glimmer_allocate_2026_12_20/speed/schedule.json)
used two actual projections from the new checkpoint. Each cell gives
the median of 12 trials with four projections timed per trial.

| Prefetch thread order | Blocks per interval | Gate | Down |
|---|---:|---:|---:|
| Adjacent intervals in the same stripe | 6 | 8.08 ms | 7.71 ms |
| Same interval in adjacent stripes | 6 | 9.64 ms | 8.93 ms |
| Adjacent intervals in the same stripe | 7 | 8.11 ms | 8.50 ms |
| Same interval in adjacent stripes | 7 | 7.68 ms | 6.69 ms |

These screens ran while quality jobs were active. The seven-block
schedule with the best medians beat the original six-block prefetch
schedule in just 6 of 12 gate trials and 7 of 12 down trials. The
full-model test keeps the six-block interval constant to isolate
prefetching. Its timed workload is separate from these screens.

### Prompt processing

The tiled path decodes into a reusable 16 MiB buffer, consuming the
same entropy packets as single-token inference. It applies the rows
to a batch of prompt positions before reusing the buffer. This avoids
expanding the entire matrix or computing logits for every prompt token.
The serial path processes one token at a time. All driver memory figures
are samples. They exclude host-side data and cannot establish a hard
limit on peak memory.

### Full-model decode

On the [paired run](../research/results/glimmer_allocate_2026_12_20/speed/paired.json)
the original decoder averaged **2.36 tokens/s** and prefetching averaged
**2.90 tokens/s**, a **23.01% gain**. The new decoder was faster in all
64 comparisons. The two decoders used the same 10,612,840,561-byte
resident cache, separate KV states and separate table workspaces. At
each position the test alternated which decoder went first in an ABBA
pattern. Every greedy token matched. Relative L2 error in the logits was
zero at all 66 positions including the prompt.

The longer test selected the faster decoder. It started with an empty
context after warming up, encoded the two-token string `Hello` and timed
the next 512 single-token evaluations, including the logit transfer and
greedy token choice. This measures fixed-length decode throughput, not
the length of a natural chat reply. A separate chat used the model's
template and asked for the capital of France.

### Chat and sustained results

[512 timed steps](../research/results/glimmer_allocate_2026_12_20/speed/serial.json)
averaged **2.633 tokens/s**, with 64-token intervals ranging from
2.55 to 2.84 tokens/s. The largest sampled decode allocation was
**10.763 GB**. The 36 tokens/s target requires 27.8 ms per token.
The measured average was 380 ms. The faster non-entropy path in the
previous study used more than 13 GB on a different checkpoint.

| Prompt path | First token | Speedup | Chat decode | Largest driver sample |
|---|---:|---:|---:|---:|
| Serial | 63.40 s | 1.00× | 2.59 tokens/s | 10.788 GB |
| [16 MiB tile](../research/results/glimmer_allocate_2026_12_20/speed/tiles.json) | 4.45 s | 14.25× | 2.61 tokens/s | 11.797 GB |
| [8 MiB tile and smaller feed-forward batches](../research/results/glimmer_allocate_2026_12_20/speed/small.json) | 11.10 s | 5.71× | 2.95 tokens/s | **10.824 GB** |

Use `--backend prefetch --prefill small` for this prompt under the memory
target. The smaller path splits only the feed-forward input into groups
of up to 96 positions. Attention sees the entire causal prefix. All three
runs used the same 165 prompt tokens, generated the same 38 tokens and
returned “Paris”. Chat rates exclude the first token. First-token times
exclude setup, tokenization and model loading. The small prompt mode
used a separately warmed session. Its short chat rate is not a sustained
512-token measurement. Longer prompts or KV caches can consume more memory.

### What to test next

On quality, the per-layer byte budget still comes from the earlier row
policy. Test moving bytes between layers based on marginal loss per byte
on a larger development set. Compare the two vocabulary layouts with the
same packed backbone before committing the next holdouts. On speed, a
single rANS state has a serial dependency between symbols. Try interleaving
independent states and measure how the extra offsets affect resident
bytes. The current cache already occupies 10.61 GB of the 11 GB budget.
The successful prompt optimisation amortises decoding over multiple
positions. It does not provide that benefit in single-token generation.

### Disk and memory checks

Several attempts stopped on disk space before reporting a complete
timing. The final benchmark reads an existing checkpoint and writes only
small JSON receipts. It requires 20 GB of available RAM before loading,
then checks resources during loading, at each token and on each tiled
prompt layer. It stops below 7 GiB available RAM, below 3 GiB free disk
or above 256 MiB of swap growth. These limits apply to the resident
timing process. Model construction retains its 6 GiB disk reserve.
The previous checkpoint's digest and original report were rechecked.
No previous results or other projects' caches were removed.

## Reproduce the checks

Run from the repository root on the Mac in the existing Python environment.
The model directory has the manifest and the weight file. The local audit
also checks the ledger, weight file, frozen scoring sources and Wikipedia
windows. The default audit can run without the multi-gigabyte model.

```bash
py=.venv/bin/python
results=research/results/glimmer_allocate_2026_12_20
run=runs/glimmer-allocate-byTJJ1Kf
model="$run/balanced"
"$py" -B -m scripts.glimmer_allocate_report "$results" --speed
"$py" -B -m scripts.glimmer_allocate_report "$results" --speed --run "$run" --ledger
"$py" -B -m scripts.glimmer_chat "$model" "Explain why the sky is blue." \
  --backend prefetch --prefill small --limit 96
```

The Metal benchmark needs Apple Silicon, MPS and the local llama.cpp
tokenizer. These commands create new timing files. The first compares
the two thread schedules, the second compares decoders, the third
measures the selected decoder at length and the last tests small batches.

```bash
out=$(mktemp -d runs/glimmer-timing-XXXXXXXX)
"$py" -B -m scripts.glimmer_entropy_order "$model" "$out/schedule.json"
"$py" -B -m scripts.glimmer_entropy_trial paired "$model" "$out" --span 6
"$py" -B -m scripts.glimmer_entropy_trial serial "$model" "$out" --mode prefetch6 --steps 512
"$py" -B -m scripts.glimmer_entropy_trial small "$model" "$out"
```

### Rebuilding from saved choices

The packaged model is standalone. Rebuilding it with the same layout
uses the previous checkpoint, the teacher inventory and the two masks.
The following commands require more free space than was available after
the run. Keep the parent and destination on the same APFS volume. The
builder streams teacher layers into memory, compares their digests and
checks both manifests against the original records. A separate full
rebuild was not run.

```bash
work=$(mktemp -d runs/glimmer-replay-XXXXXXXX)
"$py" -B -m scripts.glimmer_stage "$work" "$results/cache.json"
"$py" -B -m scripts.glimmer_blocks "$work" runs/glimmer-confidence-mSYgzHbT/model --replay "$results"
"$py" -B -m scripts.glimmer_balanced build "$work" --replay "$results"
cmp "$work/balanced/model.json" "$model/model.json"
```

Keep the ledger and the confirmation records. Use new source groups and
new articles for any future candidate. The temporary teacher files used
for this experiment were verified by digest before removal.
