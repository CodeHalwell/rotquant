# Muse Glimmer 1.5 30B on Metal

20 December 2026 • Apple M5 Max • text inference

The new `uniform-four` chat default for `RQGLM3D` reached **24.61 tokens/s**
over 512 decode steps and **22.36 tokens/s** on a 512-token story. The
previous native mixed-width path on this same file reached 12.16 and
11.71 respectively. The faster cache is **5.67×** as fast in the
sustained test as the 4.34 tokens/s low-memory entropy path. The 36
tokens/s goal remains open. See the replay under load below for how
much speed varied.

```bash
.venv/bin/python -B -m scripts.glimmer_chat runs/glimmer-budget-cabggbRJ/model \
    "Explain why the sky is blue." --limit 96
```

Earlier model formats keep their original default. Choose
`--backend uniform-four --prefill batch` to request the fast path
explicitly on this model.

## Faster Metal chat

The fastest full-length run used **four output rows per SIMD group**.
The loader decodes the weight streams once and zero-extends each 3-bit
index into a 4-bit slot. It preserves each scale and bias as a pair of
32-bit floats. The [kernel](../native/glimmer_uniform.metal) reuses an
activation load and its sum across four rows. Every group then reads
fixed-width words directly. This trades about 3.35 GB more cached data
for avoiding an entropy decode on each generated token. The weights on
disk are identical across these runs.

The [native results](../research/results/glimmer_budget_2026_12_20/native)
use batch one on this Mac. The short chat produced 29 tokens including
the stop token. The story ran to a 512-token limit. Both used the model's
low-reasoning chat template and batched prompt processing. Chat rates
exclude the first prediction and divide the remaining token count by
elapsed decode time. The separate sustained test starts with a two-token
prompt and times 512 additional greedy predictions. Timings include
logit transfer and token selection.

| Backend | Cache load (s) | 512 steps (t/s) | Short (t/s) | Story (t/s) | Last 128 story (t/s) | Story first token (s) | Decode (GB) | All phases (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arena` | 13.75 | 12.16 | 12.66 | 11.71 | 10.90 | 2.42 | 12.751 | 13.926 |
| `uniform` | 11.54 | 20.40 | 23.71 | 19.67 | 18.74 | 2.37 | 14.647 | 15.788 |
| `uniform-four` | 10.53 | 24.61 | 28.75 | 22.36 | 21.25 | 1.83 | 14.647 | 15.788 |
| `uniform-four-split` | 13.46 | 20.84 | 24.71 | 20.04 | 18.97 | 3.38 | 14.647 | 15.788 |

Cache load starts after reading and validating the file and tokenising
the inputs. First-token time starts with the loaded session. GB is
decimal. The memory columns give the maximum sampled driver allocation
during the decode loop and across all measured phases respectively.

The 14.105 GB cache took **14.647 GB** of sampled Metal memory in
the sustained loop and reached **15.788 GB** with batched prefill.
All four native runs matched 513 greedy predictions and the short-chat
token hash from entropy decode. Both chat hashes matched the native
mixed-width control, including the 512-token story. This verifies those
outputs. The full holdout evaluation used the checkpoint evaluator.

### CLI replay under load

The [default CLI run](../research/results/glimmer_budget_2026_12_20/native/default-chat.json)
selected `uniform-four` and reproduced the story token for token.
A separate build was running, with up to 17 Rust compiler processes
observed. The replay averaged **12.08 tokens/s** and took 10.20 seconds
to the first token after loading. The measured load and tokenisation
time was 27.58 seconds.

The [next CLI replay](../research/results/glimmer_budget_2026_12_20/native/recheck-chat.json)
started and finished with no Rust compiler processes, although some
resumed during the run. Load and tokenisation took 22.17 seconds and
the first token took another 7.29 seconds. The same 512-token response
averaged **20.39 tokens/s**. Both replays matched the original story
hash. These timings show variation under actual use. They do not isolate
the effect of the build.

### What changed in the kernel

Each comparison alternated the order every 32 steps. All four variants
within a comparison shared the same weights, used independent KV states
and saw identical token histories. Every predicted token had to match.
The first two comparisons used 128 steps per variant, the last two used
256. Relative L2 differences refer to the logits against that comparison's
control. The short runs guide selection, while the longer runs above
measure chat speed.

| Comparison | Kernel | Tokens/s | 32-step blocks faster than control | Max relative L2 |
|---|---|---:|---:|---:|
| adaptive | `arena64` | 16.37 | Control | 0 |
| adaptive | `adaptive` | 16.15 | 2 / 4 | 0 |
| adaptive | `adaptive-dot` | 16.76 | 3 / 4 | 7.68e-7 |
| adaptive | `adaptive-split` | 16.27 | 3 / 4 | 4.90e-7 |
| uniform | `uniform` | 24.50 | Control | 0 |
| uniform | `uniform-two` | 23.45 | 3 / 4 | 0 |
| uniform | `uniform-four` | 25.26 | 3 / 4 | 0 |
| uniform | `uniform-four-bytes` | 23.06 | 1 / 4 | 0 |
| parallel | `uniform-four` | 24.62 | Control | 0 |
| parallel | `uniform-split` | 22.11 | 3 / 8 | 1.17e-6 |
| parallel | `uniform-two-split` | 23.85 | 2 / 8 | 1.17e-6 |
| parallel | `uniform-four-split` | 25.05 | 5 / 8 | 1.17e-6 |
| masks | `uniform-four-split` | 23.43 | Control | 0 |
| masks | `masked` | 22.09 | 3 / 8 | 0 |
| masks | `masked-two` | 22.29 | 3 / 8 | 0 |
| masks | `masked-wide` | 22.00 | 4 / 8 | 0 |

The four-row kernel beat the original fixed-width implementation in
three of four 32-step comparisons, with identical logits. Splitting
attention over eight groups helped late in the paired test. In the last
64 steps the rate rose from 22.27 to 24.54 tokens/s. The standalone
split test ran alongside a CPU build and was slower. Leaving weight
bits in place and scaling the input by inverse powers of two also
lost to the four-row split control, including with 128 projection threads.

### How much faster could it go?

The [stream measurement](../research/results/glimmer_budget_2026_12_20/native/stream.json)
read a 1 GiB buffer 16 times per round, with nine timed rounds after
warmup. A Metal sum matched the host checksum in every round. The
median was **369.43 GB/s**, with a fastest round of **393.86 GB/s**.
The [second run](../research/results/glimmer_budget_2026_12_20/native/stream-recheck.json)
measured **433.32 GB/s** median and **492.13 GB/s** fastest. This
workload cannot establish the hardware's maximum bandwidth.

Reading the 14.105 GB cache once per token would require roughly
**508 GB/s** at 36 tokens/s, before attention and other work.
The next speed experiment should reduce bytes read per accepted token.
One approach is to pack groups with matching precision together at load
time and run separate fixed-stride inner loops for 3-bit and 4-bit
data. Compare against the four-row kernel with the same input order
and check the outputs before timing full chats.

## Checkpoint and quality

The model fits in **10,999,469,171 bytes** including its manifest.
It saves 4,686,803,949 bytes (29.88%) against the
[pinned Unsloth UD-Q4_K_XL text model](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/2f2d818a542e31d00203291df69713c8fbbf11bf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf).
All quality differences below are relative to that Q4 model. This experiment
did not measure BF16 or vision quality.

**The pooled 95% upper bound passed. The two-panel requirement remains open.**
On 512 fresh articles, perplexity increased 1.52% with an upper bound
of 1.86%. Panel A cleared the limit. Panel B's estimate was below 2%
but its upper bound was 2.51%. Keep the earlier models and results.

## Fresh multilingual evaluation

| Sample | Articles | Q4 PPL | RotQuant PPL | Change | Upper 95% | Top-1 | Teacher KL (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 256 | 6.2188 | 6.2875 | +1.11% | +1.52% | 93.87% | 0.02225 |
| B | 256 | 5.6407 | 5.7502 | +1.94% | +2.51% | 93.36% | 0.02664 |
| Combined | 512 | 5.9227 | 6.0128 | +1.52% | +1.86% | 93.62% | 0.02444 |

The pooled two-sided 95% interval was +1.10% to +1.95%. The decision uses the one-sided bound on each panel. The KL calculation includes all 202,048 logits.

| Sample | Articles | Q4 PPL | RotQuant PPL | Change | Upper 95% | Top-1 | Teacher KL (nats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| English | 64 | 6.1153 | 6.2002 | +1.39% | +2.63% | 94.53% | 0.02537 |
| Spanish | 64 | 5.1371 | 5.1683 | +0.61% | +1.29% | 93.99% | 0.02241 |
| French | 64 | 6.0253 | 6.1303 | +1.74% | +2.67% | 93.26% | 0.02420 |
| Hindi | 64 | 5.3344 | 5.3964 | +1.16% | +1.91% | 94.92% | 0.01578 |
| Arabic | 64 | 4.6615 | 4.7896 | +2.75% | +3.92% | 92.38% | 0.03301 |
| Russian | 64 | 4.5689 | 4.6130 | +0.96% | +1.89% | 94.29% | 0.02090 |
| Chinese | 64 | 12.2245 | 12.5113 | +2.35% | +3.70% | 91.99% | 0.02981 |
| Japanese | 64 | 5.7597 | 5.8306 | +1.23% | +1.99% | 93.55% | 0.02405 |

Each panel used 32 articles in each of eight languages from different
row groups of the [pinned Wikipedia release](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa).
The [reservation](../research/results/glimmer_budget_2026_12_20/reservation.json)
covers 2,048 keys for 512 articles. It checks the source text, article
identity, title and token window against prior use. The 16 source groups
also differ from both previous Wikipedia studies. Freshness here refers
to RotQuant experiments. The teacher's training corpus is unknown.

The model starts with empty attention state for each 64-token window
and scores its final 32 tokens. Perplexity is the exponential of the mean
negative log-likelihood on 16,384 targets. Each interval uses 2,000
paired article resamples with seed 17. Each panel must independently
stay below 2% at its one-sided 95% upper bound. The per-language rows
describe smaller samples and have no separate pass criterion.

On panel B, the point increases were **4.47% for Chinese**, **3.93% for
Arabic** and **2.87% for French**. Respectively 98.1%, 100% and 96.5% of
their target tokens had 4-bit vocabulary rows. Improving coverage of the
target rows alone would miss errors from the hidden state and the rest
of the output distribution. The next useful test is to compare the
three-projection mask with the more conservative down-projection penalty
using per-language teacher KL on a larger development set. Reserve
different articles before evaluating the next selected model.

The [prior run](glimmer_allocate_2026_12_20.md) recorded +1.81% PPL,
2.23% upper, 93.55% top-1 and 0.02927 KL on different articles. The
changes in held-out metrics are descriptive. Only the development
screen below compares allocations on the same inputs.

## How the model spends 11 GB

The starting point was the [previous blockwise model](glimmer_allocate_2026_12_20.md).
It spent almost the same number of 3-bit blocks on each layer and kept all
down projections at 4 bits. This trial put a single price on reducing a
256-weight block anywhere in the 52 layers. It allowed some down blocks to
use 3-bit codes while moving other blocks back to 4 bits.

The score estimates the change in the feed-forward output from a single
block. It combines the input's squared activation, quantisation error,
the local SiLU derivative, and gain from the down projection and
post-feed-forward normalisation. The chosen policy scales the error by
both the branch and residual energies and blends in a layer-specific
scale. It uses a diagonal approximation and ignores cancellation between
blocks. All variants inherit the same frequency-based vocabulary.

### Selection on development text

Calibration used 64 previous development articles. A separate 64-article
development split supplied the same 2,048 scored positions for each
candidate. The screen simulates code changes with the original Q4 scales.
The final model uses the actual encoded scales, lookup tables and masks.

| Allocation | PPL change | Teacher KL | Top-1 agreement |
|---|---:|---:|---:|
| Previous masks | +0.908% | 0.03014 | 93.60% |
| Global gate and up | +0.382% | 0.02653 | 93.65% |
| All three projections | +0.528% | 0.02558 | 93.46% |
| Double the down penalty | +0.207% | 0.02818 | 93.02% |
| Branch and residual scaling | +0.753% | 0.02460 | 93.41% |

The [selection run](../research/results/glimmer_budget_2026_12_20/screen.json)
minimised teacher KL among challengers within 0.25 percentage points of the
control's PPL change. All four cleared the guard. The selected policy
reduced development KL by 18.4%. The conservative policy had the lowest
point estimate for PPL. The screen is too small to treat that difference
as conclusive.

The first encoding left 8,712,448 bytes unused after reserving 32,768
bytes for the manifest. The second pass restored 264,918 blocks to
4-bit codes. The new `RQGLM3D` layout stores the precision flag alongside
each scale and offset label in all three projections and removes the old
per-layer padding. It keeps the earlier vocabulary layout and padding.
The checkpoint is 10,999,463,664 bytes and its manifest adds 5,507 bytes.
The [replay mask](../research/results/glimmer_budget_2026_12_20/precision.bin)
duplicates flags already in the model and is only needed to rebuild it.

| Projection | 3-bit blocks | Total blocks |
|---|---:|---:|
| Feed-forward gate | 19,395,353 | 26,996,736 |
| Up | 11,076,214 | 26,996,736 |
| Down | 1,921,321 | 26,996,736 |

The count ranges from 373,609 to 940,393 per layer. The audit reads
the precision bits back from all 156 matrices and compares them against
the mask and packet lengths. All 52 attention gate matrices were
checked against the Q4 reference during scoring.

## Metal decoder experiments

The first tests used the previous checkpoint. Advancing two independent
streams per thread was slower on both projections. The best version took
about 2.31 ms for the gate and 2.18 ms for down, against 1.86 and 1.84 ms
with prefetch. Larger input windows, simpler extraction and counting
leading zeros produced little consistent improvement.

The [new converter](../native/glimmer_pairs.cpp) instead combines two
successive codes from the same stream into one byte. It validates the
old rANS states, builds a 256-symbol distribution per context, and
re-encodes in bounded host batches when the model loads. The scale books
and metadata are unchanged. The [Metal kernel](../native/glimmer_jump.metal)
recovers both codes from one 12-bit table lookup, cutting the number of
dependent state transitions in half. It still checks the ending state
and byte position at each restart. Converted weights stay in memory.

| Layer 0 projection on the new checkpoint | Prefetch | Two codes per lookup | Time saved |
|---|---:|---:|---:|
| Feed-forward gate | 5.70 ms | 3.67 ms | 35.7% |
| Down | 7.25 ms | 4.24 ms | 41.5% |

These are medians over 12 rotated-order trials per matrix with six blocks
per restart interval. Other GPU work was running during these screens.
Compare within each screen. Seven sampled real projections produced
[identical hashes](../research/results/glimmer_budget_2026_12_20/parity.json)
for the reconstructed FP32 weights and matrix-vector products, including
the attention gate and both vocabulary precisions.

### Whole-model measurements

The [64-step comparison](../research/results/glimmer_budget_2026_12_20/race.json)
alternated the execution order on the same model with independent KV
states and a shared copy of unchanged packets. Holding the 104 key/value
projections and 25 vocabulary output tiles in compact fixed-width form
increased throughput from **2.38 to 2.73 tokens/s** (+14.7%). Both
versions made the same greedy choices with maximum relative logit L2
error of 1.29 × 10⁻⁶. The comparison held both representations of those
129 projections for timing and used 11.42 GB of driver memory. The
standalone runs below each loaded just one representation.

The faster hybrid layout was then combined with two-code lookup.
The first version grouped converted packets into approximately 240 MiB
batches. The second version balanced larger allocations using measured
packet lengths and an 860 MiB target. Both loaded exactly 10,752,361,303
bytes of cached data. The Metal driver also accounts for buffer allocation
overhead, KV state and temporary workspaces.

| Packet batch policy | Load | 512-step decode | Short chat | First token | Decode driver | Maximum sampled |
|---|---:|---:|---:|---:|---:|---:|
| 240 MiB | 38.75 s | 4.44 t/s | 3.94 t/s | 8.46 s | 13.708 GB | 13.735 GB |
| 860 MiB | 40.09 s | 4.34 t/s | 3.57 t/s | 8.79 s | 10.939 GB | 11.000283 GB |

The [larger packet batches](../research/results/glimmer_budget_2026_12_20/balanced.json)
missed the 11 GB all-phase target by 283,136 bytes. Both policies matched
all 513 greedy predictions and the short chat output. For each policy,
all 66 recorded logit hashes matched the single-code hybrid reference
on the same inputs. Use `--backend pairs-hybrid --prefill small` to
reproduce the low-memory layout for chat. The driver numbers are sampled
allocations and exclude other applications, CPU memory and system swap.

## Reproduction

The [manifest](../research/results/glimmer_budget_2026_12_20/model.json)
identifies the standalone text checkpoint. SHA-256 of `model.rqmx` is
`e0326435f1c90763ef631a7399e8423c12179c9bf1b9a5614d0c9c14ef17db71`.
The [result directory](../research/results/glimmer_budget_2026_12_20)
contains the selected precision mask, quantisation decisions, both
encoding passes, split identities, per-document statistics, timings,
allocation samples and checksums. Source snapshots and the original
article windows stay in the local run directory.

### Check the results

The first command after setup uses the saved results. The second also
checks the local ledger, source snapshot, articles, cost arrays,
recomputed allocation, weight digest, packet lengths and encoded flags.

```bash
py=.venv/bin/python
results=research/results/glimmer_budget_2026_12_20
parent=research/results/glimmer_allocate_2026_12_20
base=runs/glimmer-allocate-byTJJ1Kf/balanced
run=runs/glimmer-budget-cabggbRJ
model="$run/model"
"$py" -B -m scripts.glimmer_budget_report "$results" --speed
"$py" -B -m scripts.glimmer_budget_report "$results" --ledger --run "$run" --speed
```

### Run on Apple Silicon

The Metal path needs MPS, a C++17 compiler and the local llama.cpp
tokenizer. The first command uses the fast default for this format. The
benchmarks write to a new directory. Run them one at a time.

```bash
"$py" -B -m scripts.glimmer_chat "$model" "Explain why the sky is blue." \
    --limit 96
out=$(mktemp -d runs/glimmer-timing-XXXXXXXX)
mkdir "$out/native"
for mode in arena uniform uniform-four uniform-four-split; do
    "$py" -B -m scripts.glimmer_sustained "$model" "$out/native" "$mode" --steps 512 --story || exit 1
done
for study in adaptive uniform parallel masks; do
    "$py" -B -m scripts.glimmer_paired "$model" "$out/native" "--$study" || exit 1
done
"$py" -B -m scripts.glimmer_stream "$out/native/stream.json"
story=$("$py" -B -c 'from scripts.glimmer_sustained import STORY; print(STORY)')
"$py" -B -m scripts.glimmer_chat "$model" "$story" --limit 512 --report "$out/native/default-chat.json"
"$py" -B -m scripts.glimmer_chat "$model" "$story" --limit 512 --report "$out/native/recheck-chat.json"
"$py" -B -m scripts.glimmer_stream "$out/native/stream-recheck.json"
for schedule in dual quad leading; do
    "$py" -B -m scripts.glimmer_entropy_order "$base" "$out/$schedule.json" "--$schedule"
done
"$py" -B -m scripts.glimmer_entropy_order "$model" "$out/pairs.json" --pairs
for op in parity race sustain balanced audit; do
    "$py" -B -m scripts.glimmer_budget_speed "$op" "$model" "$out" || exit 1
done
```

### Rebuild the weights

Use a fresh destination with about 20 GiB free for the auxiliary
tensors, packets, output and working reserve. Replay fetches missing
teacher layers into RAM. The prior model supplies the protected parts. The builder validates the inventory, compares
all packet lengths, and requires the same final digest and manifest.
The local verification replayed the allocation and read back every
precision bit. It did not build a second copy of the model.

```bash
work=$(mktemp -d runs/glimmer-replay-XXXXXXXX)
"$py" -B -m scripts.glimmer_stage "$work" "$results/cache.json"
"$py" -B -m scripts.glimmer_budget_pack "$work" "$base" "$parent" --replay "$results"
cmp "$work/model/model.json" "$model/model.json"
```

For another optimisation, add `--layers` to the staging command in a new
directory with additional room for the 52 reference layers. Run `scripts.glimmer_budget` then `scripts.glimmer_trade` with
`"$work" "${base%/balanced}" "$parent"`. Build without `--replay`.
Before confirming, use `scripts.glimmer_wiki` with a new cycle and check
the pinned groups against all earlier splits. A cycle number alone
does not guarantee disjoint groups. Keep the ledger. This study used
cycle 12 and `scripts.glimmer_confidence` on the new package once.

## Disk use

The initial cleanup removed two detached, re-downloadable Inkling
GGUF cache revisions. Hugging Face reported 28.4 GB freed. The local
`detached.json` records their pinned revisions, filenames, byte sizes
and file digests. The run released its own temporary teacher shards
after verification. The previous blockwise report reproduced byte
for byte, including its quality, speed and memory measurements.
