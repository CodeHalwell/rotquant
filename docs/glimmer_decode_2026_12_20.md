# Glimmer Metal decoding and RotQuant KV

20 December 2026 • Apple M5 Max • 52 layers • one conversation at a time

**The fastest setting in the paired run averaged 22.20 tokens/s.
Sustained 36 tokens/s remains open.** Eight-bit KV plus four-position
speculative decoding gained 22.3% against the paired FP32 serial
baseline of 18.15 tokens/s. The best single chat reached 27.22 on
editing. The same-weight FP32 control in a separate earlier run
averaged 22.40 tokens/s. Compare settings within the paired run
because system load varied.

A [fresh process](../research/results/glimmer_decode_2026_12_20/replay.json)
repeated the combined setting at **20.82 tokens/s** across the same
four prompts. It reached 20.29 on the story, 19.60 on code, 19.93 on
advice and 25.71 on editing. All four output token hashes matched
the serial eight-bit KV run. At a given KV precision, switching
speculation on preserved all tested outputs. The lossy KV setting
itself changed two of the four outputs, so it remains opt-in.

## Running a chat

On an MPS Mac with the project environment, local tokenizer and the
[11 GB text model](glimmer_budget_2026_12_20.md), run

```bash
.venv/bin/python -B -m scripts.glimmer_chat runs/glimmer-budget-cabggbRJ/model \
    "Write a FastAPI gateway for my local server." --limit 384 \
    --speculate 4 --kv-bits 8
```

For the FP32 reference outputs keep `--speculate 4` and omit
`--kv-bits 8`. Omitting both flags keeps the previous serial behaviour.
The cache is session-local. Each positional prompt starts a new
conversation. These options target Glimmer's native Metal CLI. They do
not change other model families or the llama.cpp server.

The verifier checks up to four positions including the current token,
with a minimum suffix match of two tokens. `--speculate 1` disables
proposals. `--kv-bits 4` saves more memory at higher distortion.
The mixed-width weight path can be selected with `--backend packed-four`
for experiments. All tests use the same file on disk.

## Results on the same checkpoint

All rates are generated tokens per second. Each row in the first table
is one setting in the rotated comparison. The last column pools 1,404
timed tokens from four single-user chats.

| KV and decoding | Story | Code | Advice | Edit | Combined |
|---|---:|---:|---:|---:|---:|
| FP32 serial | 17.96 | 17.38 | 18.10 | 19.98 | 18.15 |
| FP32 speculative | 18.09 | 20.95 | 18.82 | 26.22 | 20.11 |
| Eight-bit serial | 19.35 | 18.13 | 19.96 | 21.58 | 19.47 |
| Eight-bit speculative | 20.98 | 21.38 | 21.97 | 27.22 | 22.20 |

The eight-bit path also splits attention across eight SIMD groups.
The FP32 control uses the existing single-group kernel. The difference
between the two serial rows therefore includes both changes. Comparing
speculation against the same cache setting gives a **10.8%** gain
for FP32 and **14.0%** for eight-bit KV.

The sum of end-to-end wall times for the four requests on an already
resident model fell from 90.12 seconds with serial FP32 to 77.78
seconds with speculative eight-bit KV. The first eight-bit serial
request also paid an initial setup cost. These timings apply to
this order. Initial model loading is separate.

The [direct mixed-width kernel](../native/glimmer_uniform.metal)
retains the original three-bit and four-bit projection groups and
reads their scale tables during inference. It produced the same
four output hashes as FP32 serial. Its resident cache fell from
14,104,605,072 to **12,566,935,696 bytes**. It averaged **13.39 tokens/s**
in a [separate run](../research/results/glimmer_decode_2026_12_20/pack4.json).
The per-block unpacking cost outweighed the reduction in bytes here.
The faster runs expand indices at load time.

## What limited speed

With eight-bit KV and speculation, the verifier accepted 164 of 328
draft tokens. That removed 164 weight passes from the 1,404 timed
predictions, a reduction of 11.7%. The story accepted 27 drafts and
the editing task accepted 93. The difference matters when the user
provides the material to rewrite. For open-ended answers, the next
phrase often has no precedent in the current conversation.

A simple traffic estimate multiplies the resident cache size by the
number of target passes and divides by emitted tokens. For the combined
run this drops from 14.10 to 12.46 GB per emitted token. It estimates
the data needed for one scan of every projection. It excludes activation
traffic, KV, memory hierarchy effects and duplicated hardware reads.
The machine's memory controller was not instrumented.

Reaching 36 tokens/s from the paired eight-bit baseline of 19.47 would
require at least 1.85 emitted tokens per pass if multi-token verification
cost the same as one token. This study averaged 1.13. A useful next
experiment is a small learned draft model or an early-exit head fitted
on separate development prompts. Compare the cost of drafting and
verification against the actual number of tokens emitted on unseen
chats, especially open-ended writing.

### Why the draft policy matters

The [first pass](../research/results/glimmer_decode_2026_12_20/spec4.json)
tried drafts after even a one-token match. It reproduced all four
[baseline](../research/results/glimmer_decode_2026_12_20/baseline.json)
responses. On editing it accepted 105 out of 181 proposed tokens and
improved speed from 23.81 to 26.73 tokens/s. The story accepted 42 out
of 273 and fell from 20.99 to 19.93. Code fell from 22.55 to 21.51 and
advice from 23.95 to 21.14. This motivated a minimum of two matching
tokens in the later comparison. These separate runs used a different
trial order, system load and earlier handling of input normalisation.

### Measurement details

The [four prompts](../scripts/glimmer_trials.py) use the model's chat
template at low reasoning and greedy decoding. Each begins with empty
conversation state. The study generates a story, a small API gateway,
practical advice and a marked-up deployment note. Budget limits count
all generated tokens including special tokens. The rated interval starts
after the first generated token and includes proposing drafts, target
verification, rejected work, logit transfer and greedy selection.
Cache loading, kernel compilation and prompt processing are excluded.
The elapsed field also records individual chat wall time with setup
on an already loaded model.

The [comparison](../scripts/glimmer_compare.py) used one resident
weight cache and four independent chat settings. Each setting ran
first once, second once, third once and fourth once. The embedding
lookup cache was cleared before each run. The log includes available
disk, swap, driver allocation and process samples. Compilers and other
workloads were active during some measurements. One run per prompt
per setting is insufficient to resolve small speed differences.

The [verification script](../scripts/glimmer_decode_report.py) checks
identity, completion lengths, every recorded round, timing totals,
paired outputs and KV byte counts. It calculates aggregate rates with
total emitted tokens divided by total decode seconds. A run must
reach 36 on every prompt and every complete window of at least 64
tokens to pass. Windows end on verifier boundaries.

## How the target verifies drafts

The [draft policy](../scripts/glimmer_spec.py) searches only the current
prompt and accepted output. It finds the most recent occurrence of the
longest matching suffix up to twelve tokens. It proposes one token after
a short match, up to three for a longer match and up to seven when the
eight-position kernel is enabled. No second model or previous chat
answers enter the draft.

The [Metal projection](../native/glimmer_uniform.metal) reads each
weight group once per verifier pass. It uses those coefficients and
indices for several activations. The attention dispatch includes only
positions up to each query. The host accepts a matching prefix, then
emits the target's next token, stopping immediately at EOS. Following
a rejection, the next pass overwrites stale KV positions before use.

The first [numerical check](../research/results/glimmer_decode_2026_12_20/probe.json)
found a changed eight-bit top choice on the story. Batched RMS
normalisation produced slightly different input values on MPS. Rounding
at a cache code boundary can amplify such a difference. The verifier
now normalises each input with the same vector operation used for one
token and keeps up to 128 normalised pairs per speculative chat. This
adds at most 6.5 MiB of tensor data. The [recheck](../research/results/glimmer_decode_2026_12_20/checked.json)
matched every serial logit on the two 64-position prefixes, for each of
FP32, eight-bit and four-bit KV, with verification widths 2, 4 and 8.
The prefixes use a common FP32-generated history. Comparing candidates
on known tokens measures verification capacity. Real chat has to predict
the drafts and discard mistakes.

## What the cache stores

The old path stored FP32 keys after position encoding and FP32 values.
The [packed cache](../scripts/glimmer_kv.py) takes its sign vectors and
Gaussian codebooks from [RotQuant](../rotquant/kv_cache.py). The
[Metal kernels](../native/glimmer_kv.metal) apply separate randomised
Hadamard rotations to each 128-channel key and value head after any
position encoding. Every group carries one RMS scale rounded to FP16,
in a four-byte aligned slot. Each index uses four or eight bits.

The batched prompt still computes attention at full precision. It stores
each layer's packed history directly. During generation, Metal rotates
the query into the key basis, reads packed keys and values within
attention, and undoes the value rotation before gating. There is no
persistent dense KV copy. The 2,048-position limit remains unchanged.

### Allocation and attention checks

The [capacity check](../research/results/glimmer_decode_2026_12_20/kv.json)
allocated all 52 layers at the 2,048-position limit. The test filled
synthetic prompt positions and verified the final four queries together
for local and global attention. Its PyTorch reference used the same
decoded vectors, with an explicit causal prefix at each position. This
separates attention correctness from the distortion of quantisation.
Maximum absolute attention error was below 0.0000003. On a fixed sample,
both precisions reproduced RotQuant's CPU reconstruction to within
0.00000024 per component.

| KV format | Bytes per position, 52 layers | Allocation at 2,048 | Saved vs FP32 | Top-1 vs FP32 | Mean KL (nats) |
|---|---:|---:|---:|---:|---:|
| FP32 | 106,496 | 208 MiB | — | 128/128 | 0 |
| RotQuant 8-bit | 27,456 | 53.625 MiB | 74.22% | 128/128 | 0.000290 |
| RotQuant 4-bit | 14,144 | 27.625 MiB | 86.72% | 124/128 | 0.014047 |

These byte counts cover the actual KV tensors, including aligned scales.
The persistent weights, rotary phases, allocator pools and temporary
buffers are separate. This model has only two KV heads per layer. At the
story's allocated capacity of 693 positions the cache shrank from
73.80 MB to 19.03 MB with eight-bit KV. The full model still needs
roughly 14 GB just for the fast weight cache.

The top-1 and KL columns use the 128 teacher-forced positions from the
code and story prompts with the same Glimmer checkpoint as teacher.
They do not measure source-model perplexity. Eight-bit KV changed the
free-running story and advice outputs. The code and edit outputs matched
FP32. No new holdout qualification is claimed for a lossy KV setting.

### Four-bit CLI check

The [CLI smoke test](../research/results/glimmer_decode_2026_12_20/cli.json)
used `--kv-bits 4 --speculate 4 --limit 128`. It answered “Paris” on
the English prompt (25 generated tokens, 30.60 tokens/s) and finished
a Spanish explanation of the colour of the sky (111 tokens, 22.67
tokens/s). Both stopped at EOS. These short checks are excluded from
the four-chat comparison and do not qualify four-bit quality.

## Reproduction on the Mac

Use the [previous study](glimmer_budget_2026_12_20.md) to locate or rebuild
the model. Its RQGLM3D text payload SHA-256 is
`e0326435f1c90763ef631a7399e8423c12179c9bf1b9a5614d0c9c14ef17db71`.
The [results](../research/results/glimmer_decode_2026_12_20)
include per-pass timings, generated output hashes and storage samples.
The earlier measurements remain in their original directory.

```bash
py=.venv/bin/python
model=runs/glimmer-budget-cabggbRJ/model
results=research/results/glimmer_decode_2026_12_20
"$py" -B -m scripts.glimmer_decode_report "$results"
```

To benchmark again, run one job at a time in a fresh directory. The
exploratory `probe.json` and `spec4.json` came from earlier revisions.
The commands below run the current implementation. The verifier accepts
the historical baseline, which predates the per-chat KV fields.

```bash
out=$(mktemp -d runs/glimmer-decode-XXXXXXXX)
"$py" -B -m scripts.glimmer_trials "$model" "$out/baseline.json"
"$py" -B -m scripts.glimmer_trials "$model" "$out/spec4.json" --speculate 4 --min-match 1
"$py" -B -m scripts.glimmer_probe "$model" "$out/checked.json"
"$py" -B -m scripts.glimmer_compare "$model" "$out/race.json"
"$py" -B -m scripts.glimmer_kv_check "$out/kv.json"
"$py" -B -m scripts.glimmer_trials "$model" "$out/pack4.json" --backend packed-four
"$py" -B -m scripts.glimmer_trials "$model" "$out/replay.json" --kv-bits 8 --speculate 4 --min-match 2
"$py" -B -m scripts.glimmer_decode_report "$out"
```
