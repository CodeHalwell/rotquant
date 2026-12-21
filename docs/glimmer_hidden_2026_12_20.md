# Glimmer drafting with verified hidden states

20 December 2026 · Apple M5 Max · eight-bit RotQuant KV · one chat at a time

**The 7.7 MB final-layer draft reached 26.57 decode tokens/s** across
six scripted chat prompts, including 27.15 on a linked two-turn
conversation. Whole-chat throughput reached 22.10 and 24.98 tokens/s,
respectively. The 14.6 MB two-block draft was almost tied, averaging
26.39 decode and 22.41 whole-chat tokens/s across the six prompts.

**Neither sustained 36 tokens/s.** All tested drafts reproduced every
serial KV8 output exactly. The [uninterrupted checks](#uninterrupted-checks)
compare both drafts. Try the final-layer draft first for its smaller
footprint. The small timing difference is inconclusive.

## Try the trained draft

Use the unchanged local Glimmer RQGLM3D text checkpoint and tokenizer from
the [11 GB model study](glimmer_budget_2026_12_20.md). Running the CLI
requires Metal and the project environment.

```bash
model=runs/glimmer-budget-cabggbRJ/model
study=research/results/glimmer_hidden_2026_12_20
.venv/bin/python -B -m scripts.glimmer_chat "$model" \
  "Invite our neighbours to chess at Hawthorn Hall on Friday at 6 pm." \
  "Move the start time to 7 pm and write a checklist for volunteers." \
  --conversation --limit 1024 --speculate 4 --kv-bits 8 \
  --draft-model "$study/final.json" --draft-profile "$study/final.profile.json"
```

Keep `final.json`, `final.npz`, `final.profile.json` and `fallback.json`
together. Replace both instances of `final` in the command with `both`
to use blocks 36 and 52. Each manifest pins the target, fallback and
trained array checksums. The profile pins the manifest. This is an
opt-in native Glimmer CLI path. Existing defaults stay unchanged.

## Paired comparison with the token draft

Each row uses the same prompt and KV8 target for both drafts. The token
control uses the previous 32-candidate model. The development-selected draft uses blocks
36 and 52. The measurement alternates which draft runs first.

| Chat | Timed tokens | Token draft, t/s | Hidden draft, t/s | Hidden proposals accepted |
| --- | ---: | ---: | ---: | ---: |
| Clockmaker story | 511 | 20.26 | 19.62 | 39 / 72 |
| FastAPI gateway | 383 | 21.41 | 22.74 | 74 / 102 |
| Café advice | 255 | 22.02 | 23.95 | 41 / 61 |
| Deployment edit | 255 | 24.91 | 28.01 | 96 / 112 |
| Chess invitation | 935 | 23.19 | 24.70 | 216 / 301 |
| Invitation revision and volunteer email | 860 | 18.36 | 23.32 | 204 / 259 |
| **All six** | **3,199** | **21.03** | **23.29** | **670 / 907** |

Across six comparisons the two-block draft averaged **23.29 decode tokens/s**
versus **21.03** with the earlier token-only draft. Whole-chat rates were
17.72 versus 16.90. The [paired measurements](../research/results/glimmer_hidden_2026_12_20/summary.json)
show a 10.7% decode gain and a 4.9% whole-chat gain. The four shorter
chats alone averaged 22.42 versus 21.62 tokens/s. The previous isolated
25.34 tokens/s four-chat measurement remains useful context. The
paired token-only control was slower than that run.

These are scripted single-user prompts through the native chat engine.
The first four hit their generation limits. Both invitation turns reached
end of sequence. The second prompt changed the time to 7 pm and requested
a volunteer email. It included the visible first answer. The clock for
decode starts after the first token, and counts reasoning as well as
answer tokens. Whole-chat time includes first-token latency and per-chat
setup with the checkpoint and prompt IDs already loaded.

The [first five saved pairs](../research/results/glimmer_hidden_2026_12_20/partial.json)
averaged 23.28 versus 22.22 during decode and 16.91 versus 17.67 including
setup and prefill. Concurrent Rust builds and cold starts varied between
measurements. The 6 GiB disk reserve interrupted the follow-up. I reran
both sides of just that pair after free space recovered, reconstructing
the chat from the saved first answer. The token-only draft ran first in
the new process, with 10.10 seconds outside decode versus 5.31 seconds
for the hidden draft. I excluded the interrupted timings. The earlier
partial results and logs are intact. The change in setup time accounts
for part of the apparent gain.

### Uninterrupted checks

I ran [blocks 36 and 52](../research/results/glimmer_hidden_2026_12_20/replay-summary.json)
and [block 52 alone](../research/results/glimmer_hidden_2026_12_20/final-check-summary.json)
in that order, each in a fresh process with all six prompts and the same
rotated KV8 settings. No Rust compiler processes appeared in the samples.
The two-block draft repeated all 2,529 verification decisions exactly,
including widths, accepted counts and emitted counts. The single-block
draft weighs 7,723,918 bytes including the fallback. Both runs matched
all six serial replies. These are single runs and small differences
in their rates need replication.

| Prompts | Decode 36+52 | Decode 52 | Whole chat 36+52 | Whole chat 52 | Slowest window 36+52 | Slowest window 52 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four shorter chats | 25.89 | 25.86 | 20.12 | 19.27 | 21.47 | 22.23 |
| Linked conversation | 26.80 | 27.15 | 24.61 | 24.98 | 21.53 | 21.02 |
| All six | 26.39 | 26.57 | 22.41 | 22.10 | 21.47 | 21.02 |

All rates use tokens/s. The window check groups consecutive complete
verification passes until at least 64 tokens have been emitted, then
starts a new group. Incomplete tails count towards the mean only.
The two-block draft's fastest individual chat was editing at 31.39.
The [separate final-layer CLI test](../research/results/glimmer_hidden_2026_12_20/final-dialogue.json)
also matched the invitation and follow-up, scoring 25.36 and 26.14
tokens/s respectively, or 25.73 combined and 21.26 including setup
and prefill. It accepted 444 of 654 suggestions over both turns.

### Where the time went

On the quieter two-block replay, the 54 passes that verified four
positions delivered **37.50 tokens/s** in aggregate. They accounted
for just 185 of 3,199 timed tokens. The confidence policy reserved
those passes for easier predictions. Forcing the same width on
uncertain positions would change the acceptance rate.

| Verification width | Passes | Accepted extra tokens | Mean ms per pass | Tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1,730 | 0 | 45.09 | 22.18 |
| 2 | 745 | 539 | 51.35 | 33.56 |
| 4 | 54 | 131 | 91.36 | 37.50 |

These figures group the [replay timings](../research/results/glimmer_hidden_2026_12_20/replay.json)
by `batch`, omitting the first round of each chat. Rates use total
emitted tokens divided by total time within the group. At 47.92 ms per
pass overall, sustaining 36 would require 1.73 tokens per pass at
unchanged cost, or roughly 35.14 ms per pass at the observed acceptance.

### Paired run and memory

The two-block draft reduced full target passes from 2,790 to 2,529.
It emitted 1.26 tokens per pass. At the same average pass duration
the 36 tokens/s target would need 1.96. The slowest complete window
of at least 64 tokens was 17.75 tokens/s. All CPU draft work together
used 3.67 of 137.36 timed seconds. Even removing every millisecond of
that work at the same acceptance rate would give 23.93 tokens/s.

The two-block draft bundle adds 14,592,910 bytes on disk, including the
fallback. The largest sampled Metal driver allocation across these pairs
was 15.80 GB. The text checkpoint remains 10,999,463,664 bytes.
The new states, models and receipts used about 166 MiB.

## What changed

The [capture](../scripts/glimmer_hidden_data.py) replayed the original
20 training and four development chats against the same target. All
5,235 greedy tokens matched before training. I saved FP16 copies of
the normalised 6,656-channel outputs of blocks 36 and 52. The block-36
output feeds block 37 from its own buffer, which preserves it without
a second transformer pass. Runtime reads the original FP32 activations.

The state that predicted a confirmed token is available **before**
running Glimmer on that token. The label is the following token. That
one-step shift matters. Training on the same token the state already
predicts would give a misleading draft score.

The [trainer](../scripts/glimmer_hidden_fit.py) fits three ridge regression
heads to predict the next token among 256 frequent successors. Each label
combines the greedy target (60%) with the teacher's top 32 distribution
(40%). A neural ranker also considers the current token, sparse learned
transitions, matching suffixes and the known successors of similar
states earlier in this conversation. Each training chat's features
come from models fitted on the other four folds. The four development
chats choose the epoch and verification policy. The timed prompts and
answers never enter fitting or selection.

| States | Correct token in candidate set | Correct first guess | Estimated verification seconds |
| --- | ---: | ---: | ---: |
| Prior 32-candidate model | 465 / 892 | 218 / 892 | 37.66 |
| Block 36 | 472 / 892 | 247 / 892 | 36.88 |
| Block 52 | 483 / 892 | 261 / 892 | 36.84 |
| Blocks 36 and 52 | 483 / 892 | 267 / 892 | 36.71 |

The estimates use the same development kernel timings as the
[prior draft study](glimmer_draft_2026_12_20.md). They exclude CPU
proposal and transfer cost. I tested 40 confidence policies per head.
The selected two-block draft proposes when estimated acceptance is at
least 0.32. It verifies four positions if its first two candidates have
estimated joint acceptance of at least 0.55. Subsequent guesses in a
block use the token draft, because future hidden states are unavailable.

Glimmer still makes every final token decision. After a mismatch, the
draft observes the hidden rows for the accepted prefix and the
correction. Later rows are discarded. Every turn starts with empty
draft memory. The chat template carries forward only visible replies
and user messages. Eight-bit rotated keys and values use 27,456 bytes
per position, or 53.625 MiB at the 2,048-position limit. Exact reply
comparisons here are against eight-bit KV. The target weights were
unchanged and perplexity was not remeasured.

## Reading the states on Metal

The original PyTorch path copied each selected tensor back to the CPU.
The [Metal bridge](../native/glimmer_command.mm) now copies only confirmed
rows from completed, shared buffers into a single CPU allocation. It
checks the first read of each width against PyTorch bit by bit and falls
back to the regular copy when shared storage is unavailable.

I compared both paths on the three pairs completed before the original
disk stop. Per verifier pass, the hidden read and key preparation fell
from **4.76 ms to 0.29 ms**. Decode went from 18.93 to 21.47 tokens/s.
All three had identical verification widths, acceptance counts, emissions
and final replies across paths. The machine load varied between runs.

## What would get us closer to 36?

[Replaying the four development chats](../research/results/glimmer_hidden_2026_12_20/ceiling.json)
with a dynamic program gives the fastest sequence of widths 1, 2 and 4
given hindsight about every accepted token. These are estimates using
the frozen per-width kernel costs. They exclude draft compute, data
transfer and prefill. Only the first row describes a deployable policy.

| Development scenario | Estimated tokens/s |
| --- | ---: |
| Chosen confidence settings | 24.30 |
| Perfect choice of width, same guesses | 27.38 |
| Always correct first guess, current later guesses, perfect widths | 37.34 |
| All guesses correct, perfect widths | 50.68 |

I also [trained two more prediction heads](../scripts/glimmer_hidden_horizon.py)
using the last confirmed state and the proposed one- or two-token prefix.
They can only help on paths where preceding proposals were right.
I evaluated all four combinations over the same 40 settings on 892
development positions. Jointly the later heads accepted 158 proposals
versus 144, but needed 53 four-position passes versus 21. Estimated
verification time fell only from 36.711 to 36.685 seconds, a 0.07% saving
before paying for two extra heads. I kept the [training curves and sweep](../research/results/glimmer_hidden_2026_12_20/horizon.json)
and left these heads out of the runtime.

The next experiment should improve first guesses and verify several
tokens more cheaply. Start with more independent teacher chats and
measure how often the correct token enters the candidate set. In this
run 409 of 892 development successors were missing before ranking.
Optimising only the ranking threshold cannot recover those misses.

## Audit and reproduction

The [results directory](../research/results/glimmer_hidden_2026_12_20)
contains the fitted arrays, profiles, policy sweeps, paired replies,
timings and resource samples. The original 24 teacher traces and
133 MiB of hidden rows stay in local run directories. Keep the earlier
draft and serial studies in place for their reference hashes.

```bash
set -e
py=.venv/bin/python
model=runs/glimmer-budget-cabggbRJ/model
trace=runs/glimmer-draft-RgacukUj/train.json
study=research/results/glimmer_hidden_2026_12_20
states=runs/glimmer-hidden-pBrB3j0L/states
"$py" -B -m scripts.glimmer_hidden_report "$study" --dialogue
"$py" -B -m scripts.glimmer_hidden_report "$study" --which replay
"$py" -B -m scripts.glimmer_hidden_report "$study" --which final-check
"$py" -B -m scripts.glimmer_hidden_ceiling "$model" "$trace" "$states" "$study"
"$py" -B -m scripts.glimmer_hidden_horizon "$model" "$trace" "$states" "$study"
```

To repeat the training and timings in a fresh directory on this Mac

```bash
run=$(mktemp -d runs/glimmer-hidden-XXXXXXXX)
"$py" -Bu -m scripts.glimmer_hidden_data "$model" "$trace" "$run/states" "$run/capture.json"
"$py" -Bu -m scripts.glimmer_hidden_fit "$model" "$trace" "$run/states" "$run"
"$py" -Bu -m scripts.glimmer_hidden_study "$model" "$run" "$run/shared.json" --shared
"$py" -Bu -m scripts.glimmer_chat "$model" \
  "I am organising a neighbourhood chess evening. Write a friendly invitation in 70 words. Include the venue, Hawthorn Hall, the start time of 6 pm on Friday, and free entry." \
  "Change the start time to 7 pm and mention that children must bring an adult. Give me the revised invitation and a longer email to volunteers, including a setup checklist." \
  --conversation --limit 1024 --speculate 4 --kv-bits 8 \
  --draft-model "$run/final.json" --draft-profile "$run/final.profile.json" \
  --report "$run/final-dialogue.json"
"$py" -B -m scripts.glimmer_hidden_report "$run" --dialogue
"$py" -Bu -m scripts.glimmer_hidden_study "$model" "$run" "$run/replay.json" --replay
"$py" -B -m scripts.glimmer_hidden_report "$run" --which replay
"$py" -Bu -m scripts.glimmer_hidden_study "$model" "$run" "$run/final-check.json" --head final
"$py" -B -m scripts.glimmer_hidden_report "$run" --which final-check
```

After a future interruption, add `--resume` to the study command with the
same output path. It verifies the saved pairs in order, including
model, policy, prompt and reply, and reconstructs the follow-up history
from the first answer. It refuses to replace an existing aggregate.
Use `--partial` on the report command alone to audit an incomplete prefix.
