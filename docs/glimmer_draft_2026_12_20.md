# Glimmer learned drafting on Apple Metal

20 December 2026 · M5 Max · 52 layers · 8-bit rotated keys and values

**The fastest full run averaged 25.34 tokens/s.** The repeated smaller
draft reached 23.36 tokens/s on a new two-turn conversation, compared
with 20.07 serially.

The calibrated draft averaged **23.14 tokens/s** on four chats and
**23.16 tokens/s** after a fresh process start. It beat serial eight-bit
decoding by 8.6% and suffix lookup by 9.6% in the paired test. The
36 tokens/s goal remains open. The same 11 GB Glimmer checkpoint was
used throughout, with no second copy of its weights.

## Run the tuned draft

From the project root with the local Glimmer model and tokenizer installed

```bash
model=runs/glimmer-budget-cabggbRJ/model
study=research/results/glimmer_draft_2026_12_20
.venv/bin/python -B -m scripts.glimmer_chat "$model" \
  "Draft an invitation to a neighbourhood chess evening." \
  "Move it to Friday at 7 pm and add a volunteer checklist." \
  --conversation --limit 1024 --kv-bits 8 --speculate 4 \
  --draft-model "$study/draft.json" --draft-profile "$study/profile.json"
```

For the fastest observed single run use `draft32.json` and `profile32.json`
in the same directory. The command above selects the smaller draft tested
on the new two-turn conversation.

Use the model and profile together to reproduce the tuned policy.
The [draft](../research/results/glimmer_draft_2026_12_20/draft.json)
is 844,811 bytes. The [profile](../research/results/glimmer_draft_2026_12_20/profile.json)
binds its SHA-256 and selects thresholds and Metal threads by verification
width. The draft records the Glimmer target digest. Omit the two draft
flags to use suffix lookup. Omit the speculation flag as well for serial
eight-bit generation. The original defaults stay in place when no flags are given.

With `--conversation` each new turn uses the Glimmer template with the
previous user messages and visible assistant answers. It rebuilds the
prompt cache on each turn. Without that flag each prompt starts a separate
chat. The 2,048-position budget includes the prompt and history. All runs
used low reasoning and greedy decoding in the native Mac CLI.

## Results

Rates are generated tokens per second. The [paired test](../research/results/glimmer_draft_2026_12_20/race.json)
rotated the order across prompts, with each setting running once in
each slot. Each mode emitted 1,408 tokens, 1,404 after the first tokens.
The [replay](../research/results/glimmer_draft_2026_12_20/replay.json)
used a new process. The target's output token hashes and visible replies
matched the prior serial eight-bit run on every prompt, in every mode.

| Decoder | Story | Code | Advice | Edit | Pooled decode | With setup | Accepted / drafted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 20.13 | 21.61 | 22.22 | 22.51 | 21.30 | 17.44 | 0 / 0 |
| Suffix lookup | 18.76 | 20.09 | 23.50 | 27.26 | 21.11 | 18.38 | 164 / 328 |
| Learned, always propose one | 18.59 | 20.45 | 23.68 | 27.71 | 21.21 | 18.39 | 292 / 1110 |
| Learned, calibrated | 21.49 | 22.35 | 24.21 | 27.65 | 23.14 | 18.49 | 247 / 398 |
| Calibrated, fresh process | 23.38 | 24.06 | 20.50 | 24.48 | 23.16 | 18.37 | 247 / 398 |

Pooled decode divides timed tokens by total post-first-token seconds,
including proposals, verification, rejected guesses and sampling. It
counts special tokens and model reasoning. “With setup” divides all
generated tokens by chat wall time with model weights and input IDs
already loaded, including per-chat preparation and prefill. This
reduced the apparent gain over lookup to about 0.6% in the paired run.
The slowest complete 64-token window in the tuned run was 18.64 tokens/s.
The four workloads are single-user scripted prompts, with generation
capped at 512, 384, 256 and 256 tokens respectively.

### A new two-turn conversation

I asked for a 70-word chess invitation, then changed the start time from
6 pm to 7 pm and requested a longer volunteer email. I ran the
[tuned CLI](../research/results/glimmer_draft_2026_12_20/conversation-tuned.json)
and [serial CLI](../research/results/glimmer_draft_2026_12_20/conversation-serial.json)
in separate fresh processes in that order. These are single measurements.
The first attempt at a 384-token budget ended before the first visible
answer. I retained the log and used 1,024 tokens per turn for both runs.
Both completed at EOS with identical inputs, output hashes and answers.
The revised invitation showed 7 pm. Prompt length grew from 192 to 326
tokens when the first reply was added.

| Turn | Generated tokens | Serial tokens/s | Tuned tokens/s | Serial seconds | Tuned seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Invitation | 936 | 20.48 | 23.26 | 55.39 | 48.92 |
| Revision and email | 861 | 19.64 | 23.47 | 50.38 | 43.83 |
| Both | 1,797 | 20.07 | 23.36 | 105.76 | 92.75 |

Decode improved by 16.4%. Turn time includes preparation, prompt
processing and generation after model loading and first prompt
tokenisation. Most of the first turn's 936 generated tokens were
outside the visible 70-word invitation. Model throughput alone does
not capture that wait.

## Why the draft helps or hurts

The tuned policy spent 0.267 seconds in the CPU proposer over 60.671
seconds of decoding. It made 1,157 target passes instead of 1,404.
Assuming one complete projection-cache scan per pass, estimated traffic
fell from 14.10 to 11.62 GB per emitted token. This is a scan estimate
that excludes KV, activation traffic, cache reuse and duplicate reads.

| Verification width | Passes | Mean ms per pass | Accepted | Emitted tokens/s during these passes |
| --- | ---: | ---: | ---: | ---: |
| 1 | 913 | 47.53 | 0 | 21.04 |
| 2 | 167 | 55.15 | 79 | 26.71 |
| 4 | 77 | 104.79 | 168 | 30.36 |

The four-position verifier was substantially slower during full chats
than during calibration. Even if all four positions were useful on every
such pass, 104.79 ms would permit only about 38.2 tokens/s. The actual
mix emitted 1.21 tokens per pass. At the same average pass duration,
36 tokens/s would require 1.89.

The initial always-propose network accepted more tokens but spent too
much time on rejected work. Confidence gating brought acceptance from
26.3% to 62.1%. The tuned setting also used a different projection
thread count at width four, so the timing difference includes both
changes. Across the four prompts, the most successful case was editing,
where prior text supplies likely continuations. In the story, 412 of
469 passes still processed just one token.

### Wider candidate lists

I retrained on the same trace with larger static successor lists. The
original model refit reproduced the same SHA-256. The neural network
size stayed fixed. Rows show the maximum number of tokens per static
distribution. Conversation-local candidates are additional.

| List limit | Draft bytes | Correct token available | Correct top guess | Estimated verifier time |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 844,811 | 374 / 892 | 219 / 892 | 37.78 s |
| 16 | 1,518,433 | 428 / 892 | 220 / 892 | 37.76 s |
| 32 | 2,872,714 | 465 / 892 | 218 / 892 | 37.66 s |

Each time estimate uses the lowest-cost of 15 simulated policies on
the four development chats and the same per-width kernel medians.
The 16-entry model stayed at this stage. Wider lists often contained
the missing token but the scorer rarely ranked it first. The 32-entry
version selected 0.40 first-token confidence and 0.55 for wide
verification. The [separate Metal run](../research/results/glimmer_draft_2026_12_20/wide.json)
averaged **25.34 tokens/s** with 226 of 312 proposals accepted. Every
reply matched the serial eight-bit baseline. Story, code, advice and
editing ran at 23.43, 26.34, 24.68 and 29.25 tokens/s. With per-chat setup
included, the pooled rate was 18.68 tokens/s.

The Mac also ran the verifier faster. For instance, one-position passes
averaged 43.99 ms in the wider test and 46.92 ms in the original replay.
Applying the original replay's average costs per width to the new mix
of 970 single, 156 double and 52 four-position passes gives an
**estimate of 23.40 tokens/s**, about 1% ahead of the original 23.16.
This adjustment does not control for differences in sequence position
or load. The four-position subset alone averaged 36.31 tokens/s, and
the slowest complete 64-token window across the chats was 19.46.
Use the smaller draft as the repeated baseline and the wider one
as a speed experiment.

The next speed experiment should condition the draft on Glimmer's
last verified hidden state as well as the emitted token. That gives
the scorer information about the current sentence when a short
matching prefix has several plausible continuations. Measure the
hidden-state transfer cost and accepted tokens per target pass on the
same workloads before changing defaults.

The [unchanged target](glimmer_budget_2026_12_20.md) used a 14.105 GB
uniform-four resident projection cache. The maximum sampled Metal driver
allocation in the tuned comparison was 15.77 GB including prefill. The
52-layer rotated KV allocation is 27,456 bytes per position, or 53.625
MiB at 2,048 positions, versus 208 MiB for FP32. The actual buffers
follow each request's capacity. The draft uses CPU storage and has no
second GPU KV cache.

## What was trained

I generated [20 training chats and four tuning chats](../scripts/glimmer_draft_data.py)
with the same Glimmer checkpoint, native uniform-four backend and 8-bit
RotQuant KV. None of the four benchmark prompts or the follow-up dialogue
was used to fit the model or choose its thresholds. The original four
benchmarks are familiar workloads. The follow-up conversation is new.

* The teacher emitted 4,339 training tokens and 896 development tokens.
  The first token of each chat always comes directly from Glimmer.
* The [trainer](../scripts/glimmer_draft_fit.py) combined the greedy labels
  and top 32 logit differences into sparse successor distributions for
  4,846 contexts of zero to two tokens. The current conversation supplies
  additional candidates, including copied identifiers.
* A 38-input neural network with 32 hidden units and 1,281 learned
  parameters ranks the possible next tokens. The network trained on
  55,389 candidate examples at 4,319 positions. Five disjoint folds kept
  each training chat out of the tables used to construct its own features.
* Epoch 39 of 40 minimised development binary cross-entropy. The correct
  successor was available at 374 of 892 positions and the network chose it
  at 219 (24.55%). This measures one-step draft accuracy, not answer quality.
* I replayed 15 confidence policies on the development traces. I selected
  the policy with the smallest estimated total verification time from the
  [Metal measurements](../research/results/glimmer_draft_2026_12_20/kernels.json).
  It skipped proposals below 0.25 predicted acceptance, and used three
  proposals when the first two jointly reached 0.25. It accepted 124 of
  247 proposed tokens in the simulation. The [fit record](../research/results/glimmer_draft_2026_12_20/draft.fit.json)
  retains the losing settings and the full training curve.

The [Metal screen](../scripts/glimmer_draft_kernels.py) compared eight
variants in forward and reverse order per width against serial logits on
the same 16 development positions. All 48 comparisons matched exactly.
At widths one and two the existing 64-thread kernel stayed in use.
At width four the 128-thread projection brought median verification from
102.22 to 78.13 ms in the screen. The screening estimate used the original
CPU reduction. The timed chats share a zero-copy NumPy readout of CPU
logits with finite checks and first-index tie breaking.

The target verifies a proposed prefix in one causal dispatch, emits
accepted tokens plus its correction or bonus, and stops at EOS or the
requested limit. Rejected KV entries are overwritten before they become
visible. Verification preserves the **eight-bit** greedy reference on the
tested chats. The [previous comparison](glimmer_decode_2026_12_20.md)
found that eight-bit KV itself changed two of the four FP32 replies.
There was no new perplexity evaluation or change to the target weights.

## Reproduction

All 185 focused tests passed, including draft rollback, exact reply
checks and the two-turn comparison. Ruff and the Objective-C++ syntax
check passed. The previous decoding report reproduced byte for byte.
The lowest free-space sample was 12.85 GiB. The new run folder and
study together used about 15 MiB.

The report checks the saved timings, model and draft identity, training
split, kernel choices, KV bytes, all generated token hashes, and replay
acceptance counts. The first command rechecks the prior comparison.

```bash
py=.venv/bin/python
"$py" -B -m scripts.glimmer_decode_report research/results/glimmer_decode_2026_12_20
"$py" -B -m scripts.glimmer_draft_report research/results/glimmer_draft_2026_12_20 --conversation --support
```

To retrain and remeasure on the local Mac, run these steps sequentially
from a fresh folder. The raw top-32 trace stays in the local run folder.

```bash
set -e
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=5
py=.venv/bin/python
model=runs/glimmer-budget-cabggbRJ/model
run=$(mktemp -d runs/glimmer-draft-XXXXXXXX)
"$py" -Bu -m scripts.glimmer_draft_data "$model" "$run/train.json"
"$py" -Bu -m scripts.glimmer_draft_fit "$model" "$run/train.json" "$run/draft.json"
"$py" -Bu -m scripts.glimmer_draft_kernels "$model" "$run/train.json" "$run/kernels.json"
"$py" -Bu -m scripts.glimmer_draft_study "$model" "$run" "$run/race.json"
"$py" -Bu -m scripts.glimmer_draft_study "$model" "$run" "$run/replay.json" --replay tuned
"$py" -B -m scripts.glimmer_draft_report "$run"
```

For the follow-up dialogue, use the same two prompts in separate processes

```bash
first="I am organising a neighbourhood chess evening. Write a friendly invitation in 70 words. Include the venue, Hawthorn Hall, the start time of 6 pm on Friday, and free entry."
second="Change the start time to 7 pm and mention that children must bring an adult. Give me the revised invitation and a longer email to volunteers, including a setup checklist."
"$py" -Bu -m scripts.glimmer_chat "$model" "$first" "$second" --conversation --limit 1024 \
  --draft-model "$run/draft.json" --draft-profile "$run/profile.json" --report "$run/conversation-tuned.json"
"$py" -Bu -m scripts.glimmer_chat "$model" "$first" "$second" --conversation --limit 1024 \
  --kv-bits 8 --report "$run/conversation-serial.json"
"$py" -B -m scripts.glimmer_draft_report "$run" --conversation
```

The local folder `runs/glimmer-draft-RgacukUj` holds the
training trace, checks and logs. The [study directory](../research/results/glimmer_draft_2026_12_20)
contains the portable model, profile and measurements. The model stayed
at `runs/glimmer-budget-cabggbRJ/model` throughout.

To repeat the wider candidate test in the same new run directory

```bash
for n in 16 32; do
  "$py" -Bu -m scripts.glimmer_draft_fit "$model" "$run/train.json" "$run/draft$n.json" --support "$n"
done
"$py" -Bu -m scripts.glimmer_draft_study "$model" "$run" "$run/wide.json" --support 32 --replay tuned
"$py" -B -m scripts.glimmer_draft_report "$run" --conversation --support
```
