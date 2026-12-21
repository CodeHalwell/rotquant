# Agent-guided compression studies

`rotquant study` measures how much space a dense decoder can save at a given
perplexity limit. A study starts each requested tier at a different scalar
precision. After each development run an agent sees the measured size and
quality, then proposes another experiment. The default agent is a deterministic
local policy. No external service or API key is required.

Use a searchable [SDK recipe](compression_sdk.md) in `rotquant-recipe-v1`
format. Smoke, planning, regression and locked-text replay recipes cannot drive
the search. The [published Qwen4 models](qwen4_fidelity.md) and
[Clef and Inkling experiments](special_models.md) use separate runners.

## Start with RQ1

Run from the checkout. This prepares eight documents per role from the
[verification suite](verification_suite.md). The example creates two independent
confirmation batches for use later. Keep the ledger across studies, including
when moving from a laptop to a GPU worker.

```bash
uv sync --locked --extra eval --extra dev
uv run --no-sync rotquant study --help
mkdir -p runs
inputs=$(mktemp -d "$PWD/runs/inputs.XXXXXXXX")
mkdir "$inputs/confirmation"
for batch in 0 1; do
  uv run --no-sync python -m scripts.verification_suite corpus wikitext \
    --count 8 --batch "$batch" --output "$inputs/batch-$batch"
  cp "$inputs/batch-$batch/confirmation.jsonl" "$inputs/confirmation/$batch.jsonl"
done
```

Point `--model` at a local Transformers directory with the config, tokenizer and
safetensors. This first run tests one-bit scalar quantisation, then allows up to
two further experiments. It uses the saved development text and leaves the
confirmation batches untouched.

```bash
uv run --no-sync rotquant study recipes/local-dense.json \
  --model ./models/small-dense --offline --tiers RQ1 --rounds 3 \
  --data "$inputs/batch-0/development.jsonl" \
  --holdout-ledger runs/holdouts.sqlite3 --output-root runs
```

Without `--confirm` you can run the study before supplying any holdout data.
The development run only needs calibration and selection inputs.

**RQ1 describes the starting width of eligible scalar projections.** The agent
can introduce wider precision for sensitive layers. Joint recipes also include
ternary candidates. Vocabulary weights, unmodified tensors, scales, codebooks
and file overhead contribute to the final size. Inspect `trials[].widths` and
`trials[].bytes` for the actual mix and complete export bytes. A tier name alone
does not establish effective bits per weight or quality.

The supported tiers in default order are `RQ1,RQ2,RQ3,RQ4,RQ5,RQ6,RQ8`.
`--tiers` accepts distinct comma-separated names. `--rounds` applies per tier
and defaults to three, with a valid range of 1–32. One round can evaluate
several allocations under the recipe's `max_trials`. All tiers and confirmation
runs share the recipe's `compute_budget` in seconds. The deadline is checked
between operations. A model load or fit can finish after it expires.

## Check for repeated coding output

For a normal dense study with at least 256 context positions, the optimiser
generates answers to three [coding prompts](../rotquant/repetition.py) about
a gateway, imports and CSV processing. It freezes the tokenised prompts and
stop IDs before fitting. The original model, each allocation that meets the
development PPL target and the packed reload during confirmation all run
greedy decoding with repetition penalties disabled. The chat template receives
`enable_thinking=False` where available. This isolates the weight comparison.
The selected KV cache has a separate drift check.

Set `settings.repetition_tokens` in the recipe to change the per-prompt cap
from 256. The direct `rotquant compress` command accepts
`--repetition-tokens`. Leave it unset to skip smoke tests and contexts
shorter than 256 positions. Use 0 to disable the check explicitly. An enabled
check requires space for at least 64 new tokens per prompt and never truncates
the prompt. Free generation consumes the same compute budget as the search.

- An exact cycle covering at least 64 generated tokens and three copies
  fails the candidate, even if the reference also loops. The detector checks
  periods up to 128 tokens. The optimiser can try a wider allocation when the
  first candidate passes the PPL threshold but loops.
- A second non-overlapping copy of at least 64 tokens is recorded separately.
  If the answer also runs to the cap without a stop token and the original
  model did not show both conditions on that prompt, `new_capped_copies`
  flags the regression and rejects the candidate. A duplicate in a completed
  answer is diagnostic unless it also forms an exact cycle. Capped replies
  count as unfinished. Empty, interrupted or reasoning-only responses cannot pass.
- Read `report.json` → `repetition` for prompt hashes, caps, reference
  measurements and reload results. Per-allocation evidence is in
  `trials[].selection.repetition`. Skipped checks have `passed: null`.
  The study and agent receive only the development summaries. No answer text
  or confirmation results enter the next experiment proposal.

This screen measures exact repetition in the visible development answers.
Correctness of the generated code and other sampling settings require
separate tests. For the Qwen4 hybrid server, run the
[native three-seed comparison](qwen4_repetition_2026_12_15.md#repeat-the-comparison)
with `--require-pass` before accepting a new calibration. The longer sampled
test caught a failure that could escape a short greedy screen.

## Confirm finalists on fresh text

This example starts a new study using the pinned [Qwen3.5 recipe](../recipes/qwen35-4b.json).
It targets quality within a 2,750,000,000-byte cap and a strict 2% perplexity
limit. These are goals for the search. The small example batches demonstrate the
workflow and can give wide uncertainty bounds.

```bash
uv run --no-sync rotquant study recipes/qwen35-4b.json \
  --tiers RQ3,RQ4 --rounds 3 --confirm \
  --data "$inputs/batch-0/development.jsonl" \
  --holdout-data "$inputs/confirmation" --holdout-ledger runs/holdouts.sqlite3 \
  --output-root runs
```

1. Planning resolves the source revision. The study checks source weights and
   calibration and selection window digests across experiments. It disables
   historical trial reuse while allowing compatible cached fits.
2. Each development run records the exact size of a staged export when one is
   available. The agent can learn from a missed target. Only candidates under
   the selection perplexity limit and within their byte cap can be finalists.
   `smallest` prefers fewer bytes, and `quality` prefers lower perplexity.
3. Before any confirmation, the study freezes at most one choice per tier. It
   rebuilds each finalist and checks its selection identity. Confirmation scores
   stay outside the agent loop.
4. Supply one unused file for a single tier, or a directory of unused `.jsonl`
   or `.txt` batches for multiple tiers. The runner reserves the first unused
   batch in filename order for each finalist. A failed or interrupted evaluation
   can consume a batch. Add new batches with increasing `--batch` numbers and
   the same corpus settings. Retain the original ledger.

For custom data, use labelled `calibration` and `selection` rows in the development
file. Each confirmation file needs both `test` and `long_test` documents, or
unlabelled text from which the runner reserves the longest fifth for longer
windows. The ledger checks document and window fingerprints against prior use.
It cannot establish absence from pretraining.

## Try the local Bayesian adviser

Add `--bayes` to a development study or pass `agent=bayesian_agent` from
`rotquant.study`. The default adviser stays unchanged. Choose either
`--bayes` or `--agent` for a single invocation.

```bash
uv run --no-sync rotquant study recipes/local-dense.json \
  --model ./models/small-dense --offline --tiers RQ4 --rounds 8 --bayes \
  --data "$inputs/batch-0/development.jsonl" \
  --holdout-ledger runs/holdouts.sqlite3 --output-root runs
```

The first trial is the usual tier baseline. The adviser samples untried
settings with seed 0 until it has three usable measurements in that
tier. From round four at the earliest, a Gaussian process with a Matérn
5/2 kernel ranks remaining recipes by expected improvement in the log
perplexity ratio, `log1p(increase)`. Equal losses fall back to seeded
sampling. With the default three rounds there is no model-guided trial.

Each tier has at most 24 recipes. Keep the original scalar width and
optionally add the next lower or higher width. Preserve joint ternary
settings. Compare RTN and GPTQ, optionally refit scales and either keep
the original rotation and refinement counts or increase them together
within the study limits. The byte cap stays fixed. This search guides
the next dense recipe. Allocation within a recipe and the final choice
between measured bytes and quality still follow the configured objective.

Only completed in-budget exports with usable selection scores enter
the fit. Missing the PPL target is informative. A failed coding check
excludes that observation and restricts the next proposal to a wider
option or the maximum width. An inconclusive check stops the tier.
Every attempted recipe stays excluded from future proposals. A tier
ends when its eligible pool or round allowance runs out. The original
study deadline and independent confirmation checks still apply.

## Change the agent

The built-in policy explores lower or higher widths, tighter byte caps, more
rotations, activation-aware refitting and GPTQ. It skips previously tried
settings. You can instead pass a Python callback that receives a detached
JSON-compatible observation after every completed trial, including the last
one. This example tests a wider scalar option after a missed development limit.

```python
from rotquant.study import run_study

def recover(observation):
    trial = observation["trials"][-1]
    delta = trial["increase"]
    bits = trial["settings"]["bits"]
    if (observation["remaining_rounds"] and delta is not None
            and delta >= observation["tolerance"] and 2 not in bits):
        return {"reason": "Allow two bits on sensitive layers",
                "settings": {"bits": [*bits, 2]}}
    return {"stop": True, "reason": "End the one-bit recovery comparison"}

study = run_study(
    "recipes/local-dense.json",
    model="./models/small-dense",
    data="./data/development.jsonl",
    holdout_ledger="./runs/holdouts.sqlite3",
    tiers=["RQ1"], rounds=2, agent=recover, progress=print,
)
print(study["output_dir"], study.get("frontier", []))
```

For a separate process, pass `--agent ./my-planner`. The runner invokes a trusted
local executable directly with a timeout of 90 seconds or the remaining study
budget, whichever is shorter. It sends one
`rotquant-agent-v1` JSON object on stdin containing `tier`, `tolerance`,
`remaining_rounds`, the accumulated `trials` and the `frontier` trial numbers.
Trial records include development advice, scores and relative report paths.
Write one JSON decision to stdout and diagnostics to stderr. The process runs
with the caller's permissions. The input protocol excludes confirmation results.

```json
{"reason":"Try more rotations at the current widths","settings":{"rotation_trials":4,"refine_sites":8}}
```

The allowed settings are `bits`, `rotation_trials`, `refine_sites`, `method`,
`refit` and `max_bytes`. Unspecified values carry forward. Keep the tier's
starting width in `bits` when adding other widths. The agent cannot raise the
original byte cap or change the quality limits, model, dataset or compute
budget through this interface. A duplicate configuration ends the current tier.
To end it explicitly, return only `"stop": true` and a nonempty `reason`.

## Read the evidence

Each invocation creates a new `study-*` directory under `output_root`. Progress
goes to stderr and the CLI prints the final study JSON on stdout.

| Location | Evidence |
| --- | --- |
| `recipe.json`, `effective.json`, `plan/report.json` | Submitted recipe, resolved settings and planning results |
| `study.json` | Status, trials, frontier, frozen finalists and confirmation outcomes |
| `000-RQ1/` or another numbered directory | Trial report, observation and proposal. A completed export also has a selection lock. Development weights are temporary. |
| `confirm-RQ3/report.json` or another confirmed tier | Freshness, paired quality, teacher fidelity, cache checks and rejection reasons |
| `confirm-RQ3/model/` | A passing export for that tier |

The frontier lists distinct measured trade-offs on the same development inputs.
A point remains if no measured alternative improves either size or perplexity
without worsening the other. This can include points above the quality limit.
Compare `increase` as a fraction, where `0.02` means a 2% relative increase.
Missing measurements are unknown. The [catalogue](model_catalogue.md) can plot
the study with `--study path/to/study.json`.

**Check each confirmation's `qualified` field before using it as release
evidence.** Both held-out splits and the one-sided 95% upper bound on pooled
paired perplexity increase must fall strictly below the configured limit.
Teacher KL pools all tokens outside the teacher's top K into one tail bucket.
Top-1 agreement compares the actual argmax. These metrics become additional
gates when `max_teacher_kl` or `min_top1_agreement` is configured. Cache fidelity
uses a separate comparison. Byte, serving memory and cache limits still apply.
The text checks establish quality only for the measured documents and lengths.
Evaluate tasks, images and serving throughput separately.

The entire study is `passed` only when every requested tier qualifies. An
`incomplete` study may still contain a passing tier. The CLI returns 0 for
`passed` or `development_only`, 2 for other returned study statuses and 1 for
caught execution errors. Development-only success supplies no release approval.
