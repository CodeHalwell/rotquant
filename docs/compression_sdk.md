# Automate compression with recipes

Use one JSON recipe from Python or the CLI to plan a dense model, search a
byte budget, reload the chosen export and evaluate it on fresh documents.
**Publish only when `summary["qualified"]` is true.** A plan or smoke test
can finish successfully without producing a model.

The [automatic compression guide](auto_compress.md) explains the allocator,
weight formats and KV policies. For the two released Qwen4 hybrids, use the
[Qwen4 fidelity workflow](qwen4_fidelity.md). It has a separate recipe format
and scorer. The generic optimiser rejects unsupported fused MoE experts
before patching the model.

## First run

From the repository root, install the evaluation dependencies and check the
CLI. The last command reads the pinned Qwen3.5 configuration and estimates
capacity without fetching the model shards.

```bash
uv sync --locked --extra eval --extra dev
uv run --no-sync rotquant recipe --help
uv run --no-sync rotquant recipe recipes/qwen35-4b.json --plan-only
```

Check `budget_conflicts`, `coverage`, `minimum_tensor_bytes` and
`minimum_serving_bytes`. A plan uses a model constructed on the meta device.
The estimates do not measure actual peak memory. Coverage counts unique
floating-point parameters outside the vocabulary and their source bytes.
The final report reflects projections exercised during calibration.

For a quick offline CPU check, point the [local smoke recipe](../recipes/local-smoke.json)
at a small Transformers checkpoint directory containing a tokenizer, config
and dense safetensors. The command uses built-in text.

```bash
uv run --no-sync rotquant recipe recipes/local-smoke.json --model ./models/small-dense
```

For a full offline search on a new dense decoder, start with
[local-dense.json](../recipes/local-dense.json). Provide a development file
and a directory of [unused confirmation batches](#automate-fresh-batches).
The default objective seeks the smallest passing measured recipe.

```bash
uv run --no-sync rotquant recipe recipes/local-dense.json --model ./models/my-decoder \
  --data ./data/development.jsonl --holdout-data ./data/confirmation
```

To run the [2.75 GB Qwen3.5 search](../recipes/qwen35-4b.json), provide
representative development text and unused confirmation documents. This
starts a new search. The byte and quality limits are targets.

```bash
uv run --no-sync rotquant recipe recipes/qwen35-4b.json \
  --data ./data/development.jsonl \
  --holdout-data ./data/confirmation-001.jsonl \
  --holdout-ledger ./runs/holdouts.sqlite3 \
  --output-root ./runs
```

Progress goes to stderr. The JSON summary goes to stdout. Exit code 0
covers `planned`, `smoke_only` and `passed`. Code 2 covers unqualified runs,
including `regression_only` and `budget_exhausted`, and CLI usage errors.
Code 1 signals a handled validation or execution error.

## Write a recipe

Save the following example as `recipes/my-decoder.json`. Replace the model
and data paths with your own. Run it with `--plan-only` first.

```json
{
  "format": "rotquant-recipe-v1",
  "model": "../models/my-decoder",
  "offline": true,
  "data": "../data/development.jsonl",
  "holdout_data": "../data/confirmation-001.jsonl",
  "holdout_ledger": "../runs/holdouts.sqlite3",
  "output_root": "../runs",
  "cache_dir": "~/.cache/rotquant",
  "settings": {
    "objective": "quality",
    "max_bytes": 2750000000,
    "max_ppl_increase": 0.02,
    "teacher_top_k": 64,
    "bits": [3, 4, 5, 6],
    "compute_budget": 3600,
    "seed": 0
  }
}
```

Only `format` and `model` are required. Unknown fields and duplicate JSON
keys fail validation. Use the field names in
[`CompressionConfig`](../rotquant/auto.py) inside `settings`. Specify byte
limits as integer bytes, time in seconds and rates as fractions. Planning
counts towards the compute budget. The deadline is checked between units
of work, so an individual load or fit can finish after it expires.

| Option | Behaviour |
| --- | --- |
| `model`, `revision` | Give a Hub ID and optional commit, tag or branch. Compression uses the commit resolved during planning. For local models start the path with `./`, `../`, `~/` or `/` and omit `revision`. |
| `output_root`, `cache_dir` | Default to `runs` and `~/.cache/rotquant`. Reuse a private cache for compatible fits. It can contain weights and data-derived activations. |
| `offline`, `plan_only`, `smoke` | Offline execution requires local data unless planning or using smoke mode. Choose at most one of planning and smoke. Smoke mode cannot take data files. |
| `regression_only` | Measure a known evaluation set without promoting an export. |
| `keep_rejected` | Keep a diagnostic export when available after verification. Defaults to false. It never becomes a qualified model. |

Paths in JSON resolve from the recipe's directory. Mapping inputs and CLI or
Python overrides resolve from the working directory. `--model` selects a local
directory and clears the recipe's Hub revision. Use `--cache-dir` to change
the fit cache. If you move the search to another machine, take the ledger
with you.

## Keep confirmation independent

Use UTF-8 JSONL with a `text` string per document. Label development rows
`"split": "calibration"` or `"split": "selection"`. Put `test` and `long_test`
rows in a separate `holdout_data` file. Include both groups. The runner takes
one seeded window from every confirmation document. Plain text with blank
lines between documents is also supported.

The window ceiling is the smaller of `eval_length` and `context_length`,
limited by the longest document. Each `long_test` document must be longer
than half that ceiling. The Qwen3.5 example plans for a 32,768-token cache
and scores at most 2,048 tokens per window.

Without a separate holdout, supply all four splits in `data` or let the
runner split an unlabelled corpus. With no data and online access, the
default is pinned WikiText-2. The separate holdout replaces the two test
splits. Keep development inputs stable to reuse fits and supply a fresh
holdout for each independent confirmation.

The runner records development inputs, locks a candidate, then reserves
the confirmation set in a persistent SQLite ledger before scoring it.
It fingerprints both complete tokenized documents and sampled windows.
The default ledger is `holdouts.sqlite3` in the fit cache. Reused documents
cannot qualify a new release. An interrupted attempt can consume a holdout.
Changing the ledger loses reuse history. Exact fingerprints cannot rule
out paraphrases or overlap with pretraining.

### Automate fresh batches

Set `holdout_data` to a directory, for example `../data/confirmation/`, to
reuse a recipe without editing it between runs. Give each batch a separate
`.jsonl` or `.txt` file containing both confirmation splits. The runner
considers files in filename order and atomically claims the first completely
unused batch. It skips a batch with any prior match, including a renamed
copy. It records the chosen path and number skipped in `holdout`. If all
batches are spent, the status is `no_qualified_model` with
`holdout.status = "exhausted"`. A failed quality check ends the run and
consumes that batch. Use an explicit file for a regression replay.

### Resume recovery training

Qwen3.5 recovery through `scripts.run_qwen35_next_stage` starts each new
training attempt with a separate checkpoint under the output directory's
`checkpoints/` folder. Add `--resume-recovery` to the original invocation
to continue a matching interrupted attempt. Each seed has its own path.
The loader checks the original weights, model layout, quantisation settings,
seed, loss and all three teacher splits before restoring parameters. Legacy
and mismatched checkpoints require a fresh attempt. Recipe runs can reuse
the fit cache independently of training checkpoints.

## Call the Python SDK

```python
from pathlib import Path
from rotquant.sdk import run_recipe

result = run_recipe(
    "recipes/my-decoder.json",
    holdout_data=Path("data/confirmation-002.jsonl"),
    progress=print,
)
if result["qualified"]:
    print(result["model"], result["bytes"], result["manifest_sha256"])
else:
    print(result["status"], result.get("reason"), result["report"])
```

The SDK also accepts a mapping with `"format": "rotquant-recipe-v1"`,
a `model` string or local `Path`, and an optional `settings` dictionary or
`CompressionConfig`. Use `plan_only=True` to check feasibility and
`regression_only=True` to prevent promotion. Validation and execution
exceptions propagate to the caller.

## Read the decision

Each invocation that passes input validation creates a unique child under
`output_root`. The directory stores the original `recipe.json`, resolved
`effective.json`, `plan/report.json` and `summary.json`. A search also writes
`run/report.json` and, once a candidate is locked, `run/selection-lock.json`.
Only a passing export appears at `run/model`. The SDK never uploads it.

Qualification requires a fresh holdout, a verified export within the
configured byte and serving memory budgets, and passing quality and cache
checks. A reused holdout that passes every numerical check still returns
`regression_only` and `qualified: false`.

| Summary field | What to check |
| --- | --- |
| `holdout` | Inspect freshness, overlap count and previous runs. |
| `paired_quality` | Both held-out splits and the one-sided 95% upper bound on pooled relative perplexity increase must be strictly below `max_ppl_increase`. The bound uses paired documents. |
| `fidelity` | Teacher-to-export KL and top-1 agreement over the scored targets. KL uses the teacher's top K tokens and one bucket for the remaining mass unless K covers the vocabulary. Set `max_teacher_kl` and `min_top1_agreement` to enforce limits. By default these are measurements. |
| `cache_fidelity` | Compares the selected cache with dense-cache logits for the same packed weights. The default `max_cache_kl` is 0.02 nats. Set `min_cache_top1` to enforce an agreement floor. |

Early exits can omit later metrics. Read `reason`, `rejected` and the full
report before retrying. Text perplexity and these agreement scores do not
establish vision quality, task accuracy or long-context performance beyond
the windows actually measured.

## Offline regression checks

```bash
HF_HUB_OFFLINE=1 uv run --no-sync pytest -q tests/test_sdk.py tests/test_api_adapters.py
```

The tests cover validation, budget stops, revision pinning, unsupported
experts and a tiny CPU checkpoint round trip. The second run reuses fits
and verifies that the same holdout cannot promote another model.
