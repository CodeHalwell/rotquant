---
name: rotquant-compress
description: Automate RotQuant model compression and independent fidelity checks. Use for planning a new Hugging Face or local model, creating a size and perplexity recipe, resuming recovery, comparing a locked export with its teacher, or validating an existing Qwen4 MoE release.
---

# RotQuant compression

Work from the repository root. Keep existing models, run folders, receipts and the
shared holdout ledger. Use a new recipe file for a new target. Never reset the
ledger to get a fresh result.

## Choose the workflow

- For a family of sizes, use [studies](../../../docs/studies.md) and the
  [verification suite](../../../docs/verification_suite.md). Start RQ1 explicitly
  when requested. A tier is a starting precision. Compare complete measured
  bytes. Give the experiment adviser development metrics only. Freeze the
  finalists before confirming each on its own unused batch. Keep rejected
  points in the history and build the [catalogue](../../../docs/model_catalogue.md).
- For a Colab study, use the [Studio guide](../../../docs/studio.md#run-on-colab).
  Keep the receipt and the original ledger. Reconnect via `resume` and verify
  collected files before reporting completion. To retain a confirmed checkpoint
  request `--weights` at submission. [ACP assignment](../../../docs/agents.md)
  supports one local study or an existing Colab session.
- For Cloudflare/clef-2 or thinkingmachines/Inkling-2-Mini, use the
  [specialist runners](../../../docs/special_models.md). These measure
  source-dependent overlays on development data.
- For supported dense decoders, read [the SDK guide](../../../docs/compression_sdk.md).
  Use `recipes/local-dense.json --model /absolute/path` for a full offline
  search on a new local decoder. Use `recipes/local-smoke.json` only for
  built-in test data. Copy `recipes/qwen35-4b.json` for Qwen3.5. Change a Hub
  model and its revision together. Set the byte budget in
  decimal bytes and the relative perplexity tolerance as a fraction.
- For an existing Qwen4 expert checkpoint, follow [the fidelity guide](../../../docs/qwen4_fidelity.md).
  Set paths and verify the expected hash in a copy of `recipes/qwen4-fidelity.json`.
  Run `uv run --extra eval python -m scripts.qwen4_fidelity_recipe recipes/qwen4-fidelity.json`
  with the chosen recipe. This checks an existing export. Use the dedicated Qwen4
  compressor for fused experts. Never bypass a coverage error by filtering them out.
  On separate hosts carry the original prepared run, lock pin and teacher digest
  through the stages. Preserve the ledger on the scoring host.

## Plan, run and verify

1. Preflight with `uv run --extra eval python -m rotquant recipe recipes/qwen35-4b.json --plan-only`
   using the chosen recipe. Check architecture, covered parameters, budget and
   device. For offline verification use
   `uv run --extra eval python -m rotquant recipe recipes/local-smoke.json --model /absolute/path`.
   A plan or smoke result cannot qualify a model.
2. Use separate calibration and selection data for development. Reserve fresh,
   previously unused test and long_test documents for one final locked candidate.
   Use the same ledger path across runs, even if the cache directory changes.
   Treat known historical or tuning samples as `--regression-only`.
3. For an authorised full run, execute the recipe without `--plan-only`, passing
   `--data dev.jsonl --holdout-data unseen.jsonl --holdout-ledger runs/holdouts.sqlite3`.
   To automate repeated attempts, set `--holdout-data` to a directory of
   complete JSONL or text batches. Stop on exhaustion. Keep each generated
   run directory. For interrupted Qwen3.5 training, add `--resume-recovery`
   to the original `scripts.run_qwen35_next_stage` invocation with the same
   seed, model, data and settings.
4. Inspect the summary and underlying report. Report the run directory, exact
   bytes, paired PPL change and one-sided upper bound, teacher top-k plus tail KL
   in nats, top-1 agreement, scored tokens, freshness and cache policy. Label
   replay, failed, incomplete and smoke runs explicitly. Only promote a qualified
   fresh export. For another attempt tune on selection and supply new documents.
   Do not publish, upload or launch paid runs unless requested.
