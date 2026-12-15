# Confirm one frozen Qwen4 model on new C4 documents

Use `scripts.qwen4_fidelity_eval` after selection. Choose the model, budget and runtime on development data first. The old recovery, extra and blind splits are spent. Their saved target losses cannot recover teacher distributions.

## Inputs

For a selective upload, include [the historical C4 row inventory](../research/eval_suites/w4_prior_c4_rows_v1.json)
at its repository path on the worker. Check it before transferring model weights with
`uv run --no-sync python -c 'from scripts.qwen4_unseen import prior_source_rows; print(len(prior_source_rows()))'`.
This reads the pinned exclusions without reserving any new documents.

- `INPUTS`, `TOKENIZER`, `PREVIOUS` and `HELD` are the existing [blind split builder](../scripts/qwen4_recovery_blind.py) inputs. Keep the archived tokenizers, prior holdout trees and compressed C4 prefixes. The builder checks their pins and reconstructs previous windows, including the 512-document blind test.
- `PREFIX` is the first 8 MiB of a different English C4 train shard, numbered 00517–01023. Keep its original filename and freeze its SHA-256 before scoring. Use the [pinned C4 revision](https://huggingface.co/datasets/allenai/c4/tree/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en). For example, select the next unused shard and save a new file in an empty directory.

```bash
PREFIX=c4-train.00517-of-01024.json.gz
curl --fail --location --range 0-8388607 --max-filesize 8388608 --no-clobber \
  "https://huggingface.co/datasets/allenai/c4/resolve/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/$PREFIX" \
  --output "$PREFIX"
PREFIX_SHA=$(shasum -a 256 "$PREFIX" | cut -d ' ' -f1)
```

- `MODEL` is the complete sealed hybrid directory and `MODEL_SHA` is its manifest digest. `BRIDGE` is the [native scorer](../scripts/qwen4_recovery_score.cpp) beside the patched llama.cpp libraries. Both published Qwen4 models support native scoring. Set `LIMIT_BYTES` to the preselected decimal byte budget.
- `LEDGER` is a persistent SQLite file outside the individual runs. Keep using the same file, including after failures. Use an unused output root `RUN`. The streamed teacher requires the original Qwen4 source cache on a CUDA machine.

## Run a recipe

Choose a recipe and set its local paths. Both templates pin the published release manifest. Paths are relative to the JSON file. Set `prefix_sha256` to verify the input against a previously recorded hash, or omit it to freeze the local prefix during preparation.

| Recipe | Byte limit | Streamed n-gram decoder | Default C4 shard |
| --- | ---: | --- | --- |
| [12 GB](../recipes/qwen4-fidelity.json) | 12,000,000,000 | 10-bit-state trellis | 00517 |
| [15 GB](../recipes/qwen4-fidelity-15gb.json) | 15,000,000,000 | Rotated ternary, W2 and W3 rows | 00518 |

Use the same ledger for both, with an unused prefix for each model. Compare each result with its own paired teacher scores. The samples differ across releases.

On one CUDA host with all the inputs, point `ggml` at the built libggml-base library. Keep the matching `gguf-py` under `third_party/llama.cpp` or on `PYTHONPATH`. Run the following command from the repository root.

```bash
uv run --extra eval python -m scripts.qwen4_fidelity_recipe recipes/qwen4-fidelity.json
uv run --extra eval python -m scripts.qwen4_fidelity_recipe recipes/qwen4-fidelity-15gb.json
```

The wrapper creates a new directory under `output_root`, passes the lock and teacher digests between stages, then verifies the report. Progress goes to stderr. The JSON on stdout includes the run directory, digests, report path, perplexity change, upper bound, confirmation decision, projected KL and top-1 agreement.

The recipe CLI exits with code 2 when the final perplexity check fails.
The same workflow is available in Python. Use either interface once per fresh split. A Python mapping resolves paths against the working directory.

```python
from scripts.qwen4_fidelity_recipe import run_recipe

summary = run_recipe("recipes/qwen4-fidelity.json")
print(summary["report"], summary["confirmed_below_2_percent"])
```

For a Mac scorer and CUDA teacher, replace the `ggml` field with `bridge` pointing to the native scorer. Set the matching `digest` and `limit_bytes` if using the 15 GB model. Keep the same ledger on the Mac and set `cache` on the CUDA host. Pass the returned `pin` and `teacher_sha256` explicitly across machines.

```bash
# Mac, using a new RUN directory
uv run python -m scripts.qwen4_fidelity_recipe "$RECIPE" --stage prepare --run-dir "$RUN"
# Copy frozen/lock.json into the same relative location under RUN on the CUDA host
uv run python -m scripts.qwen4_fidelity_recipe "$RECIPE" --stage teacher --run-dir "$RUN" --pin "$PIN"
# Copy teacher/ back to the Mac under RUN
uv run python -m scripts.qwen4_fidelity_recipe "$RECIPE" --stage score --run-dir "$RUN" \
  --pin "$PIN" --teacher-sha256 "$TEACHER_SHA"
```

## Run the stages manually

```bash
uv run python -m scripts.qwen4_fidelity_eval prepare \
  --inputs "$INPUTS" --tokenizer "$TOKENIZER" --previous "$PREVIOUS" --held "$HELD" \
  --prefix "$PREFIX" --prefix-sha256 "$PREFIX_SHA" --ledger "$LEDGER" \
  --model "$MODEL" --digest "$MODEL_SHA" --limit-bytes "$LIMIT_BYTES" \
  --bridge "$BRIDGE" --output "$RUN/frozen"
```

Use the printed digest as `PIN`. Copy `frozen/lock.json` to the CUDA machine. The lock binds the candidate, runtime, evaluation protocol and ordered inputs. Preparation reserves the source URLs. Scoring also reserves exact token windows to reject copied locks or repeated inputs under another URL.

```bash
uv run python -m scripts.qwen4_fidelity_eval teacher \
  --lock "$RUN/frozen/lock.json" --pin "$PIN" --cache "$CACHE" --output "$RUN/teacher"
```

Use the resulting manifest digest as `TEACHER_SHA`. Copy the entire teacher directory back to the scoring host.

```bash
uv run python -m scripts.qwen4_fidelity_eval score \
  --lock "$RUN/frozen/lock.json" --pin "$PIN" --ledger "$LEDGER" \
  --teacher "$RUN/teacher" --teacher-sha256 "$TEACHER_SHA" \
  --model "$MODEL" --bridge "$BRIDGE" --tokenizer "$TOKENIZER" --output "$RUN/scored"
```

For a streamed CUDA replay of either release, replace `--bridge "$BRIDGE"` with `--ggml "$GGML_BASE"` in both preparation and scoring. Add `--cache "$CACHE"` to scoring and use the same PyTorch version and GPU type as the teacher. The replay uses the [GGUF decoder and FP32 forward](../scripts/qwen4_hybrid_teacher.py). The 15 GB path gathers just the required rows, applies the inverse rotation and matches the native decoder's BF16 rounding. Choose the runtime before freezing the lock.

## Include controls on the same documents

Add `"stock_shards": "../inputs/qwen4/unsloth"` to the JSON recipe, or supply `--stock-shards "$ROOT"` to both manual `prepare` and `score` commands. Place the original [Unsloth UD-IQ1_S shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ1_S) in `ROOT/UD-IQ1_S/` under their original names. Preparation freezes their sizes and SHA-256 values. Scoring verifies them again. The workflow downloads nothing.

- With the first shard, `controls.uncalibrated` measures the candidate without output calibration. It restores the original Q4_K output projection because the fitted temperature was rounded into its scales. It also neutralises the vocabulary prior and confidence head. The internal PLE, router and expert changes remain. Torch reuses the final hidden states. Native scoring runs the same bridge on an independent temporary copy of the backbone and can need about 9.3 GB of scratch space.
- With both shards, `controls.stock` also scores the stock text model. Torch uses Unsloth's original weights and IQ4_NL table with the same FP32 evaluator and GGML decoder. The native path uses the candidate's bridge, libraries, token map and settings. A native build unable to start the stock model records an absent control and retains its log. A partial logit stream fails the comparison.
- Each scored control has `quality` against the original teacher and `candidate_vs_control` with the paired perplexity change of the deployed candidate relative to that control. Check `status` first. Missing controls have `status: "absent"` and a reason. The recipe prints both statuses in its summary.

## Interpret the report

`scored/report.json` compares 512 independent windows of 128 tokens each, for 65,024 targets. The builder excludes earlier URLs, shared 13-token spans and the full frequency-training corpus. Freshness applies to RotQuant experiments covered by the history and ledger. Pretraining overlap remains unknown.

- `quality.teacher_topk_tail_kl` measures KL from teacher to candidate in nats on the teacher's 64 most probable token IDs and a single bucket for all remaining mass. This is a lower bound on full-vocabulary KL. `teacher_top_k_mass` reports the average mass retained explicitly.
- `quality.top1_agreement` is the fraction of full-vocabulary argmax IDs that agree. Ties use the lowest ID.
- `quality.confirmed_below_2_percent` requires both the observed perplexity increase and the one-sided 95% upper bound to stay below 2%. The paired bootstrap uses documents, 2,000 draws and seed 17. The report also retains the two-sided interval for comparison with previous results. The 2% threshold applies only to perplexity.
- `original.timing` and `candidate_timing` measure teacher-forced evaluation throughput including source construction, model replay and per-document logit metrics. The candidate timer excludes optional controls. CUDA reports peak PyTorch allocation. Chat generation speed requires a separate serving benchmark.

Every stage requires a new output directory. A failed comparison spends its reserved windows. Use the retained lock and report for auditing and a new shard for the next independent confirmation.
