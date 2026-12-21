# Compress Qwen4 directly from the BF16 teacher

Use a RotQuant checkout with the evaluation dependencies installed. This
experimental SDK path starts with `Qwen/Qwen4-35B-A3B` at revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. It requires no prequantised
checkpoint. The text package includes 40 layers, 10,240 routed experts,
the n-gram table, vocabulary and tokenizer. Vision, multi-token prediction,
runtime workspaces and KV cache sit outside the budget.

The [Bayesian search guide](bayesian_optimisation.md) shows how to compare
expert gain profiles after recovery, freeze the selection and test the
packed export against the teacher and the prior model on separate data.
The [Qwen4 experiment](qwen4_bayesian_2026_12_15.md) records the results.

## Plan offline

In Studio, open **Agents → Prepare a recipe → Qwen4 35B-A3B**. Choose
**11 GB**, **10.5 GB** or **10 GB**. Expand **Previous training run** to see
the measured size, expert errors and suggested experiments from a separate
export. Changing the target updates the estimate and keeps the reference
run fixed.

**Copy plan** includes the allocation in `source_plan`, the built-in skill
in `optimisation` and the previous SDK summary in
`previous_development_review`. The smaller `recipe.json` is a design brief.
**Request review** sends the plan, including those development measurements
and suggestions, to the selected agent for advice. The agent receives no
confirmation scores. Saving a draft or requesting a review starts no training
and reserves no documents. **Compare releases** returns to the separate
evaluation plans for the published 12 GB and 15 GB models.

Pass either a local audit directory or a complete source cache. The planner
reads only metadata. To fetch just the original pinned headers into a new
directory, run `uv run --extra eval python -m scripts.audit_qwen4_moe audit --fetch`.

```python
from rotquant import sdk

for budget in (10_000_000_000, 10_500_000_000, 11_000_000_000):
    plan = sdk.plan_qwen4_source(audit="audit", budget=budget, mode="sign")
    print(plan["status"], plan["projected_bytes"], plan["roles"])
```

| Target | Projected text bytes | Routed bits per weight | Ternary gate/up rows | Ternary down rows |
| --- | ---: | ---: | ---: | ---: |
| 10 GB | 9,999,125,586 | 1.295 | 200 / 1,024 | 912 / 2,048 |
| 10.5 GB | 10,499,308,626 | 1.419 | 412 / 1,024 | 1,336 / 2,048 |
| 11 GB | 10,999,471,186 | 1.543 | 624 / 1,024 | 1,760 / 2,048 |

These estimates use the pinned headers, 128-value groups, the sign table and
a 12 MB framing allowance. Remaining expert rows are binary. PLE alternatives
are `trellis4`, `trellis6`, `trellis10` and `trellis10_refined`. Replan with the actual mode.
When using `scripts.qwen4_source_budget` directly, specify `--mode sign`
to match Studio and the SDK. The standalone planner defaults to `trellis10`.
The SDK leaves measured bytes and quality unset at this stage.

## Capture the teacher once with DFloat11

The [DFloat11 encoder](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py)
codes BF16 exponents and keeps the sign and fraction intact. RotQuant uses
the same five payload streams in its own checksummed, CPU-decoded frames.
The trainer reconstructs each requested tensor exactly, checks its SHA-256
against the pinned source and applies the usual rotations and quantisation.
The saved teacher can feed many experiments. The two compression ratios
do **not** multiply. Quantisation replaces most of the BF16 values with
codes that have no BF16 exponents left to compress.

Run from the repository root with a C++17 compiler and the evaluation
dependencies. The [bootstrap](../scripts/qwen4_df11_inputs.py) takes the
16 original replay records described [below](#fit-on-a-cuda-runtime).
It uses the [tensor hashes](../research/inputs/qwen4_source_pins.json),
model headers and tokenizer to reconstruct the pinned metadata. The
repository contains no replay text in that file. Pass `--audit audit`
and `--tokenizer tokenizer.json` for a local bootstrap. Skip this step
if you already have the pinned `sources.json` and `tokenizer.json`.

```bash
uv run --extra eval python -m scripts.qwen4_df11_inputs \
  --records records.json --output bootstrap
uv run --extra eval python -m scripts.qwen4_df11_direct \
  --metadata bootstrap/sources.json --tokenizer bootstrap/tokenizer.json \
  --workers 4 --output source
```

The second command downloads the original Qwen text ranges, including
all 128 n-gram shards. Allow for the compressed cache, a temporary range
per worker and a 32 GiB free-space reserve during capture. Each worker
verifies its compressed output before publishing it. Integer indices stay
literal. A successful capture ends with `source/df11.json` and
`source/sources.json`. Add `--resume` after interruption. Existing
published ranges are decoded and checked again.

The SDK equivalent of the **second** command is

```python
from rotquant import sdk

receipt = sdk.capture_qwen4_df11(
    "bootstrap/sources.json", "bootstrap/tokenizer.json", "source", workers=4,
)
print(receipt["bf16_percent"], receipt["cache_bytes"], receipt["bit_exact"])
print(sdk.plan_qwen4_source(cache="source")["projected_bytes"])
```

For an existing full raw cache, convert locally with
`python -m scripts.qwen4_df11_cache --full --cache raw --metadata raw/sources.json --output source`.
An existing diagnostic DF11 cache can supply the non-table ranges via
`--reuse diagnostic` on the direct command. Both directories must share a
filesystem for hard links. A diagnostic cache by itself cannot supply
unseen n-gram rows. See the [measurements](qwen4_combinations_2026_12_15.md)
and [checkpoint names](quantisation_names.md).

## Fit on a CUDA runtime

Use the [pinned source cache](../scripts/prepare_qwen4_full.py) and the
original 16 records from the [replay inputs](qwen4_hill_l4.md#reproducing-the-run).
Keep all rows in their original order for cache verification. The trainer
reads only the eight `calibration` windows. The eight historical `test`
windows have already been used and cannot establish freshness.
If you already captured the DF11 teacher, skip the raw download below.
To build a full raw cache instead, allow room for
111,036,131,864 bytes of original text weights, the export and temporary files.

```bash
uv run --extra eval python -m scripts.prepare_qwen4_full \
  --audit audit --records records.json --cache source
```

Run the following on that CUDA host. Each run needs a new output path.

```python
from rotquant import sdk

result = sdk.train_qwen4_source(
    "source", "runs/qwen4-source-11gb-001",
    budget=11_000_000_000, mode="sign", steps=4, batch_size=8, seed=0,
)
print(result["status"], result["artifact_bytes"], result["manifest_sha256"])
```

The [trainer](../scripts/qwen4_source_train.py) uses the first six C4 windows
for fitting and the last two calibration windows for development selection.
It has no dedicated coding split. Each expert starts with a signed Hadamard
rotation. [Quantisation-aware training](../rotquant/qwen4_qat.py) updates
discrete assignments, FP16 scales and Givens angles. The down projection
learns from the packed gate/up activations against the original expert output.
Selection retains the fixed pair when the trained pair scores worse.
Run `steps=0` in another directory with the same seed, table mode and budget
for a fixed-rotation control. This compares the whole training procedure,
including code and scale updates. It cannot isolate the effect of angles alone.

For a matched experiment, run both `learn_rotation=False` and
`learn_rotation=True` with `steps=16`, keeping the seed, byte budget and
calibration data identical. The CLI equivalent for the fixed control is
`--no-learn-rotation`. Both keep the signed Hadamard transform. In the
[first-layer study](qwen4_source_2026_12_15.md), training for longer
helped more than updating the angles. Verify that on other layers before
adopting it across the model.

To retain the better trained pair for each expert, set
`compare_rotations=True` or pass `--compare-rotations`. This runs both
arms with identical examples, seeds, budgets and step counts, roughly
doubling training work. The trainer keeps the gate/up and down frames
together, picks the lower development error and uses fixed angles on ties.
Read `fixed_qat_nmse`, `learned_qat_nmse` and `selected_arm` from the
per-expert records. A selection advantage needs independent evaluation.
The original 10.988 GB trial predates this option and used learned QAT
with a fallback to untrained post-training quantisation.

Use `resume=True` on the same path only for a matching interrupted run.
Keep `training.json`, the layer measurements and the `model/` directory.
The Python `Student` loader reads the packed research directory. It cannot
be served directly as a GGUF in llama.cpp. An in-budget export has status
`candidate`. An overshoot has status `over_budget`. Both leave
`quality_passed` unset and `promoted` false.

## Choose candidates on development data

In each `layerNN.json`, compare `selected_nmse` with `fixed_nmse`. Both
average the experts' squared output errors divided by their BF16 output
energy. Lower is better on those development activations. Each expert gets
32 fitting and 16 development examples. The trainer prioritises actual routes
and fills empty slots with other tokens from the same split. Check
`no_train_routes`, `no_dev_routes` and `fallbacks` before trusting a gain.
Expert NMSE cannot predict a percentage change in perplexity.

Keep the manifest digest returned at export independently of the candidate
directory. For an in-budget result, pass just the development review to the
agent. This call starts no training and consumes no holdout.

```python
from rotquant import sdk

review = sdk.review_qwen4_source(
    result["output"], manifest_sha256=result["manifest_sha256"],
)
proposal_inputs = {
    key: review[key] for key in ("development", "coverage", "next_experiments")
}
```

Use `highest_error_layers` to prioritise investigation and the route counts
to identify weak coverage. The [layer allocator](qwen4_source_allocation.md)
can propose new row budgets. Pass the resulting file and its digest via
`allocation` and `allocation_sha256`. Test it at the same total bytes.

For a full-model development check, reload each in-budget package and use the
[paired scorer](../scripts/qwen4_source_eval.py) on identical windows.
This small example deliberately reuses the two development windows.

```python
import json
from pathlib import Path
from scripts.qwen4_source_eval import evaluate

run = Path("runs/qwen4-source-11gb-001")
training = json.loads((run / "training.json").read_bytes())
records = json.loads(Path("source/sources.json").read_bytes())["records"]
development = [row for row in records if row["split"] == "calibration"][6:8]
report = evaluate(
    "source", run / "model", training["manifest_sha256"], development, run / "dev",
)
quality = report["quality"]
print(quality["teacher_ppl"], quality["ppl"], quality["ppl_change_percent"])
print(quality["teacher_topk_tail_kl"], quality["top1_agreement"], report["routing"]["top8_overlap"])
```

Rank trials using development evidence and measured bytes. The scorer uses
full-vocabulary next-token loss for perplexity. KL uses the teacher's top 64
tokens and one tail bucket, a lower bound in nats. Top-1 agreement compares
token predictions. Top-8 overlap compares routed experts. A true
`numeric_rule_below_2_percent` here carries no freshness guarantee.

Teacher-forced scoring cannot detect generation loops. Before release, replay
the [coding cases](qwen4_repetition_2026_12_15.md) on the exact reloaded
candidate with repetition protection off. The existing server harness
expects a llama.cpp endpoint. Until a compatible generation backend is
verified for this package, record the repetition check as **unverified**.
The 12 GB and 15 GB recordings cannot qualify a new checkpoint.

## Compare combinations without another download

With the full DF11 cache on disk, generate a smaller working set for the
72-window experiment. The `rotation-dev.json` input is the pinned set of
64 development records. The other eight windows come from the calibration
split of `sources.json`. This command uses hard links to the compressed
non-table ranges and decodes the table one shard per worker. Use a fresh
directory on the same volume. No task below opens a confirmation split.

```bash
python -m scripts.qwen4_source_stream --df11 source --metadata source/sources.json \
  --records rotation-dev.json --cache diagnostic --workers 4
python -m scripts.qwen4_refinement_check --cache diagnostic --metadata source/sources.json \
  --records rotation-dev.json --train-windows 22 --tokens 64 --steps 16 \
  --gain --angles --learned-qat --output layer-zero-study
```

The second command fits all 256 experts of layer zero with matched budgets,
two selection windows and 48 comparison windows. The output distinguishes
fitting gains after quantisation from changing the rotation, codes or scales.
The original first 16 development windows join the six training windows.
Keep them out of comparisons for every arm.

To try just the fitted gains on a completed direct sign-table model, use
the SHA-256 digests returned by the stream and original training jobs.
The algorithm calibrates all experts in a layer jointly, folds their
gains into the existing down-projection scales, reloads those bytes and
keeps the change only if the selection error falls.

```python
import hashlib
import json
from pathlib import Path
from rotquant import sdk

raw = Path("diagnostic/stream.json").read_bytes()
assert hashlib.sha256(raw).hexdigest() == stream_digest
table_digest = json.loads(raw)["ple_sha256"]
base = Path("runs/qwen4-source-11gb-001/model")
gain = sdk.recover_qwen4_source(
    "diagnostic", "source/sources.json", "rotation-dev.json", base, "gains",
    ple_sha256=table_digest, manifest_sha256=base_digest, fit_windows=22,
)
pin = gain["manifest_sha256"]
print(sdk.qwen4_name(Path("gains/model"), pin).detailed_name)
packed = sdk.pack_qwen4_df11("gains/model", "transport", manifest_sha256=pin)
print(packed["source_bytes"], packed["artifact_bytes"], packed["archive_sha256"])
combined = sdk.pack_qwen4_df11("gains/model", "combined", manifest_sha256=pin, rans=True)
print(combined["artifact_bytes"], combined["rans_saved_bytes"])
print(sdk.qwen4_name(
    Path("gains/model"), pin, auxiliary=Path("combined/receipt.json"),
    auxiliary_sha256=combined["receipt_sha256"],
).detailed_name)
```

To refit the codes too, use a separate run with `steps=16`, `fit_slots=64`,
`refinement_rounds=2` and `refinement_moves=8`. Verify full-model results
independently. The gain-only path uses the existing codes. The transport
archive compresses remaining BF16 spans and must be unpacked for inference.
Version 2 also tries rANS on the byte streams for trits and JSON, 5-bit
codes, high bytes of FP16 values and the last byte of 17-byte table rows.
Blocks that would grow stay literal. The receipt includes the actual
framing cost. Restore using the pinned digests from the packing run

```bash
python -m scripts.qwen4_source_df11 --unpack combined/model.rqdf \
  --archive-sha256 "$ARCHIVE_SHA" --manifest-sha256 "$GAIN_SHA" --output restored
```

For the 12-arm comparison, set `BASE` to the original model directory and
`BASE_SHA`, `GAIN_SHA` and `PLE_SHA` to the retained manifest and table
digests above. Use the sign-table digest in the original model manifest
and the output SHA-256 printed by the probe for `PROBE_SHA`.

```bash
python -m scripts.qwen4_source_table_probe --source diagnostic/ple72.safetensors \
  --sign "$BASE/ple" --sign-sha256 "$SIGN_SHA" --output table-probe.safetensors
python -m scripts.qwen4_source_interventions --cache diagnostic --metadata source/sources.json \
  --records rotation-dev.json --start 16 --count 16 --ple-sha256 "$PLE_SHA" \
  --model "$BASE" --manifest-sha256 "$BASE_SHA" --recovered gains/model \
  --recovered-sha256 "$GAIN_SHA" --probe table-probe.safetensors \
  --probe-sha256 "$PROBE_SHA" --output comparisons
```

Give the agent `sdk.review_qwen4_interventions("comparisons/summary.json", sha256=summary_digest)`.
It checks the measured scores, computes joint effects and ranks the
candidate changes. This comparison uses full-vocabulary KL. The sign arm
uses the exported table. The trellis arms substitute only the rows touched
by these windows. A full trellis export needs its own size and reload check.

## Match the 12 GB expert budget from source

This research path targets the published model's 11,994,454,509-byte
limit. It reads the full pinned Qwen text cache, including the tokenizer,
and the 64 development records described above. Build the shared GGML
library at the checkout's pinned commit with
`bash scripts/build_rotquant_llama_cpp.sh`. The CPU encoder uses its
IQ primitives directly. No GGUF or Unsloth checkpoint enters training.

```bash
export OMP_NUM_THREADS=3
uv run --extra eval python -m scripts.qwen4_matched_study \
  --cache source --records rotation-dev.json --output matched-01 \
  --threads 4 --queries 3
```

The SDK exposes the same workflow. Use a different, unused output path
for each run. The plan reads local metadata only. The run performs a full
CPU build, including the table, and writes intermediate calibration traces.
It also creates a separate, self-contained export. Allow space for two
copies of the model if the filesystem lacks copy-on-write cloning.

```python
from pathlib import Path
from rotquant import sdk
from scripts.qwen4_matched_runtime import predict

plan = sdk.plan_qwen4_matched("source")
print(plan["projected_bytes"], plan["target"]["max_artifact_bytes"])
result = sdk.run_qwen4_matched(
    "source", records="rotation-dev.json", output="matched-02",
    threads=4, queries=3,
)
advice = sdk.review_qwen4_matched(
    Path(result["output"]) / "study/search.json", sha256=result["search_sha256"]
)
print(advice["next_experiments"])
# tokens is a batch of unpadded CPU int64 token IDs from the included tokenizer.
# logits = predict(result["model_path"], result["frozen_sha256"], tokens)
```

The optional `diagnostic_cache`, `probe` and `base` arguments reuse the
earlier teacher slice, a trellis lookup cache and the trial11 comparison
respectively. The first two must match the original digests. The probe
must also match every requested row of the newly packed table. The old
trial11 frames only add a reference arm to the expert experiment. Keep
the same thread settings across replay and search when staging them
separately. The final block must reproduce the cached states exactly.

The study assigns the 40 layers to three IQ precision bands and compares
teacher-guided alternatives for 12 experts at layers 0, 24 and 39. It
charges replacement bytes in addition to the original weights. Three
groups of 16 development windows drive prefix choice and Bayesian search.
Each search arm receives the same five anchors and the same number of
proposals. Only `study/search.json` goes into the proposal reviewer.

Use `summary.json` to identify the frozen `study/frozen/` package.
`check/comparison.json` reports the 16 separate development windows.
The optional [hybrid](../scripts/qwen4_matched_hybrid.py) and
[cross-domain](../scripts/qwen4_matched_domains.py) comparisons are
separate reporting jobs. Their results must stay out of proposal selection.
These exports use the Python CPU reader and have no release qualification
or native GGUF serving result. See the [matched study](qwen4_matched_2026_12_15.md).

### Adaptive direct IQ study

The [adaptive experiment](qwen4_adaptive_2026_12_15.md) builds on that
specific matched run. It needs its pinned direct trellis table, teacher
traces, calibration sample and previous frozen package. No hybrid checkpoint
or external quantised weights are required. The inputs include the original
Qwen BF16 cache, the same local WikiText-2 raw training Arrow file and the
pinned llama.cpp source checkout. The commands below expect a fresh directory
in `RUN`, the earlier matched run in `PARENT`, and the pinned development JSON
in `DEV`. Limit CPU threads for the native encoder and PyTorch separately.

```sh
export OMP_NUM_THREADS=4
OMP_NUM_THREADS=3 python -m scripts.qwen4_adaptive_probe --cache "$CACHE" \
    --previous "$PARENT" --output "$RUN/probe"
python -m scripts.qwen4_adaptive_trace --cache "$CACHE" --records "$DEV" \
    --wiki "$WIKI" --output "$RUN/traces"
python -m scripts.qwen4_adaptive_body --cache "$CACHE" --run "$RUN"
python -m scripts.qwen4_adaptive_build --cache "$CACHE" --parent "$PARENT" \
    --run "$RUN" --threads 10
python -m scripts.qwen4_adaptive_residual --cache "$CACHE" --run "$RUN" \
    --output "$RUN/residual" --threads 2
python -m scripts.qwen4_adaptive_search --cache "$CACHE" --parent "$PARENT" \
    --run "$RUN" --records "$DEV" --threads 4
```

This is a pinned research replay. The build checks the probe report and
calibration hashes, so changes to numeric kernels or input files may need a
new study. Use the optional `scripts.qwen4_adaptive_attribution` with
`--root "$RUN" --parent "$PARENT" --cache "$CACHE" --records "$DEV"`
to isolate errors in the body and final vocabulary projection.

Export the final digest printed by the residual command as `RESIDUAL_SHA256`
and the one printed by the search command as `EXPORT_SHA256`. The export
receipt contains the separate search digest used by the planning call.
Export the input path variables too so Python can read them.

```python
import json
import os
from pathlib import Path
from rotquant import sdk

run = Path(os.environ["RUN"])
export = json.loads((run / "study/export.json").read_bytes())
advice = sdk.review_qwen4_adaptive(
    run / "study/search.json", sha256=export["search_sha256"]
)
result = sdk.refine_qwen4_adaptive(
    os.environ["CACHE"], run=run, parent=os.environ["PARENT"],
    records=os.environ["DEV"], output=run / "refined",
    export_sha256=os.environ["EXPORT_SHA256"],
    residual_sha256=os.environ["RESIDUAL_SHA256"],
)
```

The proposal step consumes only the 16 search documents. The second call
measures the Bayesian and random proposals, tests the rank-12 correction,
and freezes a self-contained package at `refined/study/frozen`. The existing
`predict` function takes that path and `result["manifest_sha256"]`.
Only after freezing does the comparison open the other 32 C4 documents and
25 short domain texts. The comparison is development evidence. The two
functions leave confirmation and publication untouched.

## Redistribute the 12 GB expert budget

Start with the frozen adaptive package above. This [study](qwen4_adaptive_2026_12_15.md)
uses a single bank of binary residuals. Each residual adds one sign bit per
weight and one FP16 magnitude per 128 weights. The 12 GB experiments pay for
them by replacing the least used experts with binary weights. Both recipes
store all 40 layers. The second extends the first from 20 to 40 layers
eligible for reallocation.

```sh
export OMP_NUM_THREADS=3
python -m scripts.qwen4_tier --run "$RUN" --cache "$CACHE" \
    --output "$RUN/tiers/bank" --threads 3
python -m scripts.qwen4_exchange_study --run "$RUN" --cache "$CACHE" \
    --output "$RUN/exchange" --threads 3
python -m scripts.qwen4_exchange_study --run "$RUN" --cache "$CACHE" \
    --output "$RUN/exchange40" --threads 3 \
    --extend "$(jq -r .manifest_sha256 "$RUN/exchange/receipt.json")"
for study in exchange exchange40; do
    python -m scripts.qwen4_exchange_screen --root "$RUN" --parent "$PARENT" \
        --records "$DEV" --study-dir "$study" --threads 3
done
```

Save the two printed digests of `export.json` as `FIRST_PIN` and `SECOND_PIN`.
For a follow-up the optimiser can test changing the two groups' contributions
separately while holding routing and output calibration fixed. The script
exports a new package only if it beats its parent in the paired search.

```sh
python -m scripts.qwen4_exchange_gains --root "$RUN" --parent "$PARENT" \
    --records "$DEV" --first-pin "$FIRST_PIN" --second-pin "$SECOND_PIN"
```

For each frozen candidate, use the digest of its export receipt to run
the comparison once and the digest of its manifest for inference. Set
`BASELINE_PIN` to the earlier adaptive result's `comparison_sha256`.
The following example runs the second exchange. Use `exchange` and
`FIRST_PIN` for the first, or `group_gains` and its returned digest if
the follow-up produced an export. Export the shell variables first.

```python
import json
import os
from pathlib import Path
import torch
from scripts import qwen4_exchange_screen as exchange

root, parent, dev, cache = [Path(os.environ[k]) for k in ("RUN", "PARENT", "DEV", "CACHE")]
study = "exchange40"
digest = exchange.verify(
    root, os.environ["SECOND_PIN"], parent, dev, cache,
    os.environ["BASELINE_PIN"], study_dir=study, threads=3,
)
manifest = json.loads((root / study / "export.json").read_bytes())["manifest_sha256"]
logits = exchange.predict(root / study / "frozen", manifest, torch.tensor([[1, 2, 3]]))
```

## Compare the same residuals at 13 GB and 14 GB

These controls retain the original IQ weights of the less frequently
used experts. Both budgets include the entire adaptive base.

```sh
python -m scripts.qwen4_tier_search --run "$RUN" --parent "$PARENT" \
    --records "$DEV" --output "$RUN/tiers/study" --threads 3
tiers="$RUN/tiers/study"
python -m scripts.qwen4_tier_check --small "$tiers/13" --large "$tiers/14" \
    --small-pin "$(jq -r '.["13"].manifest_sha256' "$tiers/export.json")" \
    --large-pin "$(jq -r '.["14"].manifest_sha256' "$tiers/export.json")" \
    --baseline "$RUN/refined/check/comparison.json" --baseline-pin "$BASELINE_PIN" \
    --cache "$CACHE" --parent "$PARENT" --records "$DEV" \
    --output "$RUN/tiers/check" --threads 3
```

Call `scripts.qwen4_tier.predict` with the 13 or 14 directory, the corresponding
`tier.json` digest and a CPU tensor of unpadded token IDs. Both prediction APIs
return last-position logits. These are CPU research loaders. The following
11 GB confirmation workflow uses a different package format.

## Spend lossless storage savings without replacing specialists

This experiment uses the frozen adaptive package and the residual bank above.
It fits a **transfer** limit. The inference loader expands the model first.
The first command verifies the adaptive package's encoded size. The second
uses that measurement to allocate corrections with the same ordering as the
13 GB control. Store their printed digests in `AUDIT_PIN` and `BUDGET_PIN`
respectively.

```sh
python -m scripts.qwen4_adaptive_entropy --run "$RUN" --output "$RUN/entropy-audit.json"
python -m scripts.qwen4_entropy_budget --run "$RUN" --audit-pin "$AUDIT_PIN" \
    --output "$RUN/budget"
python -m scripts.qwen4_entropy_stream --root "$RUN/budget" --pin "$BUDGET_PIN"
python -m scripts.qwen4_budget_check --root "$RUN/budget" --manifest-pin "$BUDGET_PIN" \
    --parent "$PARENT" --cache "$CACHE" --records "$DEV" --baseline-pin "$BASELINE_PIN" \
    --output "$RUN/budget-check" --threads 4
```

The stream command encodes the full model, counts bytes, checks file hashes
after decoding and returns the stream SHA-256. To retain the stream, append
`--output "$STREAM"` with a new path. To restore the file, use the two
independent pins and a fresh output directory.

```sh
python -m scripts.qwen4_entropy_stream --restore "$STREAM" --pin "$BUDGET_PIN" \
    --stream-sha256 "$STREAM_SHA256" --output "$RESTORED"
```

Use `scripts.qwen4_entropy_budget.predict` with the expanded directory,
budget manifest pin and a CPU token tensor. Count the complete expanded
directory against a deployment limit. The proof for a storage limit is
the stream writer's measured byte count and digest.

### Spend protected BF16 savings on individual expert projections

The [12 GB projection study](qwen4_projection_2026_12_16.md) starts with
the frozen direct IQ build from the adaptive study. It requires its traces,
the matched study's teacher trajectories, the pinned lossless BF16 cache,
the original development records, the WikiText training file and the same
llama.cpp revision used by the direct IQ encoder. No GGUF enters the build.
Use a fresh directory for `P`. The loader counts every file in the final
package at full length even on filesystems that share cloned extents.
Budget for every retained export and intermediate layer set on filesystems
without cloning. Each complete text package is about 12 GB. Check the
actual free space on the destination volume before starting another build.

```sh
P=$(mktemp -d runs/qwen4-projection-XXXXXXXX)
python -m scripts.qwen4_projection_body --base "$RUN" --cache "$CACHE" \
    --output "$P/rebalanced"
python -m scripts.qwen4_projection_trace --cache "$CACHE" --records "$DEV" \
    --output "$P/traces"
python -m scripts.qwen4_projection_build --base "$RUN" --cache "$CACHE" \
    --run "$P" --threads 2
python -m scripts.qwen4_projection_search --base "$RUN" --cache "$CACHE" \
    --parent "$PARENT" --records "$DEV" --run "$P" --output "$P/study"
python -m scripts.qwen4_projection_distill --cache "$CACHE" --records "$DEV" \
    --wiki "$WIKI" --parent "$PARENT" --study "$P/study" \
    --pin "$(jq -er .manifest_sha256 "$P/study/result.json")" --output "$P/distill"
PIN=$(jq -er .manifest_sha256 "$P/distill/result.json")
python -m scripts.qwen4_projection_check --root "$P/distill/frozen" \
    --manifest-pin "$PIN" --baseline "$RUN/refined/check/comparison.json" \
    --parent "$PARENT" --cache "$CACHE" --records "$DEV" --output "$P/transfer"
```

`RUN` is the adaptive run and `PARENT` is the matched run. The trace loader
finds WikiText under the standard Hugging Face datasets cache. Set
`HF_DATASETS_CACHE` if needed and point `WIKI` at the same train Arrow file.
The builder checks the experiment's pinned calibration config. A different
corpus, tokenizer or source revision needs a separate study.

To replay a self-contained package on the CPU, use its recorded manifest
digest from a trusted result receipt. Supply unpadded CPU int64 token IDs.

```python
from scripts import qwen4_projection as projection
from scripts import qwen4_matched_runtime as runtime

manifest = projection.load(model_dir, manifest_pin)
states, routes, head = projection.forward(model_dir, manifest, tokens)
logits = runtime.logits(manifest["config"], head, states[0], manifest["profile"][-1])
```

### Compare smaller corrections and an independently fitted output layer

Run these optional experiments with the same `P` and `PIN`. The output
fit uses only the training-frequency prefix and calibration samples. Its
four vocabulary vectors are stored as FP16. If the original model wins,
the command writes a result without exporting a duplicate.

```sh
python -m scripts.qwen4_projection_sparse --base "$RUN" --run "$P" --cache "$CACHE" \
    --pin "$PIN" --output "$P/neurons"
python -m scripts.qwen4_projection_output --model "$P/distill/frozen" --pin "$PIN" \
    --train "$HISTORY/recovery/train/shard-prefix.bin" --cache "$CACHE" \
    --records "$DEV" --wiki "$WIKI" --parent "$PARENT" --output "$P/output"
```

The entropy trial stores rANS-coded expert weights in each layer file.
The loader reconstructs one layer at a time. On this run the output
calibration passed the selection check, so we used its manifest pin.
Omit `--calibration-pin` when testing the entropy variant without it.
The encoder checks that the next layer write leaves at least 16 GiB free.

```sh
python -m scripts.qwen4_projection_sparse --base "$RUN" --run "$P" --cache "$CACHE" \
    --pin "$PIN" --entropy --calibration-pin "$(jq -er .manifest_sha256 "$P/output/result.json")" \
    --output "$P/entropy"
for study in neurons output entropy; do
    test -f "$P/$study/frozen/manifest.json" || continue
    python -m scripts.qwen4_projection_check --root "$P/$study/frozen" \
        --manifest-pin "$(jq -er .manifest_sha256 "$P/$study/result.json")" \
        --baseline "$RUN/refined/check/comparison.json" --parent "$PARENT" \
        --cache "$CACHE" --records "$DEV" --threads 2 --output "$P/${study%s}-transfer"
done
```

The optional second fit starts with the calibrated entropy package. It
fits multiplicative updates to the existing gains on the new student
activations. It keeps the head calibration fixed during model selection.
When the parent wins, only the selection and result records are written.

```sh
python -m scripts.qwen4_projection_distill --refit --threads 3 \
    --cache "$CACHE" --records "$DEV" --wiki "$WIKI" --parent "$PARENT" \
    --study "$P/entropy" --pin "$(jq -er .manifest_sha256 "$P/entropy/result.json")" \
    --output "$P/refit"
if test -f "$P/refit/frozen/manifest.json"; then
    python -m scripts.qwen4_projection_check --root "$P/refit/frozen" \
        --manifest-pin "$(jq -er .manifest_sha256 "$P/refit/result.json")" \
        --baseline "$RUN/refined/check/comparison.json" --parent "$PARENT" \
        --cache "$CACHE" --records "$DEV" --threads 2 --output "$P/refit-transfer"
fi
```

### Protect the code specialists at 12 GB

Use the preceding direct-source runs, the original Qwen cache and a
fresh study directory. Keep the calibration, evaluation and reservation
files separate. These commands require the original layer files and
traces. Archived score summaries alone cannot reconstruct a model.

```bash
set -eo pipefail
T=$(mktemp -d runs/qwen4-codedown-XXXXXXXX)
PIN=$(jq -er .manifest_sha256 "$P/distill/result.json")
CAL=$(jq -er .manifest_sha256 "$P/output/result.json")
python -m scripts.qwen4_down_probe --base "$RUN" --run "$P" --cache "$CACHE" \
    --output "$T/down" --threads 2
for arm in model ridge; do
    flags=()
    if [[ $arm == ridge ]]; then flags=(--ridge-top 48); fi
    python -m scripts.qwen4_projection_sparse --base "$RUN" --run "$P" \
        --cache "$CACHE" --pin "$PIN" --entropy --code-down --threads 4 \
        --calibration-pin "$CAL" "${flags[@]}" --output "$T/$arm"
done
```

The first arm reserves all 512 down columns for the most code-specific
expert per layer, ranked on calibration traffic. The other arm also
refits the down matrices of frequent experts and the selected code
specialists before allocating the residuals. Check `protected_down`
and `refitted_down` in the results for actual coverage. A layer can
fall back to its parent if the validation check fails.

Collect the inputs of the original entropy model once. Use the digest
printed by the collector to pin the traces. These comparators change
the attention and vocabulary weights separately from the expert weights.

```bash
function study_pin() { jq -er .manifest_sha256 "$1/result.json"; }
TRACE=$(python -m scripts.qwen4_projection_activations --model "$P/entropy/frozen" \
    --cache "$CACHE" --records "$DEV" --wiki "$WIKI" --threads 3 \
    --output "$T/traces" | tee "$T/trace.log" | tail -1)
python -m scripts.qwen4_projection_linear --model "$P/entropy/frozen" \
    --pin "$(study_pin "$P/entropy")" --cache "$CACHE" --threads 3 \
    --traces "$T/traces" --trace-pin "$TRACE" --output "$T/linear"
python -m scripts.qwen4_projection_extended --model "$T/linear/frozen" \
    --pin "$(study_pin "$T/linear")" --cache "$CACHE" --records "$DEV" \
    --wiki "$WIKI" --threads 3 --output "$T/extended"
python -m scripts.qwen4_projection_combine --experts "$T/model/frozen" \
    --expert-pin "$(study_pin "$T/model")" --attention "$T/linear/frozen" \
    --attention-pin "$(study_pin "$T/linear")" --output "$T/joint"
python -m scripts.qwen4_projection_combine --experts "$T/ridge/frozen" \
    --expert-pin "$(study_pin "$T/ridge")" --attention "$T/extended/frozen" \
    --attention-pin "$(study_pin "$T/extended")" --linear-root "$T/linear/frozen" \
    --output "$T/combined"
python -m scripts.qwen4_ple_compensate --model "$T/ridge/frozen" \
    --pin "$(study_pin "$T/ridge")" --cache "$CACHE" --records "$DEV" \
    --wiki "$WIKI" --threads 3 --output "$T/ple"
```

Pair each complete development replay with the pinned entropy control.
The reporter rechecks the receipts and selects on development scores
alone. A model must improve code perplexity and avoid regressions on
both C4 and the pooled domain set. Among qualifying models, lowest C4
perplexity wins. Stop if no model qualifies.

```bash
BASE="$P/entropy-transfer/comparison.json"
BASE_SHA=6d05fb21e82a02ca7d70bc462f0750428e2deb48bbc2a7314aa9e48173ace6ff
arms=()
for arm in model ridge linear extended joint combined ple; do
    test -f "$T/$arm/frozen/manifest.json" || continue
    dest="$arm-transfer"
    if [[ $arm == model ]]; then dest=transfer; fi
    digest=$(python -m scripts.qwen4_projection_check --root "$T/$arm/frozen" \
        --manifest-pin "$(study_pin "$T/$arm")" --parent "$PARENT" \
        --baseline "$RUN/refined/check/comparison.json" --threads 3 \
        --cache "$CACHE" --records "$DEV" --output "$T/$dest" \
        | tee "$T/$dest.log" | tail -1)
    python -m scripts.qwen4_projection_pair --baseline "$BASE" \
        --baseline-sha256 "$BASE_SHA" --candidate "$T/$dest/comparison.json" \
        --candidate-sha256 "$digest" --output "$T/$arm-paired.json"
    arms+=(--arm "$arm=$digest")
done
report=(--run "$T" --baseline "$BASE" "${arms[@]}")
python -m scripts.qwen4_codedown_report "${report[@]}" --output "$T/development.json"
winner=$(jq -er .development.ranking.selected "$T/development.json")
```

Use the confirmation procedure below with the selected
`"$T/$winner/frozen"`, its pinned manifest and `"$T/confirmation"`.
Include every previous lock. Keep the digest printed by that one
confirmation as `CONFIRM_SHA` even if the numerical target is missed.
Recreate the paired aggregate with the same arm pins.

```bash
python -m scripts.qwen4_codedown_report "${report[@]}" --winner "$winner" \
    --fresh-sha256 "$CONFIRM_SHA" --output "$T/aggregate.json"
```

### Confirm the 12 GB projection package

Set `HISTORY`, `LEDGER`, `PREFIX` and `PREFIX_SHA` from the original
confirmation history, shared SQLite ledger and an independently hashed
8 MiB prefix of an unused English C4 shard. Supply every prior lock,
starting with the four reservations for shards 00517 through 00520.
Include the lock of every later attempt even if its scoring failed.
The 16 December experiments reserved 00521 for the first distilled
candidate, 00522 for the [combined code-specialist model](qwen4_codedown_2026_12_16.md)
and 00523 and 00524 for the [two joint code models](qwen4_joint_codes_2026_12_16.md).
The [activation study](qwen4_activation_2026_12_17.md) reserved 00525
for `jointSplit`. Include its `confirmation/lock.json` with the other
eight locks in every subsequent run. Renaming a shard or
changing the formatting of the same model manifest cannot qualify it
for a second trial.

```bash
args=(--history "$HISTORY" --ledger "$LEDGER" --prefix "$PREFIX"
      --records "$DEV" --cache "$CACHE" --wiki "$WIKI")
for lock in "${LOCKS[@]}"; do args+=(--exclude-lock "$lock"); done
python -m scripts.qwen4_projection_holdout preflight "${args[@]}"
python -m scripts.qwen4_projection_holdout confirm "${args[@]}" \
    --prefix-sha256 "$PREFIX_SHA" --model "$P/distill/frozen" --manifest-pin "$PIN" \
    --threads 4 --chunk-size 8 --output "$P/confirmation"
```

Preflight checks history without reading the proposed prefix. Confirmation
pins the model, excludes prior URLs and shared 13-token spans, then reserves
512 URL and token-window pairs before either forward pass. Both the point
change and the one-sided 95% upper bound must fall strictly below 2%.
A completed numerical miss records `confirmed.json` and returns status 2.
Keep that directory private and outside optimisation inputs.

To reproduce the aggregate study report, save the SHA-256 printed by
`confirm` as `CONFIRM_SHA`. The reporting command checks the frozen
manifest, reservation, token identities, score hashes and paired losses
before exporting summary metrics. It requires the first distilled
candidate's confirmation. It reports subsequent experiments separately.

```sh
python -m scripts.qwen4_projection_report --root "$P" \
    --confirmation-sha256 "$CONFIRM_SHA" --output "$P/aggregate.json"
```

### Localise the remaining error and test gate and up scales

The [component diagnostic](qwen4_codedown_2026_12_16.md#what-explains-the-remaining-loss)
uses only C4 development windows 16–31. The gate pilot and build read the
calibration traces. They require the preceding direct combined package.
Keep this later experiment separate from the original seven-arm ranking.
The original confirmation belongs exclusively to `combined`.

```bash
args=(--model "$T/combined/frozen" --pin "$(study_pin "$T/combined")" --cache "$CACHE")
python -m scripts.qwen4_projection_attribution "${args[@]}" --parent "$PARENT" \
    --records "$DEV" --output "$T/attribution.json"
python -m scripts.qwen4_gate_probe "${args[@]}" --base "$RUN" --run "$P" \
    --output "$T/gate-pilot.json"
python -m scripts.qwen4_gate_refit "${args[@]}" --base "$RUN" --run "$P" \
    --output "$T/gate"
gate_digest=$(python -m scripts.qwen4_projection_check --root "$T/gate/frozen" \
    --manifest-pin "$(study_pin "$T/gate")" --parent "$PARENT" \
    --baseline "$RUN/refined/check/comparison.json" --threads 3 \
    --cache "$CACHE" --records "$DEV" --output "$T/gate-transfer" \
    | tee "$T/gate-transfer.log" | tail -1)
python -m scripts.qwen4_projection_pair \
    --baseline "$T/combined-transfer/comparison.json" \
    --baseline-sha256 "$(tail -1 "$T/combined-transfer.log")" \
    --candidate "$T/gate-transfer/comparison.json" --candidate-sha256 "$gate_digest" \
    --output "$T/gate-paired.json"
```

### Optimise the integer gate and up codes together

Start from the direct `combined` study above. This uses the original Qwen
BF16 archive, the two calibration trace sets, a C++17 compiler and the same
pinned GGML library as the direct encoder. Keep the [source-tier
experiment](qwen4_tier_sample.md) outside this pipeline.

```bash
set -eo pipefail
J=$(mktemp -d runs/qwen4-gate-codes-XXXXXXXX)
model=(--model "$T/combined/frozen" --pin "$(study_pin "$T/combined")"
       --cache "$CACHE" --threads 3)
fit=("${model[@]}" --base "$RUN" --run "$P")
student_pin=$(python -m scripts.qwen4_gate_student "${model[@]}" \
    --records "$DEV" --wiki "$WIKI" --output "$J/student" \
    | tee "$J/student.log" | tail -1)
student=(--student "$J/student" --receipt "$student_pin")

function fit_joint_codes() {
    local name=$1 pilot=$2 digest
    shift 2
    digest=$(python -m scripts.qwen4_gate_codes "${fit[@]}" "$@" \
        --output "$J/$pilot.json" | tee "$J/$pilot.log" | tail -1)
    python -m scripts.qwen4_gate_codes_build "${fit[@]}" "$@" --top 48 \
        --pilot "$J/$pilot.json" --pilot-pin "$digest" --output "$J/$name"
}
fit_joint_codes direct pilot
fit_joint_codes residual residual-pilot --strategy residual "${student[@]}"
python -m scripts.qwen4_gate_router "${fit[@]}" "${student[@]}" --output "$J/router"
```

The first pilot uses BF16 calibration traces. The second captures the
compressed model's own activations and weights the objective by its route
probabilities. Both retain sparse corrections and compete with the original
blocks. The independent router fit can move experts into or out of the top
eight. Each build requires a fresh destination. A run with no qualifying
layer produces no challenger.

```bash
baseline="$T/combined-transfer/comparison.json"
arms=()
for arm in direct residual router; do
    digest=$(python -m scripts.qwen4_projection_check --root "$J/$arm/frozen" \
        --manifest-pin "$(study_pin "$J/$arm")" --parent "$PARENT" \
        --baseline "$RUN/refined/check/comparison.json" --threads 3 \
        --cache "$CACHE" --records "$DEV" --output "$J/$arm-transfer" \
        | tee "$J/$arm-transfer.log" | tail -1)
    python -m scripts.qwen4_projection_pair --baseline "$baseline" \
        --baseline-sha256 "$(tail -1 "$T/combined-transfer.log")" \
        --candidate "$J/$arm-transfer/comparison.json" --candidate-sha256 "$digest" \
        --output "$J/$arm-paired.json"
    arms+=(--arm "$arm")
done
rank_pin=$(python -m scripts.qwen4_gate_rank --root "$J" --baseline "$baseline" \
    "${arms[@]}" --output "$J/rank-v1.json")
joint_report=(--root "$J" --baseline "$baseline" --ranking "$J/rank-v1.json" --pin "$rank_pin")
development_pin=$(python -m scripts.qwen4_gate_report "${joint_report[@]}" \
    --output "$J/development.json")
jq '.winner' "$J/rank-v1.json"
```

A null winner means none of the candidates lowered C4 perplexity while
holding pooled domain perplexity at or below the parent. The ranker
reports code separately. For a new study, prepare an unused `PREFIX`
and `PREFIX_SHA` and update `LOCKS` with every earlier reservation as in
the [projection confirmation procedure](#confirm-the-12-gb-projection-package).
The historical winner has already consumed its confirmation. Replay
its saved report using the digest from its existing `fresh.log`.

```bash
fresh_args=()
if joint_winner=$(jq -er '.winner.name' "$J/rank-v1.json"); then
    joint_pin=$(jq -er '.winner.manifest_sha256' "$J/rank-v1.json")
    confirm=(--history "$HISTORY" --ledger "$LEDGER" --prefix "$PREFIX"
             --records "$DEV" --cache "$CACHE" --wiki "$WIKI")
    for lock in "${LOCKS[@]}"; do confirm+=(--exclude-lock "$lock"); done
    python -m scripts.qwen4_projection_holdout preflight "${confirm[@]}"
    rc=0
    python -u -m scripts.qwen4_projection_holdout confirm "${confirm[@]}" \
        --prefix-sha256 "$PREFIX_SHA" --model "$J/$joint_winner/frozen" \
        --manifest-pin "$joint_pin" --output "$J/confirmation" --threads 4 \
        --chunk-size 8 > "$J/fresh.log" 2>&1 || rc=$?
    if [[ $rc != 0 && $rc != 2 ]] || [[ ! -s $J/confirmation/confirmed.json ]]; then
        echo "Incomplete confirmation. Keep its reservation and log." >&2
        exit 1
    fi
    fresh_args=(--fresh-sha256 "$(tail -1 "$J/fresh.log")" --development-pin "$development_pin")
fi
python -m scripts.qwen4_gate_report "${joint_report[@]}" --output "$J/report.json" "${fresh_args[@]}"
```

### Test smaller integer groups on development data

The follow-up keeps the shared scale for each 256-weight block while
allowing 32-weight groups to change independently. The IQ1_M layout
interleaves its scale nibbles with the per-group codes. Verify that
native GGML decoding matches the selected codes and the original scales.
Use the top 16 experts plus code specialists in both the pilot and the
build. Only selected experts are expanded. On APFS the writer clones
the source and rewrites the header and final stream, keeping unchanged
extents shared. The size limit still counts every file in full.

```bash
python -m pytest -q tests/test_qwen4_gate_codes.py tests/test_qwen4_gate_refit.py
fine_fit=(--model "$T/combined/frozen" --pin "$(study_pin "$T/combined")"
          --cache "$CACHE" --threads 2 --base "$RUN" --run "$P" --strategy fine)
fine_pin=$(python -m scripts.qwen4_gate_codes "${fine_fit[@]}" \
    --output "$J/fine-pilot.json" | tee "$J/fine-pilot.log" | tail -1)
python -m scripts.qwen4_gate_codes_build "${fine_fit[@]}" --top 16 \
    --pilot "$J/fine-pilot.json" --pilot-pin "$fine_pin" --output "$J/fine"
```

Use the development comparison and pairing commands above with
`arm=fine` and a new output for each receipt. Compare once more with
`$J/direct-transfer/comparison.json` as the baseline to see whether
the smaller groups improve on the first winner. Add `--arm fine` to
the earlier list to write a separate `rank-v2.json`. Retain the first
ranking, its aggregate and its confirmation with their original pins.
Do not reuse the previous confirmation to choose the next candidate.

For a new winner, keep its independent reports in a new directory.
The follow-up uses the same development comparisons and adds the
first joint-code reservation to the list of excluded locks.

```bash
mkdir "$J/followup"
fine_rank=$(python -m scripts.qwen4_gate_rank --root "$J" --baseline "$baseline" \
    --arm direct --arm residual --arm router --arm fine --output "$J/rank-v2.json")
fine_report=(--root "$J" --baseline "$baseline" --ranking "$J/rank-v2.json"
             --pin "$fine_rank" --evaluation-root "$J/followup")
fine_dev=$(python -m scripts.qwen4_gate_report "${fine_report[@]}" \
    --output "$J/followup/development.json")
jq '.winner' "$J/rank-v2.json"
```

If `fine` qualifies and wins, use a new prefix and its SHA-256, the
winner's manifest, and `"$J/followup/confirmation"` as the destination
for the same confirmation procedure. Save the printed digest as
`FINE_CONFIRM_SHA`. An already confirmed winner cannot be tested again.

```bash
python -m scripts.qwen4_gate_report "${fine_report[@]}" --development-pin "$fine_dev" \
    --fresh-sha256 "$FINE_CONFIRM_SHA" --output "$J/followup/report.json"
```

For the calibration-only extension, use the same `fine_fit` arguments.
The extra settings penalise each proposed change by 2 or 4 times its
squared output movement, alongside the previous 0, 0.25 and 1.

```bash
strong_pin=$(python -m scripts.qwen4_gate_codes "${fine_fit[@]}" --stronger-penalties \
    --output "$J/strong-pilot.json" | tee "$J/strong-pilot.log" | tail -1)
```

When space permits, use the build command with the same flag, the new
pilot and its digest, `--top 16` and an unused output path. The builder
checks the penalty set and both local panels against the pilot before
writing a model.

### Compare wider coverage with stronger penalties

Use the same combined BF16 parent and the two pinned pilots from the
previous section. The comparison model is `fine`. It is the reference for
both development panels even though the two new builds start from
`combined`. Calibration uses the original training traces only.

```bash
set -eo pipefail
C=$(mktemp -d runs/qwen4-coverage-XXXXXXXX)
reference="$J/fine-transfer/comparison.json"
reference_pin=cfd55e64afa282b3a868a7417d903e8f22495a241f22e13dbf5b76ccf6ca111b
python -m scripts.qwen4_gate_codes_build "${fit[@]}" --strategy fine --top 48 \
    --pilot "$J/fine-pilot.json" --pilot-pin "$fine_pin" --output "$C/wider"
python -m scripts.qwen4_gate_codes_build "${fit[@]}" --strategy fine --top 16 \
    --stronger-penalties --pilot "$J/strong-pilot.json" --pilot-pin "$strong_pin" \
    --output "$C/strong"
python -m scripts.qwen4_coverage_mix "${fit[@]}" \
    --strong "$C/strong/frozen" --strong-pin "$(study_pin "$C/strong")" \
    --wider "$C/wider/frozen" --wider-pin "$(study_pin "$C/wider")" \
    --output "$C/mix"
```

For an exact replay, the original pilots above each used the busiest
16 experts plus specialists. The full builds recomputed all calibration
scores on the requested cohorts. For new studies, give both the pilot
and builder the same explicit `--top` value. This creates a v2 pilot
receipt that rejects mismatched coverage. The final arm, `wide-strong`,
applies the full five-penalty grid to the wider cohort. To reproduce it,
use the `strong` command with `--top 48` and a new output at
`"$C/wide-strong"`. Score it alongside the earlier challengers.

The mix compares complete gate and up pairs in descending order of
routing mass. A replacement must reduce the combined error of the active
experts on both fitting sets. Each later decision includes the effects of
earlier changes. The layer check compares all three proposals with the
parent on the same expert subset and the same general and code examples.
This matters because error ratios computed for 16 and 48 experts use
different denominators. The final selection uses full-model perplexity.

### Rebuild the experts from Q4 as an independent comparison

The optional hybrid uses the first shard of UD-Q4_K_XL. The body, n-gram
table, calibration and sparse correction addresses come from the direct
parent. The Q4 experiment rebuilds the 10,240 routed experts and their
correction values. It cannot replace the direct winner.

```bash
python -m scripts.qwen4_q4_source download --output "$C/q4.gguf"
python -m scripts.qwen4_q4_build --base "$RUN" --run "$P" \
    --model "$T/combined/frozen" --pin "$(study_pin "$T/combined")" \
    --source "$C/q4.gguf" --threads 3 --output "$C/q4"
```

The download resumes an incomplete `.part` and checks the complete shard
against its expected size and SHA-256. A build interrupted between layers
can be continued with `--resume` and the original inputs. For storage
constrained machines generate a tensor index once on a machine that has
the verified first shard.

```bash
python -m scripts.qwen4_q4_source index --source "$C/q4.gguf" --output "$C/q4.index.json"
```

Save the printed SHA-256 independently. Replace the build's source
argument with `--source "$C/q4.index.json" --index-sha256 "$INDEX_PIN"`.
This mode checks the index, loads each bank from the sibling directory
`q4.index.json.banks/` if available, and streams missing banks from the
pinned Hub revision. Each bank must match the recorded digest before
decoding. The complete GGUF mode runs offline after download.

### Rank the coverage experiments

Use a separate fresh destination for each study. Remove `q4` from the
loop and omit `--hybrid q4` for a direct-only study. For a hybrid-only
study use just `q4` and omit all three `--arm` arguments.

```bash
for arm in wider strong mix q4; do
    digest=$(python -m scripts.qwen4_projection_check --root "$C/$arm/frozen" \
        --manifest-pin "$(study_pin "$C/$arm")" --parent "$PARENT" \
        --baseline "$RUN/refined/check/comparison.json" --threads 3 \
        --cache "$CACHE" --records "$DEV" --output "$C/$arm-transfer" \
        | tee "$C/$arm-transfer.log" | tail -1)
    python -m scripts.qwen4_projection_pair --baseline "$reference" \
        --baseline-sha256 "$reference_pin" --candidate-sha256 "$digest" \
        --candidate "$C/$arm-transfer/comparison.json" --output "$C/$arm-paired.json"
done
coverage=(--root "$C" --baseline "$reference")
rank_pin=$(python -m scripts.qwen4_coverage_rank "${coverage[@]}" \
    --arm wider --arm strong --arm mix --hybrid q4 --output "$C/rank.json")
summary=("${coverage[@]}" --ranking "$C/rank.json" --pin "$rank_pin")
dev_pin=$(python -m scripts.qwen4_coverage_report "${summary[@]}" \
    --output "$C/development.json")
jq '{winner,eligible,hybrid_eligible:.hybrid.eligible}' "$C/rank.json"
```

For a ranking with direct challengers, the offline diagnostic verifies the
same receipts and reports top-eight expert overlap by ten-layer group.
It also computes perplexity if the best complete package could be chosen
separately for each document after observing all the losses. This uses
the direct challengers and the top-16 control only. It never chooses a
winner or reads confirmation documents.

```bash
python -m scripts.qwen4_coverage_diagnostic "${summary[@]}" \
    --output "$C/diagnostic.json"
jq '.c4.oracle_change_percent, .c4.routing.fine' "$C/diagnostic.json"
```

Advance only a new package with lower C4 perplexity and no higher pooled
domain perplexity than `fine`, within 11,994,454,509 bytes. The code
screen inside each paired file is a separate diagnostic. If the winner
is null, stop before confirmation. Otherwise use the winner's name and
manifest digest from the frozen ranking for the
[one-use comparison](#confirm-the-12-gb-projection-package). Pass **all**
prior locks and a new prefix. With its output at `$C/confirmation`,
verify the resulting receipt and export only the aggregates.

```bash
python -m scripts.qwen4_coverage_report "${summary[@]}" \
    --development-pin "$dev_pin" --fresh-sha256 "$CONFIRM_SHA" --output "$C/report.json"
```

An independently eligible hybrid needs its own reservation, evaluation
directory and unused shard. Supply its own frozen development report
and `--evaluation-root` with `--confirm-hybrid` to verify that receipt.
Keep confirmation data outside all optimisation and adviser inputs.

### Test stricter layer choices or replace the output calibration

For the layer ablations use the same `C`, `J` and base variables. Run the
pairing loop above on each new model with the same `fine` reference.
Rank all of the original arms alongside the new ones, with a new output
path for each ranking and development report. The ranker checks the
parents, layer choices, model digests and identical teacher windows.
Use the arm names below to select the matching validation rules.

```bash
wide_pin=$(study_pin "$C/wider")
strong_model_pin=$(study_pin "$C/strong")
siblings=(--fine "$J/fine" --wider "$C/wider" --wider-pin "$wide_pin")
for depth in all early late; do
    name=$depth
    if [ "$depth" = all ]; then name=consensus; fi
    python -m scripts.qwen4_coverage_consensus "${siblings[@]}" --depth "$depth" \
        --output "$C/$name"
done
python -m scripts.qwen4_coverage_consensus "${siblings[@]}" \
    --strong-pin "$strong_model_pin" --output "$C/combined"
balance=("${siblings[@]}" --base "$RUN" --run "$P" --cache "$CACHE" --threads 3)
python -m scripts.qwen4_coverage_balance "${balance[@]}" --output "$C/balance"
python -m scripts.qwen4_coverage_balance "${balance[@]}" --min-gain 0.01 --output "$C/strict"
```

* `consensus` requires the wider search to beat the combined parent
  on every general and code calibration window. Otherwise it keeps
  `fine`. The early and late tests apply the same rule to layers 0–19
  and 20–39 respectively. `combined` uses `strong` as the fallback.
* `balance` compares the two models on the **same active experts**
  against BF16. It widens only where the general and multilingual errors
  decrease and the mean error ratio for code, maths and tool use is at
  most one. `strict` requires more than 1% less error in each of those
  five groups. An identical package produces no new model to evaluate.

The head experiment uses the direct winner of the original three-way
coverage comparison. Keep `fine` if none qualified. The model uses the
same experts, vocabulary weights and n-gram table. At each scale the
search fits output corrections on 64 training windows, then scores the
inherited and replacement corrections on 32 internal selection windows.
It always applies the correction once after scaling the logits.

```bash
selected=$(jq -r '.winner.name // empty' "$C/rank.json")
source_arm="$J/fine"
if [ -n "$selected" ]; then source_arm="$C/$selected"; fi
python -m scripts.qwen4_coverage_head --model "$source_arm/frozen" \
    --pin "$(study_pin "$source_arm")" --cache "$CACHE" --records "$DEV" \
    --wiki "$WIKI" --train "$HISTORY/recovery/train/shard-prefix.bin" \
    --threads 3 --output "$C/head"
```

Here `rank.json` denotes the first ranking of `strong`, `wider` and
`mix`. Use the actual file name from the initial ranking command.
Skip the head replay if `head/result.json` has no winner. Confirmation
always uses the final development ranking across all measured direct
arms. Keep this search separate from the hybrid screen.

### Isolate routing and expert error on the top-16 control

The capture step replays the unchanged `fine` package through layer 29.
It saves the native routed inputs, expert IDs, probabilities and outputs
at layer 17 and layers 20–29. The replay uses only the final 12 validation
windows from `qwen4_gate_student.inputs`. It requires about 280 MB of
trace space in addition to the 16 GiB runtime reserve.

Use the original adaptive calibration run for `RUN`, the projection
calibration run for `P`, and the joint-code run for `J`. The inputs are
the lossless BF16 archive, pinned rotation development records and the
WikiText training file used above. Keep the output separate from all
three runs.

```bash
set -eo pipefail
probe=$(mktemp -d runs/qwen4-dispatch-XXXXXXXX)
capture_pin=$(python -Bu -m scripts.qwen4_coverage_capture \
    --model "$J/fine/frozen" --cache "$CACHE" --records "$DEV" --wiki "$WIKI" \
    --threads 4 --output "$probe/fine-capture" | tee "$probe/capture.log" | tail -1)
python -Bu -m scripts.qwen4_coverage_dispatch \
    --model "$J/fine/frozen" --cache "$CACHE" --base "$RUN" --run "$P" \
    --folder "$probe/fine-capture" --receipt "$capture_pin" --threads 4 \
    --output "$probe/dispatch.json" | tee "$probe/dispatch.log"
jq '.layers["23"]' "$probe/dispatch.json"
```

The second step first reproduces the observed expert output. It compares
three substitutions against the original BF16 mixture before the shared
expert is added. `teacher_route` uses the teacher's IDs and probabilities
on the compressed inputs. `teacher_input_and_route` also replaces those
inputs with the stored teacher features. `teacher_experts` changes only
the expert matrices. All three keep the control's expert gains. Each
ratio divides the altered output's mean squared error by the native
error for the same layer and panel. Values below one mean lower error.
These calibration measurements never enter the development ranking.

### Fit teacher-guided activation corrections

Start with the original direct `fine` package from the joint integer
search. Use the same `J`, `RUN`, `P`, `CACHE`, `DEV` and `WIKI` as the
preceding replay. Here `capture_dir` and `capture_pin` refer to the
12-window FP32 capture and its receipt. The new student capture includes
84 fitting windows and 12 validation windows. It stores BF16 input
features, native route IDs and probabilities. It cannot substitute for
the older `combined` traces. The loader checks the checkpoint and token
hashes separately.

```bash
set -eo pipefail
A=$(mktemp -d runs/qwen4-activation-XXXXXXXX)
fine=5b68b915d870df9d34e550d21ccf0bd6796b0ef01646e105f3d2b1febe7ff654
capture_dir="$probe/fine-capture"
student_pin=$(python -Bu -m scripts.qwen4_gate_student \
    --model "$J/fine/frozen" --pin "$fine" --cache "$CACHE" \
    --records "$DEV" --wiki "$WIKI" --output "$A/student" --threads 5 \
    | tee "$A/student.log" | tail -1)
fit_pin=$(python -Bu -m scripts.qwen4_activation_fit \
    --base "$RUN" --run "$P" --folder "$A/student" --receipt "$student_pin" \
    --threads 3 --output "$A/fit" | tee "$A/fit.log" | tail -1)
common=(--model "$J/fine/frozen" --root "$A" --student-pin "$student_pin" --fit-pin "$fit_pin")
teacher=(--base "$RUN" --run "$P" --cache "$CACHE")
python -Bu -m scripts.qwen4_activation_iq "${teacher[@]}" --model "$J/fine/frozen" \
    --capture "$capture_dir" --capture-pin "$capture_pin" --top 16 --threads 3 \
    --scales "$A/fit/pilot.safetensors" --scale-pin "$(jq -er .pilot "$A/fit/receipt.json")" \
    --output "$A/iq.json"
validation=(--folder "$capture_dir" --receipt "$capture_pin" --threads 4)
python -Bu -m scripts.qwen4_activation_probe "${common[@]}" "${teacher[@]}" \
    "${validation[@]}" --output "$A/probe.json"
cross_pin=$(python -Bu -m scripts.qwen4_activation_cross "${common[@]}" "${teacher[@]}" \
    "${validation[@]}" --output "$A/cross-fit" | tee "$A/cross-fit.log" | tail -1)
```

The pilot compares layer 23 with a matched identity re-encode. The
folded build uses the fitted slopes on the original Qwen BF16 gate and
up columns before quantisation. It takes a layer only if the stored
candidate fits its byte allowance and improves routed output MSE on
both validation groups. A stopped build can continue with the same
arguments and `--resume`.

The runtime variants keep all expert matrices unchanged. The diagonal variants store
40 × 2,048 FP16 scales, INT8 offsets and 40 FP32 offset steps. The
default scope corrects only the inputs to the routed experts. With
`--normalize`, the corrected vector regains the input token's original
norm. `--strength` interpolates from the identity before packing.
Both development and chunked confirmation use these stored values.
These packages use the Python CPU projection loader.

The two probes replay the same 11 layers with the control's own expert
choices and probabilities. Check `.summary.general` and `.summary.code` in
`probe.json` and `cross-fit/receipt.json`. The first compares seven settings
of the channel corrections. The second fits the teacher's residual from
the student's input using rank-three ridge regression. It stores a pair
of FP16 matrices per layer, replacing the diagonal coefficients. Its six
settings vary correction strength and norm preservation. Both probes
compare local routed output error. Only the full-model comparison measures
how the correction affects later routing and perplexity.

```bash
python -Bu -m scripts.qwen4_activation_build "${common[@]}" \
    --name unit --method affine --normalize
python -Bu -m scripts.qwen4_activation_build "${common[@]}" \
    --name slope --method slope --strength 0.25
python -Bu -m scripts.qwen4_activation_iq_build "${common[@]}" "${teacher[@]}" \
    --name folded --threads 4
middle=()
for i in 17 {20..29}; do middle+=(--layer "$i"); done
python -Bu -m scripts.qwen4_activation_build "${common[@]}" \
    --name cross --method cross --strength 1 --cross-pin "$cross_pin"
for amount in 25 50; do
    python -Bu -m scripts.qwen4_activation_build "${common[@]}" \
        --name "middle$amount" --method slope --strength "0.$amount" "${middle[@]}"
done
folded_pin=$(jq -er .manifest_sha256 "$A/folded/result.json")
both=("${common[@]}" --folded-pin "$folded_pin")
untouched=()
for i in 17 {20..29}; do
    if jq -e --arg i "$i" '.selected[$i] == null' "$A/folded/result.json" >/dev/null; then
        untouched+=(--layer "$i")
    fi
done
python -Bu -m scripts.qwen4_activation_build "${both[@]}" \
    --name joint25 --method slope --strength 0.25 "${middle[@]}"
if (( ${#untouched[@]} )); then
    python -Bu -m scripts.qwen4_activation_build "${both[@]}" \
        --name jointSplit --method slope --strength 0.25 "${untouched[@]}"
fi
python -Bu -m scripts.qwen4_activation_build "${both[@]}" \
    --name foldcross --method cross --strength 1 --cross-pin "$cross_pin"
```

The shared pass below checks every package separately, decodes each
common layer once and branches when the first correction takes effect.
The two panels keep their original sequence lengths. Once separated,
the models retain their own hidden states and routing choices. Use the
serial check for different banks. To combine corrections, pass
`--folded-pin "$(jq -er .manifest_sha256 "$A/folded/result.json")"`
to the runtime builder under a new name. Include the original folded
arm in the ranking alongside that combination.

Omit any arm that produced no change. Add any further trial names to the
same ranking before confirmation.

```bash
reference="$J/fine-transfer/comparison.json"
reference_pin=cfd55e64afa282b3a868a7417d903e8f22495a241f22e13dbf5b76ccf6ca111b
rank_args=(--root "$A" --baseline "$reference")
shared=(--parent "$PARENT" --baseline "$RUN/refined/check/comparison.json"
        --cache "$CACHE" --records "$DEV" --threads 5)
for arm in unit slope folded; do
    check_pin=$(python -Bu -m scripts.qwen4_projection_check --root "$A/$arm/frozen" \
        --manifest-pin "$(jq -er .manifest_sha256 "$A/$arm/result.json")" \
        "${shared[@]}" --output "$A/$arm-transfer" \
        | tee "$A/$arm-transfer.log" | tail -1)
    python -B -m scripts.qwen4_projection_pair --baseline "$reference" \
        --baseline-sha256 "$reference_pin" --candidate-sha256 "$check_pin" \
        --candidate "$A/$arm-transfer/comparison.json" --output "$A/$arm-paired.json"
    rank_args+=(--arm "$arm")
done
score_activation_group() {
    local group=$1 arm check_pin
    shift
    local arms=()
    for arm in "$@"; do arms+=(--arm "$arm"); done
    python -Bu -m scripts.qwen4_activation_sweep --root "$A" "${shared[@]}" \
        "${arms[@]}" | tee "$A/sweep-$group.log"
    for arm in "$@"; do
        check_pin=$(tail -1 "$A/sweep-$group.log" | jq -er --arg arm "$arm" '.[$arm]')
        python -B -m scripts.qwen4_projection_pair --baseline "$reference" \
            --baseline-sha256 "$reference_pin" --candidate-sha256 "$check_pin" \
            --candidate "$A/$arm-transfer/comparison.json" --output "$A/$arm-paired.json"
        rank_args+=(--arm "$arm")
    done
}
score_activation_group middle cross middle50 middle25
joint=(joint25)
if (( ${#untouched[@]} )); then joint+=(jointSplit); fi
score_activation_group joint "${joint[@]}" foldcross
development_pin=$(python -B -m scripts.qwen4_activation_rank "${rank_args[@]}" \
    --output "$A/development.json")
jq '.development.winner' "$A/development.json"
python -B -m scripts.qwen4_coverage_diagnostic --activation --root "$A" \
    --baseline "$reference" --ranking "$A/development.json" \
    --pin "$development_pin" --output "$A/diagnostic.json"
```

The diagnostic takes the lowest loss for each development document
across the control and all challengers. It bounds what choosing a
package per document could achieve with hindsight. It never changes
which single package was selected.

For a non-null winner use its directory and manifest digest with the
[projection confirmation procedure](#confirm-the-12-gb-projection-package).
Pass `--development-pin "$development_pin"` to the confirmation command.
It checks the chosen package and binds the complete ranking to the lock
before opening the new documents. Write to `$A/confirmation`, keep the
lock on every outcome and use the
printed confirmation digest even when the numerical check exits with
status 2. Then verify the frozen pre-confirmation report and the result.

```bash
python -B -m scripts.qwen4_activation_rank "${rank_args[@]}" \
    --development-pin "$development_pin" --fresh-sha256 "$CONFIRM_SHA" --output "$A/report.json"
```

### Test expert gains against the teacher's own dispatch

Use the original `fine` model, its paired calibration features and the
validation capture above. The fit predicts the sum of the BF16 expert
outputs at the teacher's own inputs and routing probabilities. It retains
the compressed model's own inputs and routes on the student side. The
gain-only builder takes 40% of the fitted update where both panels
improve mean squared error and mean cosine similarity. It leaves the
existing attention, n-gram table, projections and runtime profile alone.

Keep this follow-up separate from the first nine candidates. It never
reads the fresh results. The private gain receipt contains fitted
vectors. The development report exports aggregate calibration scores.

```bash
gain_pin=$(python -Bu -m scripts.qwen4_activation_gain "${common[@]}" \
    "${teacher[@]}" "${validation[@]}" --output "$A/gain.json" \
    | tee "$A/gain.log" | tail -1)
arm=gainDamped
python -Bu -m scripts.qwen4_activation_gain_build --model "$J/fine/frozen" \
    --receipt "$A/gain.json" --pin "$gain_pin" --output "$A/$arm"
check_pin=$(python -Bu -m scripts.qwen4_projection_check --root "$A/$arm/frozen" \
    --manifest-pin "$(jq -er .manifest_sha256 "$A/$arm/result.json")" \
    "${shared[@]}" --output "$A/$arm-transfer" | tee "$A/$arm-transfer.log" | tail -1)
python -B -m scripts.qwen4_projection_pair --baseline "$reference" \
    --baseline-sha256 "$reference_pin" --candidate-sha256 "$check_pin" \
    --candidate "$A/$arm-transfer/comparison.json" --output "$A/$arm-paired.json"
mkdir "$A/gain-round"
python -B -m scripts.qwen4_activation_rank --root "$A" --baseline "$reference" \
    --arm "$arm" --output "$A/gain-round/development.json"
```

### Report regressions to the optimisation agent

For a projection, exchange or entropy-budget comparison, pass the path and the digest
printed by the comparison step. This returns paired changes against
adaptive IQ for C4, the pooled domain set and each of the five groups.
The agent can flag a C4 gain that hides a regression elsewhere. The
diagnostic returns no individual document scores, chooses no model
and rejects confirmation reports.

```python
from rotquant import sdk

diagnostic = sdk.review_qwen4_transfer(
    root / "budget-check" / "comparison.json", sha256=comparison_digest
)
print(diagnostic["regressions"], diagnostic["c4_gain_with_domain_loss"])
```

## Confirm one frozen candidate

The [confirmation workflow](../scripts/qwen4_source_holdout.py) checks
perplexity only. Freeze one completed 40-layer export within its budget
and at most 11 GB. Keep its `training.json` and manifest digest. Exclude all
confirmation text, per-document scores and aggregate results from the
optimiser and any agent proposing the next experiment.

1. On the ledger host, use the original shared SQLite ledger with the prior
   reservations intact. The history directory needs `inputs.zip`,
   `tokenizer.json`, the original `previous/{holdout,holdout15}/` records
   and prefixes, and `recovery/{archive,train,dev,final}/shard-prefix.bin`.
   Supply the first 8 MiB of an unused English C4 shard after 00516, under
   its original filename, and an independently verified SHA-256. Repeat
   `--exclude-lock` for each later reservation, including shards 00517, 00518
   and 00519. The selector filters matching 13-token spans in those locked
   windows. The shared ledger separately reserves 512 URLs and their exact
   token windows together. Keep the returned lock digest. A missing ledger
   or overlapping split blocks the run.
2. Transfer the frozen lock and digest to the CUDA worker. Score only the
   specified package against the pinned BF16 teacher. Keep the returned
   receipt digest and send `receipt.json`, `report.json` and `nll.safetensors`
   back to the ledger host. Retain the raw worker files for audit.
3. Finish against the original ledger. Use fresh output paths on both hosts.

```bash
# Ledger host
uv run --extra eval python -m scripts.qwen4_source_holdout prepare \
  --training "$RUN/training.json" --history "$HISTORY" --ledger "$LEDGER" \
  --exclude-lock "$LOCK_00517" --exclude-lock "$LOCK_00518" --exclude-lock "$LOCK_00519" \
  --prefix "$PREFIX" --prefix-sha256 "$PREFIX_SHA256" --output "$LOCK"

# CUDA worker, with PIN set to the digest printed by prepare
uv run --extra eval python -m scripts.qwen4_source_holdout score \
  --cache source --model "$RUN/model" --lock "$LOCK" --pin "$PIN" --output "$SCORED"

# Ledger host, with DIGEST set to the digest printed by score
uv run --extra eval python -m scripts.qwen4_source_holdout finish \
  --lock "$LOCK" --pin "$PIN" --ledger "$LEDGER" --scored "$SCORED" \
  --digest "$DIGEST" --output "$RUN/confirmation.json"
```

The controller recomputes the paired result from 65,024 next-token losses
per model. Both the relative perplexity increase and its one-sided 95%
document-bootstrap upper bound must be strictly below 2%. Check
`confirmed_below_2_percent` in the final receipt. A valid failing comparison
writes the receipt and exits with code 2. Preserve it. A changed candidate
needs a new, disjoint reservation, even after an interrupted attempt.
