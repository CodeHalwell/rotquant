# Allocate 10–11 GB across Qwen4 expert layers

The [allocator](../scripts/qwen4_source_allocate.py) compares three bit budgets
per layer. It starts from the pinned Qwen BF16 text recipe. It uses the earlier
11 GB trial's development measurements and never opens a confirmation report.
The [source SDK guide](qwen4_source_sdk.md) covers the baseline and the final
qualification process.

## Design

[GEMQ](https://proceedings.mlr.press/v306/deng26t.html) investigates global
expert allocation and routing changes at low precision. Here the solver moves
bytes across all 40 layers and keeps the routers in BF16. Each layer uses a
single frame size per projection so the loader can stack all 256 experts.
[MxMoE](https://proceedings.mlr.press/v267/duanmu25a.html) studies how
projection sensitivity and expert use affect mixed precision. This search
keeps the recipe's extra ternary capacity for down projections. It varies gate/up
and down together by 80 and 160 ternary rows respectively, or 7.8125 percentage
points each. A move costs or releases exactly 4,718,592 bytes across one layer.

For each choice, the solver subtracts the uniform control's error on the same
examples. It minimises the sum of each layer's worst paired change across the
available groups. Dynamic programming compares the exact integer frame costs
including masks, rotations, scales, padding and checksums. It prefers fewer
changes on ties. The original allocation remains feasible.

## Offline proposal

Set `TRIAL` to the archived `trial11` directory. The proposal needs
`model/manifest.json` and the 40 original `layerNN.json` files. Their SHA-256
pins cover the manifest and the concatenated layer receipts in numeric order.
No model payloads are needed for this step. Use a new output outside the trial.

```bash
uv run --offline --no-sync python -m scripts.qwen4_source_allocate \
  --run "$TRIAL" --budget 11000000000 --output allocation.json \
  --manifest-sha256 1b0494075aef2d959d3e6b0ae648b386870fde5caa684c9768b0a71bb115b931
```

The historical trial measured one precision per layer. It recorded per-expert
output NMSE on a mixture of routed and fill tokens. It recorded no per-expert
traffic trace. The offline proposal estimates local sensitivity by multiplying
each group's historical mean NMSE by `2^(-2 × change_in_bpw) − 1`. The slope
is an assumption. Use this result to prioritise an experiment. It cannot
establish that any error or perplexity decreased.

On the archived trial, 11 layers gained ternary rows, 11 lost rows and 18
stayed unchanged. Four disjoint groups of 64 experts per layer, grouped by
expert ID modulo four, tested sensitivity to which experts were included.
Re-solving with each group omitted and applying the assumed curve to that
group gave mean changes from −0.001102 to −0.000991 in the proxy. These groups
share the same input documents. The common assumed slope and equal byte
increments give the same moves at all three targets.

| Decimal target | Projected bytes including 12 MB reserve | Increase in routed bytes over uniform |
| --- | ---: | ---: |
| 10 GB | 9,999,125,586 | 0 |
| 10.5 GB | 10,499,308,626 | 0 |
| 11 GB | 10,999,471,186 | 0 |

## Routed development measurement

Add `--cache "$BF16"` to the allocation command on CUDA and use a different
output file. This requires the complete original cache. The probe fits three
fixed-rotation PTQ variants per layer, each on the first six calibration
windows. It reloads the frames and compares the weighted sums of the eight
dispatched experts on each of the remaining two calibration windows.
[MoEQuant](https://arxiv.org/abs/2505.03804) motivates accounting for
unequal expert coverage and token affinity. Here each token contributes its
actual router weights, including interference between different expert errors.
The original teacher supplies the trajectory and routes. This cannot measure
downstream rerouting in the student.

The two measured changes replace the assumed curve in the objective.
`leave_one_group_out_mean_delta` now reports how the choice from each
development window performed on the other. Check both values for reversals.
Use the last output line as `PIN`. Preserve the original JSON bytes.

```bash
uv run --offline --no-sync python -m scripts.qwen4_source_train \
  --cache "$BF16" --output "$NEW_RUN" --budget 11000000000 --mode sign \
  --allocation allocation.json --allocation-sha256 "$PIN"
```

Compare the resulting packed QAT model with a uniform control at the same
budget, seed and training settings. Rank by full-model development perplexity
and coding replays before freezing a single candidate. The final measured
package size and separate fresh confirmation determine qualification.

## Optional diagnostics cache

The [streamer](../scripts/qwen4_source_stream.py) downloads original weight
ranges and keeps 974 non-table files totalling 70,075,214,360 bytes under
`source/`. It needs additional space for transient table shards, compact rows
and a 32 GiB reserve. The two inputs below are from the archived source study.

If you have the [full DF11 teacher](qwen4_source_sdk.md#capture-the-teacher-once-with-dfloat11),
add `--df11 "$TEACHER"` to the command below. That mode reads the
verified compressed ranges locally. It needs a fresh diagnostics directory
on the same filesystem and stores only new compact rows and small receipts
in addition to the hard links.

```bash
uv run --extra eval python -m scripts.qwen4_source_stream \
  --metadata "$STUDY/run-info/sources.json" --records "$STUDY/rotation-dev.json" \
  --cache "$NEW_DIAGNOSTICS_CACHE" --workers 4
```

Repeat with `--resume` after an interruption. The streamer validates completed
files and reuses compact table parts. It writes `ple72.safetensors` with sorted
global IDs, the exact requested BF16 rows for eight calibration and 64
development windows, and one sampled bias per shard. The last output line is
the digest of `stream.json`. This restricted cache supports diagnostics on
those windows only. The allocator's CUDA probe and source trainer require the
complete BF16 cache.
