# Building a measured model catalogue

[Browse the two published Qwen4 releases](catalogue/README.md). Each card links to its evaluation, calibration method and pinned Hugging Face revision.

Generate another catalogue in a **new directory**. Run this from the repository root. It works offline and leaves the receipts untouched.

```bash
uv run python -m scripts.model_catalogue --output runs/catalogue-v1
```

Add any combination of local inputs. Repeat either flag for more studies or reports.

```bash
uv run python -m scripts.model_catalogue --output runs/catalogue-v2 \
  --study runs/study-example/study.json \
  --report runs/qwen4-12gb/scored/report.json \
  --report runs/qwen4-15gb/scored/report.json \
  --report RQ4=runs/sdk/summary.json \
  --report RQ3=runs/inkling/report.json \
  --report RQ1=runs/clef/report.json
```

Use `--no-history` to omit the two historical rows. Give the declared tier for each standalone SDK or specialist input. Studies carry their own tiers. A study needs its original directory tree, including the linked trial and confirmation receipts. A Qwen4 score can stand alone without a tier. Supported labels are **RQ1, RQ2, RQ3, RQ4, RQ5, RQ6 and RQ8**. They describe a recipe's target precision. Dividing eight times the complete artifact bytes by the total source parameter count gives effective bits per weight. The Qwen4 denominator covers 55,518,065,792 text weights including every expert and all n-gram embeddings.

## Reading the evidence

The output contains `README.md`, `frontier.svg`, `cards/` and a `rotquant-catalogue-v1` [manifest](catalogue/manifest.json). The manifest reports fractions for perplexity change and agreement, nats for KL and integer bytes for storage. The chart uses decimal GB, percentage change relative to each row's teacher and whiskers for the recorded interval or upper bound. Card numbers match the table.

| Evidence | Interpretation |
|---|---|
| Historical | Pinned [12 GB](qwen4_blind.md) and [15 GB](qwen4_14998_report.md) receipts on different C4 samples. Each has a two-sided paired interval. |
| Development | Selection measurements only. Green points are distinct Pareto choices within one study on the same source, selection windows and target count. Grey points are dominated. Blue points carry no rank. |
| Excluded | An unsuccessful trial. Kept for audit and omitted from the chart. |
| Unconfirmed | The receipt lacks qualifying evidence or missed a gate. Inspect the underlying report. |
| Verified | The supplied confirmation records a fresh holdout and a passing paired test with a one-sided 95% upper bound strictly below +2%, including any stricter configured limit. |

For the [Qwen4 protocol](qwen4_fidelity.md), inspect the teacher KL, top-1 agreement and stock and uncalibrated comparisons on the card. An absent control has no score. Teacher top-64 KL pools the tail and lower-bounds full-vocabulary KL. Clef uses decision probabilities. Inkling uses prompt perplexity. Expert overlays still need the source model. Overlay sizes and projected payload sizes never enter the complete-model plot. Scoring memory and timing apply to the evaluation workload. See the [serving guide](qwen4_quickstart.md) for hardware guidance.

The generator hashes the input reports and checks the pinned historical receipts. It trusts new local reports, checks the evidence they contain and does no independent model replay. Keep the originals and their holdout ledger. When sharing a catalogue, include the referenced reports or separately provide their SHA-256 digests. A verified receipt describes those specific holdouts and gates. It does not certify general task quality.
