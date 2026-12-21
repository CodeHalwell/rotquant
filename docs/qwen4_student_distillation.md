# Teaching the 12 GB Qwen4 student

The frozen BF16 model supplies probabilities for all 248,320 token IDs. The
student starts at the [published 12 GB checkpoint](qwen4_blind.md). Only its
existing FP32 output calibration changes. Both the expert weights and routing
stay frozen. The package remains **11,994,454,509 bytes** if exported.

## T4 result on 15 December 2026

**Keep the published 12 GB model.** All 12 updates raised perplexity on
the 31 selection documents, even though 11 reduced full-vocabulary KL.
No candidate reached the second check. No weights were exported or deployed.

| Calibration on the same student | Selection PPL | Full KL in nats | Top-1 agreement |
| --- | ---: | ---: | ---: |
| Published | 16.559131 | 0.360979 | 73.305% |
| Full teacher step, lowest KL | 16.596538 | 0.354335 | 73.609% |
| Bias with count prior 64, lowest PPL among updates | 16.559482 | 0.360109 | 73.482% |

The run used 8,128 training targets and took 1,573.6 seconds on a Tesla T4.
Peak allocated memory was 6.152 GB. The published model's −0.198% difference
from BF16 here is a development measurement. The [fresh holdout
result](qwen4_fidelity_2026-12-15.md) remains +1.480%, with a +2.359% upper bound.

The next experiment should use development windows to locate layers with
the highest routing drift, then redistribute precision across their experts
at fixed bytes. The calibration experiment left every routing decision frozen.
Use new confirmation documents only after freezing the next selection.

The [full run record](../research/results/qwen4_distill_12gb_2026_12_15.json)
has SHA-256 `b46b976f8e9d0e745c7c54922f4ac89f228c873a7297e1537a8992acfbe81966`.
The local review verified the report and selection hashes and recomputed
the selection decision from all 13 score rows.

## Choosing a metric

Use held-out perplexity to test the budget of less than 2% degradation against
BF16. A close match to the teacher also matters for a compressed model.
Minimise KL divergence from the teacher to the student while checking that
perplexity improves and top-1 agreement holds steady.

| Measurement | What it tells us |
| --- | --- |
| Perplexity | How much probability the student assigns to the actual next tokens. A language-specific adjustment can improve it even if the student moves further from the teacher. |
| Full KL, nats | How far the student's probabilities move from the teacher's, including alternatives to the winning token. Lower is better. |
| Top-1 agreement | How often both choose the same most probable token. A near tie and a confident disagreement both count as one mismatch. |
| Task accuracy | Whether the model answers correctly on the intended task. This experiment measures next-token distributions only. |

The development experiment computes full KL at temperature 1. The larger
[fresh release evaluation](qwen4_fidelity.md) retains the top 64 teacher IDs
and pools the tail, giving a lower bound. Compare like with like.

## The experiment

1. Validate the pinned teacher, GGML decoder, published manifest and complete
   byte count. Replay each 40-layer model once on the same token windows. Save
   separate, hash-bound final activations for subsequent fitting.
2. Fit on 64 documents from English C4 shard 00514. At 127 predictions per
   document, this gives 8,128 teacher distributions. With the frequency prior
   and newline mask frozen, the remaining logit corrections are linear in
   their coefficients. Accumulate the exact gradients and six-variable
   softmax Hessian. Fit a damped Newton step and a separate diagonal step
   for vocabulary bias. Leave all 276 special and padding IDs unchanged.
3. Compare 12 predeclared variants with the original on 31 development
   documents from shard 00515. Exclude row 4130 because a passage also occurs
   in the corpus used to estimate the old frequency prior. Require lower
   negative log-likelihood, lower full KL and no decrease in top-1 agreement.
   Choose the lowest KL among qualifying variants. Keep the release if none
   qualify.
4. Record the selection and candidate bytes before checking the selected
   variant once on 64 separate development documents. This sample can veto a
   selection. It cannot select another variant. Both development samples
   have been used in earlier research. Neither can confirm the release target.
5. A passing development check permits an experimental export to an unused
   path. Serving requires a separately pinned canonical digest. Any release
   decision still requires fresh, pre-registered documents in the same
   holdout ledger and a one-sided 95% upper bound below +2%.

The six shared-update trials use full and half steps with teacher weights of
100%, 50% and 25%. The remaining weight is cross-entropy on observed tokens.
Three bias-only trials use count priors of 1, 8 and 64. Three more add each
bias step to the half step of the 50% teacher fit. The bias updates use
teacher probabilities in all six cases. A bias shift is capped at 0.35 logits.

## Reproduce

Use the CUDA and source-cache setup from the [fidelity recipe](qwen4_fidelity.md).
Point the 12 GB recipe at the released model, the source cache, GGML and
the recovery directory. The loader accepts the original train and dev
`records.json` files, or the pinned prefix bundle and both tokenizers.
`CHECK_DEV` must point to the 64-document `held/dev/records.json` from the
[blind development sample](qwen4_blind.md). Its SHA-256 is
`5d1fe4337290480ce2ce42b214b0fd4d0c4e40200b82e31deb5e6d809822d588`.

```bash
uv run --extra eval python -m scripts.qwen4_distill "$RECIPE" \
  --check-dev "$CHECK_DEV" --output "$RUN"
uv run --extra eval python -m scripts.qwen4_distill_review \
  --run "$RUN" --report-sha256 "$REPORT_SHA"
```

Use the report digest printed by the worker. A second fit can use
`--reuse "$RUN/cache" --pin "$CAPTURE_SHA"` with a new output directory and
the capture digest printed by the first pass. The review command works
without the activation cache. It checks both decisions and the stored head,
then reports paired uncertainty for the second development sample. Passing
`--model "$MODEL" --export "$NEW_DIR"` to the review command also writes a
verified sibling package if the development check passed. The original model
and its production allowlist stay unchanged.
