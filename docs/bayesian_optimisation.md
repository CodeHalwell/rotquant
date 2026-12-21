# Bayesian optimisation for compression

Use Bayesian optimisation when a full evaluation is expensive and neighbouring recipes are likely to behave similarly. Measure a simple baseline alongside it. Compare the cost of finding a good **reloaded model**. A search can look impressive by rediscovering cheap variants of the same forward pass.

## Decide what one experiment costs

| Operation | Treatment |
| --- | --- |
| Estimate bytes, check tensor shapes and kernel support | Reject infeasible points before fitting. |
| Sweep a logit multiplier on saved logits | Score the whole sweep within a single forward pass on development data. |
| Change routing, rotations, codes or gains | Recompute downstream activations and routing. Amortise unpacking over a batch of recipes. |
| Change packing losslessly | Check every restored byte, size and decode time. Reuse the original quality result only after exact reconstruction. |
| Change the evaluation data, teacher, tokeniser, context or precision | Start a new study. Compare the same settings again to link the two studies. |

Keep a measurement for the unmodified teacher and the current best student. Count elapsed time, peak host/device memory, actual artefact bytes and model passes as well as the number of suggestions. Repeated seeds on one cached grid measure search behaviour on that grid. They do not give independent evidence of model quality.

## Define the objective before searching

Minimise mean next-token negative log likelihood (NLL) under a complete byte cap. For unequal document lengths divide total loss by total scored tokens. Perplexity is `exp(NLL)`. The change relative to a fixed teacher is `100 * expm1(student_nll - teacher_nll)` percent. Average losses before taking the exponential. Preserve document-level losses so a paired bootstrap can resample the same documents for both models.

At each cap retain the measured size versus NLL frontier. Lower the cap and repeat. Keep repetition, finite logits, exact reload, context support and available memory as separate checks. Track teacher KL, top-1 agreement and routing overlap alongside NLL. A scalar weighted sum can hide a regression.

Use independent data for fitting, selecting settings, checking a frozen exported model and release confirmation. Lock document identities and token ranges before running. A check used to adjust settings becomes development data. Keep fresh confirmations out of both the adviser and agent context. The Qwen4 release gate requires a relative perplexity increase and its one-sided 95% upper bound below 2%, plus the applicable behaviour checks.

If a frozen model loses its advantage, replay the actual export on the original screen. A lost advantage there points to a mismatch between proxy and export. An advantage that survives there but disappears on separate documents points to split sensitivity. In the [Qwen4 study](qwen4_bayesian_2026_12_15.md) the same packed checkpoint changed from −4.63% against its parent on eight search windows to +0.85% on 32 other windows. Check ranking stability across multiple development groups before allocating more search trials.

## Start on a supported dense model

Prepare local inputs using the [study workflow](studies.md). A development-only example follows.

```bash
uv run --no-sync rotquant study recipes/local-dense.json \
  --model ./models/small-dense --offline --tiers RQ4 --rounds 8 --bayes \
  --data "$inputs/batch-0/development.jsonl" \
  --holdout-ledger runs/holdouts.sqlite3 --output-root runs
```

The optional [study adviser](../rotquant/study.py) explores adjacent widths, rotation trials, refinement sites, RTN versus GPTQ and refitting within the tier. It first gathers three eligible recipes. The first model-guided choice can therefore occur in round four. It fits the log perplexity ratio to the teacher and skips failed coding checks and over-budget measurements. An inconclusive coding reference stops the tier. The usual planner remains the default.

## Connect a new family through Python

Use [sdk.propose_search](../rotquant/search.py) to choose one unmeasured configuration from a finite pool. The adapter owns calibration, export, inference and all quality gates. The example uses illustrative measurements. Replace both digest variables with the measured source and development protocol SHA-256 strings.

```python
from rotquant import sdk

points = {"w3": [3, 2], "w4": [4, 2], "w5": [5, 2]}  # width, rotation trials
sizes = {"w3": 800_000_000, "w4": 960_000_000, "w5": 1_200_000_000}
observed = {"w3": dict(
    split="development", source_sha256=source_pin, dev_sha256=dev_pin,
    scored_tokens=2032, nll=3.12, artifact_bytes=811_000_000,
)}
step = sdk.propose_search(points, sizes, observed, max_bytes=1_000_000_000)
assert (step["next_id"], step["leader"]) == ("w4", "w3")
```

The wider recipe is over budget and only one pending point fits. With more candidates the default adviser draws five seeded warm-up points before using the surrogate. Repeat with unchanged IDs, coordinates and protocol. Append each evaluation to `observed`. `next_id=None` means no eligible point remains. `leader` refers to the best measured NLL inside the cap. `frontier` lists successively larger non-dominated artefacts. A measured overshoot stays in history and is excluded from the frontier. Report `quality_passed=None` until an independent verification has succeeded.

Use a short vector of meaningful quantities. Scale counts with several orders of magnitude logarithmically and encode unordered alternatives with indicator variables. Remove settings with identical effective configurations, including knobs that do nothing for the chosen architecture. Express layer boundaries as fractions of depth and expert precision by routed mass or sensitivity band. Refit gains on each new model. Copy the experiment and controls across models, never their winning numbers.

| Family | First comparison | Additional measurement |
| --- | --- | --- |
| Dense | Matched bytes with fixed rotations, fitted rotations and code refinement | Output error and held-out NLL by precision band |
| Routed experts | Original, fitted gains, shared gain and depth-specific gains | Route overlap, unvisited experts and output error by routing frequency |
| Hybrid recurrent / attention | Preserve recurrent state and sensitive projections, then relax one group at a time | Long-sequence state drift and cached decode parity |
| Large embeddings or auxiliary tables | Vary table bits separately from backbone bits | Lookup parity, complete table bytes and rare-token losses |
| Vision and text | Start with a protected vision encoder and measure each modality separately | Image-conditioned quality as well as text quality |

When testing interactions, measure baseline, A, B and A+B at matched bytes on identical documents. Compute `loss_AB - loss_A - loss_B + loss_base` per document. Negative values favour combining the changes. Check a paired interval and reproduce the effect across layers and models before turning it into a default.

## How the adviser works

The [finite-pool optimiser](../rotquant/bayes.py) rescales active coordinates, standardises losses and fits an isotropic Matérn 5/2 Gaussian process. It chooses a length scale by marginal likelihood over six values. It maximises expected improvement for a minimisation problem, with seeded ordering to break ties. Flat losses use the seeded permutation. At most 256 measured points enter one fit, including the best, and all previous measurements remain ineligible for re-querying. Acquisition is scored in batches of 1,024. No model downloads or remote agent calls are required by the adviser.

For a control, use `method="random"` and the same seed, pool, initial design, budget and scorer. Match costly model passes or elapsed time as well as proposal counts. Stop if the pool is exhausted, the time budget has elapsed or marginal gains are smaller than the cost and uncertainty of repeating the comparison. Use small screens only after checking their rankings against complete model evaluations.

The design draws on [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944) and [Random Search for Hyper-Parameter Optimization](https://jmlr.org/papers/v13/bergstra12a.html). [BOHB](https://proceedings.mlr.press/v80/falkner18a.html) is a useful follow-up when cheap and expensive evaluations have demonstrably similar rankings. This implementation uses explicit evaluation stages and a fixed-fidelity surrogate.

## Qwen4 expert search from a RotQuant checkout

The [measured example](qwen4_bayesian_2026_12_15.md) uses the [direct BF16 pipeline](qwen4_source_sdk.md) and an existing 22-window gain-only recovery. Set `BASE` to the original model folder, `GAINS` to the recovery run containing `model/` and the layer receipts, and `RECORDS` to the pinned rotation development file. Use the two manifest digests recorded at export. Choose a fresh `RUN` directory.

```bash
python -m scripts.qwen4_gain_search --base "$BASE" --base-pin "$BASE_PIN" \
  --recovery "$GAINS" --recovery-pin "$GAINS_PIN" --records "$RECORDS" \
  --seed 17 --queries 4 --output "$RUN/search"
```

Save the printed SHA-256. The first pass scores eight controls. Each method gets four extra points. Within a Bayesian batch each pending point temporarily receives the best measured NLL. With `--resume "$RUN/search/search.json" --resume-pin "$SEARCH_PIN"` and a new output folder the same command scores just one additional pooled batch. Preserve the settings. Each continuation replays the recorded decisions and uses all earlier screen observations. The two original method leaders remain fixed. The chain stops after eight follow-ups. The optional `--native-threads 4` enables checked C++ CPU expert unpacking for group size 128, with a Torch fallback.

```python
from rotquant import sdk

plan = sdk.review_qwen4_gain_search(summary, sha256=search_pin)
print(plan["leaders"], plan["selected"], plan["next_experiments"])
export = sdk.export_qwen4_gain_profile(
    base, gains, run / "winner", summary=summary, sha256=search_pin,
)
```

Use the final search file and digest for both calls. The SDK verifies all proposals, document scores and rankings. It validates the recovered down projections against the original, folds the selected gains into the original scales in a single rounding and stores the selection hash in the manifest. The model stays in the Python research format. The parent and candidate share identical body and vocabulary tensors.

```bash
python -m scripts.qwen4_gain_compare --cache "$CACHE" --metadata "$METADATA" \
  --records "$RECORDS" --ple-pin "$PLE_PIN" --parent "$GAINS/model" \
  --parent-pin "$GAINS_PIN" --output "$RUN/reference"

python -m scripts.qwen4_gain_compare --cache "$CACHE" --metadata "$METADATA" \
  --records "$RECORDS" --ple-pin "$PLE_PIN" --parent "$GAINS/model" \
  --parent-pin "$GAINS_PIN" --output "$RUN/recheck" \
  --reference "$RUN/reference" --reference-pin "$REF_PIN" \
  --candidate "$RUN/winner/model" --candidate-pin "$WIN_PIN" --search "$SUMMARY"
```

The first command prepares BF16 and incumbent states using the diagnostic teacher cache and its original metadata. Keep the states private. Pass its printed digest as `REF_PIN`, the exported manifest digest as `WIN_PIN` and the final search JSON path as `SUMMARY`. The second command recomputes routing through all 40 layers of the frozen student and scores all three arms against the complete vocabulary. Its development comparison must stay out of the search loop. Keep teacher cache, deployable model, lossless transport archive, resident weights and KV cache as separate quantities.
