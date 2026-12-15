# Qwen4-35B-A3B at 18 GB

**14 December 2026 · Colab NVIDIA L4 · 40 layers · text only**

[Interactive comparison](../research/results/qwen4_35b_a3b_routes_2026_12_14.html) · [Machine-readable scores](../research/results/qwen4_35b_a3b_routes_2026_12_14.json) · [Document investigation](qwen4_documents.md)

**The validation winner used 17,999,759,952 bytes. Perplexity changed by −0.19% on the 32 fresh windows and +0.85% across all 56 windows.** Both point estimates meet the requested limit. The earlier 24 windows still missed it at +2.25%. The paired 95% interval stayed below +2% on the fresh test and crossed it on the pooled sample.

The winner combines a routing-aware precision plan, conservative teacher-guided scale fitting and a rank-nine correction to the expert output. This was a checkpoint size target. The loaded model used 20.94 GB of GPU allocations with the n-gram table on the host.

## Teacher-guided route correction

A rank-nine correction fits in the 1,899,492 bytes left by Shrink. Each layer learns two FP16 matrices, 256 × 9 and 9 × 2,048, from the teacher's output minus the student output on the same hidden state and routes. The rank-constrained ridge fit uses the router probabilities as inputs. At inference, the current eight expert choices and their probabilities form a weighted sum of the corresponding coefficient rows. Multiplying this nine-dimensional vector by the basis gives the additive correction. No teacher is needed.

The 40-layer update reduced training residual squared error by 6.57%. Validation PPL was 27.1745 without a correction, 27.0171 at half strength and 26.5410 at full strength. The full-strength checkpoint used **17,999,759,952 bytes**, including the new file, manifest and tokenizer. It left 240,048 bytes under budget.

| C4 windows | Predictions | Source PPL | Corrected PPL | Change | Paired 95% interval | Top-eight overlap |
|---|---:|---:|---:|---:|---:|---:|
| Fresh 32 | 4,064 | 14.0262 | 13.9995 | −0.19% | −1.86% to +1.53% | 87.62% |
| Earlier 24 | 3,048 | 19.1955 | 19.6280 | +2.25% | −2.64% to +7.84% | 85.87% |
| All 56 | 7,112 | 16.0449 | 16.1812 | +0.85% | −1.52% to +3.58% | 86.87% |

The correction improved pooled perplexity by 1.17% relative to B18 (paired 95% interval −2.29% to +0.01%). It reduced warm decode speed from 7.16 to 6.95 tokens/s compared with Shrink. Prefill was 226.67 tokens/s. Persistent and peak allocations were 20.94 and 21.15 GB. Cached argmax matched the full sequence at 8/8 checked positions. A small negative fresh point estimate is consistent with sampling variation.

The two difficult documents still regressed with this checkpoint. They lost 33.73 and 55.22 nats respectively. Replacing the n-gram rows alone changed those figures to −1.92 and −1.89 nats. This intervention uses original weights and only diagnoses the failure.

## Four matched checkpoints

All four checkpoints were within three bytes of each other. Shrink had the lowest validation perplexity of the four. The old B18 and source passes reproduced every original token loss, expert choice and router probability exactly on the earlier 24 windows.

| Trial | Validation PPL | Fresh 32 PPL | Fresh change | Earlier 24 change | Pooled 56 change | Fresh top-eight overlap | Warm decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source | 28.523 | 14.0262 | — | — | — | — | — |
| B18 baseline | 27.637 | 14.1078 | +0.58% | +4.04% | +2.05% | 87.63% | 6.74 |
| Routed | 27.355 | 14.1228 | +0.69% | +2.70% | +1.55% | 87.48% | 6.97 |
| Distilled | 27.278 | 14.1808 | +1.10% | +3.30% | +2.04% | 87.64% | 7.17 |
| Shrink | 27.174 | 14.0596 | +0.24% | +2.84% | +1.34% | 87.79% | 7.16 |

The original model scored 19.1955 on the earlier windows and 16.0449 pooled. Shrink scored 19.7401 and 16.2605 respectively. Relative to B18, Shrink reduced pooled perplexity by 0.69% (paired 95% interval −1.58% to +0.22%). On the earlier documents the routing-only change helped more than adding either recovery setting. On the fresh documents B18 already met the 2% target.

The most aggressive scale fit reduced weighted squared expert output error by 55.13% on the fitting windows. Shrink reduced it by 40.44% and generalised better. The calibration metric alone would have selected the wrong model.

All 40 expert banks were resident on the GPU. Shrink used 20.94 GB of persistent GPU tensor allocations and peaked at 21.15 GB during timed generation. Median throughput was 227.62 prefill and 7.16 decode tokens/s. All three requests generated identical tokens. Cached and full-sequence argmax agreed on all eight checked positions for every checkpoint. The timing used the Transformers PyTorch fallback for the recurrent computation and convolution.

## Two documents explain the earlier regression

[The original investigation](qwen4_documents.md) located the failures on C4 rows 869 and 883. For Shrink those two windows contributed 81.18 of the 85.27 net excess nats on the earlier 24. The numbers below are the sum of next-token losses minus the source model's loss over 127 targets. Lower is better. Every intervention replays the same token sequence. The production score uses the compressed table and the model’s own router.

| Intervention | B18 row 869 | B18 row 883 | Shrink row 869 | Shrink row 883 |
|---|---:|---:|---:|---:|
| Normal checkpoint | +20.80 | +49.47 | +28.18 | +53.00 |
| Original routing decisions and probabilities | +16.37 | +49.90 | +22.32 | +51.61 |
| Original vocabulary head | +20.40 | +49.58 | +27.66 | +53.24 |
| Original n-gram rows | **−4.38** | **−13.19** | **+0.07** | **−1.24** |
| Original input embeddings | +21.93 | +50.28 | +27.99 | +50.83 |
| Original dense layers, retaining both quantised vocabularies and table | +23.12 | +52.12 | +31.32 | +55.43 |
| Everything original except routed experts | −6.85 | −13.22 | −0.54 | −0.28 |
| Same, with original routing decisions | −1.74 | −12.70 | +3.70 | −6.94 |

**Restoring the n-gram rows made the largest single difference on both documents.** On row 883 the correct target at position 126, “ the”, ranked 43rd with Shrink, 35th with the teacher's routes, and first with the teacher’s n-gram rows. “ Why” at position 77 moved from seventh to first when restoring the rows. On row 869, restoring the rows reduced excess loss from 28.18 to 0.07 nats. These controls require access to original weights and do not qualify as compressed models.

The effect varied by document. On the additional control row 872, the same table substitution increased Shrink's excess loss from 10.58 to 11.60 nats. Substituting the original routing decisions reduced it to 6.66. The [interactive view](../research/results/qwen4_35b_a3b_routes_2026_12_14.html) includes both comparison documents and early versus late routing.

## Can the table be repaired within the budget?

The 20 calibration windows made 40,960 n-gram lookups. They touched 37,931 distinct rows, of which 1,757 appeared more than once. We fitted maps from decoded rows to source rows and tested retaining exact BF16 copies of frequently used rows. Only the four validation windows decided whether a proposal progressed to full scoring.

| Parent | Table intervention | Validation PPL |
|---|---|---:|
| Shrink | Unchanged | 27.1745 |
| Shrink | Shared linear map | 27.1994 |
| Shrink | Separate map per head | 26.8321 |
| Shrink | 7,000 exact rows | 26.9944 |
| Shrink | Per-head maps and 5,000 exact rows | 27.0027 |
| Rank-nine correction | Unchanged | **26.5410** |
| Rank-nine correction | Seven-bit per-head maps | 26.5413 |

The 16 per-head maps improved Shrink. Their FP16 coefficients would exceed the space remaining after the rank-nine update. Packing at seven bits plus FP16 scales took 233,472 tensor bytes. Adding these maps to the rank-nine model changed validation PPL by +0.00027. They did not qualify for another test. No trial stores exact rows chosen from the problem documents.

The next useful test is to optimise the table for the effect each row has on its downstream projections. Use a new set of documents for confirmation. The two difficult rows are now diagnostic cases, and the four validation windows are too few to distinguish small changes reliably.

## How the checkpoints were built

* The source was the same pinned Qwen4-35B-A3B text model used in the [earlier size comparison](qwen4_hill_l4.md). It ran with the original BF16 parameters and FP32 computation. All 40 layers, 10,240 experts, the dense body, the untied output head, input vocabulary, 128 n-gram shards and tokenizer count towards the decimal 18 GB cap. The separate MTP layer is excluded throughout.
* B18 is the original balanced checkpoint. The loader reuses its W6 body and vocabularies and retains 58 ternary and 70 W2 n-gram shards. Rebuilding the table reproduced all 128 payload hashes after replaying the original ordering of safetensors metadata fields.
* The routing planner starts with the measured costs of the four original precision options for each gate, up and down projection. It prioritises experts whose outputs have a large effect on the next router’s centred logits, relative to how often the router uses them. This is a direct residual-path approximation. It omits intervening attention, normalisation and hyper-connections. Rare observations receive less weight. The final layer has no next router.
* The routed plan moves 3,603 of 30,720 projections while holding the expert payload at 10,597,122,048 bytes. It uses 1 ternary, 18,134 W2, 9,600 W3 and 2,985 W4 projections. All variants retain the same protected shared experts and router weights.
* Distilled and Shrink use the same routed symbols. Weighted ridge regression adjusts one FP16 scale per 128 weights using at most the 64 highest-probability examples for each expert. The down projection learns to predict the original expert output from the corrected gate and up activations. Updates stay between 0.5 and 1.5 times the previous scale and must reduce the weighted error after rounding. The two ridge penalties are 0.5 and 3.0.
* A final rank-nine fit learns a small additive correction to each layer’s output from its eight routing probabilities. It uses the frozen model selected by validation and predicts the teacher residual on the same hidden inputs and routes. We compare strengths 0, 0.5 and 1 on validation before deciding whether to package and score an additional checkpoint.

## Measurement

The first 20 C4 windows produced 819,200 expert assignments. Of these, 351,761 calls remained after the scale fitting cap. The teacher visited 8,900 of 10,240 experts. The remainder accounted for 0.43% of teacher routing probability on the fresh windows and 0.92% on the old ones.

The four validation windows contain 508 next-token predictions. The fresh 32 come from previously archived English C4 training documents used for other model studies and had no prior Qwen4 evaluation. Each contributes 127 next-token predictions from 128 tokens. No window overlaps the fitting or validation records. The original 24 stay in the regression and pooled figures, including both problem documents. All comparisons pair identical tokens, compute perplexity from mean negative log likelihood and resample whole windows 2,000 times with seed 17. The point estimate on the fresh 32 decides the strict 2% test.

Throughput uses a separate 128-token calibration prompt and 32 greedy cached updates at batch one. Each model has one warmup and three timed requests with a fresh cache. Resident and peak figures count PyTorch allocations on the L4. The n-gram table is mapped on the host with a GPU row cache. File sizes, resident GPU bytes and peak generation allocations measure different things.

## Reproduction

The run used Python 3.13.18, Torch 2.14.1+cu130, CUDA 13.0, Transformers 5.27.1, tokenizers 0.23.3, kernels 0.19.1 and safetensors 0.8.0. The final L4 suite passed 135 tests. The local suite passed 122 with seven CUDA skips, including an additional offline selection test. The runtime also parametrises device tests according to available hardware.

The archived run includes the four checkpoints, original per-token and routing data, checksum-verified delta archives, a source snapshot and a replay script. The commands below assume `RUN` points to that archive. The repository contains the comparison code and measurements.

The [teacher](../scripts/qwen4_route_teacher.py) generates the calibration traces and scores. The [joint fit](../scripts/qwen4_route_fit.py) produces the matched checkpoints. [Validation](../scripts/qwen4_route_select.py) can be rerun with only validation losses, recipes, locks and split records. The [rank-nine](../scripts/qwen4_route_patch.py), [n-gram](../scripts/qwen4_ple_screen.py) and [combined](../scripts/qwen4_route_joint.py) experiments each save their own selection receipt. [Offline comparison](../scripts/qwen4_route_evidence.py) reconstructs the results.

To load the winning model on a CUDA host with the matching environment, set `RUN` to the copied run directory and run from the repository root.

```python
import os
from pathlib import Path
from scripts.optimise_qwen4_small import load_model

folder = Path(os.environ["RUN"]) / "copied/corrected/model"
model, branches, table = load_model(
    folder, "8d924388f166bcc2fc558e608039a32e634f66cf5db74531eac1516c7cce26af"
)
```
