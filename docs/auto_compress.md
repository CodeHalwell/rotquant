# Compressing a new release

Use the eval installation in the [README](../README.md#install). The installed
`rotquant compress` and `python -m rotquant compress` commands use the same code.

For a joint weight and cache search, see [joint compression](joint_compression.md).
The defaults below describe runs without `--joint`. Joint mode adds ternary
candidates, prefers W6 on eligible tied vocabularies, and compares adaptive
KV with K4/V4 and dense KV on supported Qwen models.

## Start with the size estimate

```bash
python -m rotquant compress Qwen/Qwen3.8-27B \
  --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
  --plan-only --target-device cuda --max-vram 14GiB \
  --context-length 32768 --kv-cache auto --output runs/qwen38-plan
```

This reads the published configuration and available source totals, constructs
the module graph on the PyTorch meta device and reports targetable weights,
the dense remainder, per-width payloads, cache capacity and minimum disk use.
It needs neither model shards nor a CUDA device. Inspect `plan.budget_conflicts`.
A plan cannot qualify a model. When a byte or VRAM limit is supplied for an
actual run, RotQuant checks it before fetching weights.

For smaller budgets, add `--bits ternary,2,3,4 --ternary-blocks 1024,128
--vocabulary ternary --block-trials 64` and use a fresh output directory.
The [ternary experiment](ternary_hybrid.md) includes measured first-block
results, the corresponding whole-model estimates and instructions for reusing
trained RotQuant ternary weights.

If the dense source exceeds device memory, use the separate
[streaming workflow](streaming.md) with local Qwen shards. For example,
`python -m scripts.stream_qwen /path/to/Qwen3.8-27B --plan-only --max-tensor-bytes 8GB`
plans the text decoder from its configuration. This limit counts tensor bytes.
The stream fitter and evaluator process one decoder block at a time.

## Fit and verify

```bash
python -m rotquant compress HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --objective smallest --max-ppl-increase 2% --target-device cpu \
  --context-length 2048 --eval-length 512 --kv-cache auto \
  --bits 4,6,8 --vocabulary keep --max-trials 8 --block-trials 32 \
  --compute-budget 10m --cache-dir ~/.cache/rotquant --output runs/smollm2-first
```

Repeat with a **new output directory**, the same cache and a different
`--max-bytes` or quality limit. Decimal GB and binary GiB are distinct.
`--max-bytes 2.75GB` means 2,750,000,000 bytes for the complete export,
including the tokenizer, configuration, processor when present, tensor files
and manifest. The algorithm seeks the smallest passing proposal it measures.
An unsuccessful search does not prove the target is impossible.

The [recipe SDK](compression_sdk.md) runs planning, search and verification
from one JSON file. The lower-level Python entry point is `rotquant.auto.compress`.
Pass a `CompressionConfig` via `settings=`. Supply fractions, seconds and integer bytes.

### Inputs and evidence

* The source must be a dense safetensors decoder supported by the installed
  Transformers model class, with ordinary linear projections. Custom remote
  code is disabled. Inspect `coverage` for the share of non-vocabulary parameters
  and bytes covered. Unsupported fused MoE experts stop the generic compressor.
  Use the [Qwen4 workflow](qwen4_fidelity.md) for existing hybrid exports.
  Vision, routing and selected recurrent control layers stay
  dense. Tests and automatic selection cover text. When `ternary` is in
  `--bits`, auto packs compatible tied or untied vocabularies as PTQ1_0.
  Otherwise auto uses 6 bits for eligible tied weights. Auto keeps unsupported
  vocabularies dense. Explicit `--vocabulary` values of `4`, `5`, `6` or `8`
  require compatible tied weights. Use
  `--vocabulary keep` to preserve both original matrices.
* The default data is [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3).
  Eight training articles calibrate the quantiser, six validation articles
  select recipes, and eight short and two longer test articles verify the
  export. Each contributes one contiguous window. Longer windows are bounded
  by the smaller of `--eval-length` and `--context-length`. Other windows are
  half that length. The report records actual lengths, hashes and token counts.
* Use `--data corpus.jsonl` for representative text. Each line needs a
  `text` string. Optional `split` values are `calibration`, `selection`, `test`
  and `long_test`. Plain text uses blank lines to separate documents. Use
  distinct documents and supply sufficiently long examples for `long_test`.
  `--local-files-only` requires local data or `--smoke` for a live run.
  The built-in smoke sample can never produce a qualified export.
* With `--holdout-data new.jsonl`, the development file only needs calibration
  and selection. The new file supplies all confirmation documents. Label
  `test` and `long_test` explicitly or let the longest fifth form the long split.
  Keep one `--holdout-ledger` across attempts and machines. It defaults to
  `holdouts.sqlite3` in the private fit cache. It records tokenised documents
  and exact windows, including development data and failed confirmation attempts.
  A match makes a passing replay `regression_only`. Use `--regression-only` for
  known historical data outside that ledger. Different crops supplied without
  their original document, different tokenisers and near duplicates can evade
  exact matching. Keep related documents together upstream.
  For repeated runs, point `--holdout-data` at a
  [directory of unused batches](compression_sdk.md#automate-fresh-batches).
* The optimiser locks one recipe and cache policy before confirmation. It
  reloads the original teacher and the export sequentially. Perplexity uses
  all within-document next-token targets. Selection, each held-out split and
  the pooled one-sided 95% upper bound must stay strictly below the relative
  increase limit. `paired_quality` weights paired NLL differences by target
  count and resamples entire documents 2,000 times. Fewer than 30 documents
  use a document-level standard error with a Student t critical value.
* `fidelity` reports teacher-to-export KL in nats on the teacher's top 64
  IDs plus one residual bucket, a lower bound on full KL. Top-1 agreement
  uses both full-vocabulary predictions. Set `--teacher-top-k` to change the
  resolution. `--max-teacher-kl` and `--min-top1-agreement` are optional gates.
* The paired cache probe compares the selected weights with dense and packed
  KV on identical inputs. Auto chooses between dense and K4/V4 on selection.
  Joint auto also considers [adaptive KV](kv_runtime.md). Packed probes time
  up to 128 decode steps per eligible document. Only labelled positions that
  read packed KV count towards pooled full-vocabulary KL and agreement.
  `--max-cache-kl` defaults to 0.02 nats, an independent engineering tolerance.
  `--min-cache-top1` is optional. A failed confirmation rejects the locked policy.
  Dense timing uses up to 16 steps. Probe perplexity is diagnostic only.
  Consult `report.json` for the selected policy and measured coverage.

### Allocation and reuse

1. A bounded sample of activations is saved once per model, execution
   environment, seed and calibration input. The cache holds model weights
   and data-derived activations. Keep it private. Repeated runs verify the
   cached files and reuse compatible entries, including partial fits.
2. RotQuant applies randomised Hadamard rotations, Gaussian codes, MSE scale
   search and 8-bit scale storage. Compare additional signs on difficult
   projections with `--rotation-trials` and `--refine-sites`. Use
   `--method gptq` for Hessian compensation, or `--refit` to add a calibrated
   GPTQ scale-refit alternative only on the selected sites. Prior calibration
   errors from other models in the same family can influence which sites get
   extra work. `--no-history` disables profile sharing.
3. The allocator removes dominated choices, solves integer byte budgets and
   screens complete recipes. It narrows the size range and tests precision
   exchanges. On supported decoders, unchanged prefixes can be replayed
   from bounded CPU storage. `--prefix-cache-bytes 0` disables replay.
4. Optional `--block-trials N` measures up to N combinations on one
   sensitive decoder block using its first calibration call. The scalar
   search uses the two cheapest surviving widths per projection. When
   ternary is enabled, the search retains distinct rotation sizes and
   measures individual substitutions to rank larger combinations before
   testing them together. It covers blocks with 2–10 variable projections. An
   affordable joint proposal can compete for a remaining whole-model trial.
   Use at least six whole-model trials to leave room for refinement. Results
   are cached. The block error is a proposal score only.
5. The winning checkpoint is verified by hash, counted on disk and reloaded
   without persistent dequantised weights. Qualified runs publish `model/`.
   `selection-lock.json` records the chosen projection keys. `report.json`
   records rejected runs, timings, reuse, quality and memory evidence too.

The deadline is cooperative between operations. A download, fit, solve or file
write already in progress can finish after it. A new run can reuse completed
cache entries. Exit code 0 indicates a completed plan, smoke check or qualified
run, 2 an exhausted budget or no qualifying model, and 1 an execution failure.

`--max-vram` is a batch-one serving constraint. The estimate includes model
tensors, the target-context cache and the workspace reserve. CUDA also checks
the largest measured and projected peaks across the probes. Fitting needs room for the dense
source, working tensors and screening weights. Neither planning nor the short
probe establishes end-to-end performance at the requested maximum context.

## Qwen3.8-27B

The 27B measurements cover individual blocks and projections. Whole-model
quality, peak GPU memory and throughput remain unmeasured.

The following figures use the default scalar settings. See the
[ternary results](ternary_hybrid.md) for smaller budgets.

The public [pinned source](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)
contains 55.56 GB of BF16 tensors. The Transformers class omits the source
multi-token prediction weights. The [metadata plan](../research/results/qwen38_27b_plan_2026_12_12.json)
found 400 eligible projections and 6.06 GB of dense remainder, including
untied vocabulary weights. Its estimates are 15.38 GB at W3 and 18.42 GB at W4.
At 32,768 tokens the estimated retained cache falls from 2.30 GB dense to
0.73 GB with rotated K4/V4, including recurrent state. W3 with cache and
256 MiB headroom needs about 16.37 GB, above a 14 GiB serving budget.
The full 3/4/5/6-bit run needs at least 126.46 GB of disk for source, first
variant bank and one export, plus additional caches and working space.

The local experiment used the real first Gated DeltaNet block and its input
embedding rows. The dense reference and packed projections ran in FP32 on CPU.
Four prompts supplied 69 calibration tokens. Four other prompts supplied
64 held-out tokens. All 32 allocations under the midpoint byte cap were
compared on calibration output. Relative MSE divides the squared output
error by the squared reference norm over valid tokens.

| First-block precision | Stored tensor bytes | Held-out relative MSE |
| --- | ---: | ---: |
| BF16 source | 766,546,368 | Reference |
| W3 | 148,109,408 | 0.5517% |
| W4 | 195,952,768 | 0.1405% |
| Mixed by projection error | 170,392,736 | 0.4833% |
| Mixed by full block error | **167,115,520** | **0.1938%** |

Full-block scoring chose 4 bits for `linear_attn.in_proj_z`,
`linear_attn.out_proj` and `mlp.down_proj`, and 3 bits for `in_proj_qkv`,
`gate_proj` and `up_proj`. It reduced held-out relative MSE by 59.9% and
saved 3,277,216 bytes against the initial mixed recipe. The result covers
one block. The [T4 block trials](streaming.md#t4-block-measurements) measure
smaller budgets on GPU. Whole-model PPL and vision quality remain open.

[Initial comparison](../research/results/qwen38_27b_block_2026_12_12.json) ·
[All 32 combinations and reloaded results](../research/results/qwen38_27b_rescore_2026_12_12.json) ·
[Layer 3 K/V check on synthetic inputs](../research/results/qwen38_27b_projection_2026_12_12.json)

To reproduce the bounded block comparison, fetch the pinned ranges once.
Subsequent runs can omit `--fetch` and must use a fresh output path.

```bash
python -m scripts.probe_qwen38_block --fetch --rescore \
  --cache ~/.cache/rotquant/qwen38-probe --output block0.json
```

## Qwen3.5-4B

See the [2.50 GB hybrid study](qwen35_hybrid_2500.md) for allocation results
and the [archive instructions](entropy_gguf.md) for the separate 2.475 GB
distribution package. Restore the GGUF before running inference. The
[T4 notebook](../notebooks/qwen35_4b_trit_t4_colab.ipynb) exercises the
[fused CUDA path](trit_cuda.md) for rotated PTQ1_0 weights.

## SmolLM2 workflow check

[CPU results](../research/results/auto_smollm2_2026_12_12.json) for
[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)
used 48/96-token windows on C4, with 566 held-out targets per sample.
The two independent document sets selected the **same** W6 recipe with a
dense tied vocabulary and a 141,382,659-byte export.

| Sample | Short PPL change | Longer PPL change | Decision at 2% |
| --- | ---: | ---: | --- |
| First | +2.42% | +2.51% | Rejected |
| Second | +1.67% | −0.10% | Passed on this sample |
| Second, repeated with 142 MB cap | +1.67% | −0.10% | Reproduced |

The second run fitted 210 new W8 variants and reused 210 W6 variants in
45.43 seconds. Reducing the cap from 169 MB to 142 MB reused all 420 variants
and four scores in 20.65 seconds, including fresh verification. This measures
reuse with a partially populated cache. The differing PPL results rule out a
general sub-2% quality claim on this evidence.
