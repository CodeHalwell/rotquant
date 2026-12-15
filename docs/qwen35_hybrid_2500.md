# Qwen3.5-4B at 2.50 GB

The smallest packaged copy of the [2.75 GB text winner](qwen35_mixed_2750.md)
uses **2,475,167,765 bytes** with W4 vision. Spending 24,773,280 more bytes
on [mixed vision](vision_mixed.md) reduces mean squared merger error by
41.05% across three synthetic grids. The resulting pair weighs
**2,499,941,045 bytes**. Real image quality remains unmeasured.

Both packages store the same losslessly compressed text GGUF. Its reconstruction
has the original SHA-256. The original text evaluation measured **+1.13%**
perplexity at 512 tokens and **+1.66%** at 2,048 tokens. These are carried
forward from that experiment. There was no new GGUF perplexity evaluation.
[Restore the archive](entropy_gguf.md) before loading. The text file expands
to 2,406,530,080 bytes and reconstructed vision uses 667,061,152 bytes,
before cache and workspace. This is a reduction in download and disk size.

## Direct packed checkpoints

The [15-trial report](../research/results/qwen35_hybrid_2500_2026_12_12.json)
records both preselected exports, SHA-256 digests, per-document losses and
the complete decoder allocations. Both fit under the cap. Both missed the
strict 2% maximum increase on long text.

| Seed 0 | Bytes | Selection PPL | 512-token PPL | Change | 2,048-token PPL | Change |
|---|---:|---:|---:|---:|---:|---:|
| Original FP16 | 9,078,619,816 | — | 13.8313 | — | 23.4887 | — |
| Scalar selection winner | 2,498,721,700 | 13.2879 | 14.0779 | +1.78% | 24.0854 | +2.54% |
| Best selection score with ternary | 2,498,637,093 | 13.2962 | 14.0586 | +1.64% | 24.0778 | +2.51% |

The FP16 size is the source weight file alone. Each export counts all files,
including a W5 tied vocabulary, rotated W4 vision, tokenizer, configs and text
checkpoint. The scalar winner has 7 W3, 139 W4 and 54 W5 decoder projections.
The hybrid has 7 W3, 137 W4, 55 W5 and one rotated PTQ1_0 projection, the
layer 17 recurrent Z input. The recipes differ at seven sites, so this
comparison cannot isolate the effect of ternary training.

### Selection and recovery

1. Start with the same frozen FP16 teacher, four donor checkpoints and
   sensitivity table as the 2.75 GB study. Score nine combinations across
   16 selection documents. Vocabulary/vision widths are 5/4, 6/4 and 4/5,
   crossed with three local reconstruction weights (0, 0.25 and 1).
2. For the seven W3 sites of the best 5/4 parent, capture the teacher
   activations on two independent 512-token training sequences and one
   recovery validation sequence. Try rotation widths 128 and 512 with two
   sign seeds. Optimise for eight steps and check validation error again
   after packing. All seven improved locally.
3. Compare three scalar swaps and three allocations forcing one, two or
   seven recovered projections. Spend the released bytes on the remaining
   projections. Lock the overall and best ternary choices using selection
   loss alone.
4. Save, verify and reload both packages. Evaluate the FP16 source and
   reloaded text weights on Apple MPS using the same rotated FP16 operators,
   dense-equivalent vocabulary and unpadded causal attention. Pool losses
   across 12,264 short targets (24 documents) and 4,094 long targets (two
   documents). The same held-out documents were used in the previous study.
   A new independent sample is needed to assess generalisation.

### Reproduce with retained inputs

Use the same `RETAINED` directory as the [2.75 GB run](qwen35_mixed_2750.md),
its local output directory as `BASE`, and a fresh directory as `RUN`.
The commands use the existing evaluation environment.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
src="$BASE/original/model.safetensors"
common=(--root "$RETAINED" --source "$src" --device mps)
uv run --no-sync python -m scripts.prepare_qwen35_vision \
  --source "$BASE/auxiliary.safetensors" --cache "$RUN"
uv run --no-sync python -m scripts.qwen35_hybrid "${common[@]}" \
  --cache "$RUN" --output "$RUN/search"
uv run --no-sync python -m scripts.qwen35_trit_recovery "${common[@]}" \
  --selection "$RUN/search/v5_img4.json" --output "$RUN/teacher"
uv run --no-sync python -m scripts.qwen35_hybrid "${common[@]}" \
  --cache "$RUN" --search "$RUN/search" --recovery "$RUN/teacher" --output "$RUN/refine"
uv run --no-sync python -m scripts.verify_qwen35_hybrid "${common[@]}" \
  --cache "$RUN" --search "$RUN/search" --recovery "$RUN/teacher" \
  --lock "$RUN/refine/lock.json" --output "$RUN/verify"
```

New runs also write an index of screen digests and bind input, vocabulary and
vision fingerprints before verification. Supply `--expected-lock-sha256`
to verify against a separately recorded lock digest. The original report
predates this additional index. Preserve old runs and use new paths.


## Smaller budgets

The [2.25 GB screen](../research/results/qwen35_cached_2250_2026_12_12.json)
tested W4 vision and vocabulary with three allocation weights. Its best
selection PPL was **13.5010** versus **13.2879** at 2.50 GB, on the same
16 documents. The plan estimates 2,249,997,832 bytes for a package with 48 W3,
141 W4 and 11 W5 decoder projections. This is a selection result only.
There was no export or held-out evaluation at this budget.

A slow remote checkpoint read was stopped before any scores were computed.
The replacement run verified four local exports from the 2.75 GB study
and reused their stored projections. The winning plan had every requested
variant available. The other two plans were reallocated with one and two
unavailable variants respectively. Even the full scalar donor pool has
an estimated minimum of 2,072,064,680 bytes for this layout, so reaching
2.00 GB requires additional compression.

```bash
uv run --no-sync python -m scripts.qwen35_cached_screen --base "$BASE" \
  --root "$RETAINED" --cache "$RUN" --output "$RUN/stretch-cached.json"
```
