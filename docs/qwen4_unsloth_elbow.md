# Where does Qwen4 gain little from more bits?

**Screen IQ4_XS and Q4_K_XL as possible starting points. Keep Q6_K_XL as a control.**
Q4_K_XL is the smallest XL tier to reach the highest reported XL task accuracy.
Q6_K_XL tracks BF16 more closely on individual predictions. None of these
measurements establish the quality of a 12 GB hybrid.

## Published Qwen4-35B-A3B comparisons

[Unsloth’s benchmark](https://unsloth.ai/docs/models/qwen4#quantization-benchmarks)
reports 300 questions, four samples each with thinking enabled, across
GSM8K, MATH-500, CRUXEval-O and MMLU-Pro. BF16 scored 95.3%. The mean KL
comparison covers 11 evaluation sets. Sizes use both shards from the
[pinned GGUF repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)
in decimal GB. They measure download size. Shard 1 includes MTP. Shard 2
holds the n-gram lookup table (PLE, called the engram by Unsloth).

| Unsloth tier | Shard 1 GB | Table GB | Total GB | Task accuracy | Top-1 agreement | Mean KL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_S | 9.752 | 11.520 | 21.272 | 89.6% | 80.10% | 0.3008 |
| UD-Q2_K_XL | 16.162 | 11.520 | 27.682 | 94.8% | 88.98% | 0.0928 |
| UD-Q3_K_XL | 19.361 | 11.520 | 30.881 | 94.0% | 91.39% | 0.0569 |
| UD-IQ4_XS | 20.516 | 11.520 | 32.037 | 95.2% | 91.83% | 0.0532 |
| UD-Q4_K_XL | 24.719 | 11.520 | 36.239 | 95.0% | 93.20% | 0.0375 |
| UD-Q5_K_XL | 27.839 | 15.360 | 43.199 | 95.0% | 94.20% | 0.0278 |
| UD-Q6_K_XL | 30.451 | 21.760 | 52.211 | 94.9% | 94.52% | 0.0247 |
| UD-Q8_K_XL | 40.530 | 21.760 | 62.291 | 94.8% | 95.49% | 0.0171 |

The [full comparison](../research/results/qwen4_unsloth_elbow.json) picks
the smallest download within a given number of percentage points of the
best published task score. Across all 21 tiers the first to match the
95.3% peak is Q5_K_S. Allowing 0.1 points selects IQ4_XS, and 0.5 selects
Q2_K_XL. These are screening tolerances. The rounded scores and absence
of paired question outcomes preclude a significance claim.

Moving from Q4_K_XL to Q6_K_XL costs **15.972 GB**. Task accuracy changes
by −0.1 percentage points, top-1 agreement rises by 1.32 points and mean KL
falls 34.13%. Only 5.732 GB of the increase comes from shard 1. The other
10.240 GB comes from changing the table from IQ4_NL to Q8_0. The GGUF
file hashes show the table is identical across Q2_K_XL, Q3_K_XL,
IQ4_XS and Q4_K_XL. It changes at Q5 and again at Q6. Comparing complete
downloads therefore cannot isolate the effect of Q6 expert precision.

## Perplexity evidence

Keep comparisons within each evaluation.

* [Unsloth’s MLX comparison](https://unsloth.ai/docs/models/qwen4#mlx-quantization-analysis)
  lists the **GGUF** Q4_K_XL reference at **+3.49%** perplexity versus BF16.
  That table gives no Q6_K_XL or IQ4_XS perplexity.
* [Halocline’s separate WikiText-2 study](https://huggingface.co/datasets/ttindall/qwen4-35b-a3b-kld-study/blob/70e9f4293913fba1729247a513239ecc35133cb6/README.md)
  scored 25,500 tokens in 512-token chunks. BF16 scored 7.5257, IQ4_XS
  7.6005 (+0.994%), Q6_K_XL 7.5236 (−0.028%) and Q8_K_XL 7.5387 (+0.173%).
  IQ4_XS to Q6_K_XL also improved agreement from 89.72% to 93.33% and
  reduced mean KL from 0.06587 to 0.02690. This study used int8 KV for
  the quantised runs and an earlier model revision for the BF16 reference.
* [RotQuant’s historical C4 comparison](qwen4_hill_l4.md) covers 24 matched
  documents and 3,048 targets. Teacher perplexity was 19.196, IQ1_S 19.003
  (−1.01%) and Q2_K_XL 18.278 (−4.78%). Those two tiers share the same
  table. These documents have already informed development.

## A controlled 12 GB hybrid experiment

The [matched expert pilot](qwen4_tier_sample.md) completed the first
comparison below for 16 experts across eight layers. It includes a
second pass with [joint integer optimisation](qwen4_tier_sample.md#what-changed-after-optimising-the-gate-and-up-codes-together).
Complete Q4-derived and Q6-derived models remain untested.

The [published 12 GB checkpoint](qwen4_quantisation_provenance.md) has
a 2,721,215,557-byte table and a 328-byte outer manifest. At a hard
12,000,000,000-byte cap this leaves **9,278,784,115 bytes** for everything
else. Simply replacing shard 2 gives an estimated 23.237 GB for IQ4_XS,
27.440 GB for Q4_K_XL and 33.172 GB for Q6_K_XL before MTP removal,
repacking and calibration. Those estimates assume unchanged manifest size.
The existing [backbone converter](../scripts/qwen4_hybrid_backbone.py)
targets the IQ1_S layout. Each new tier needs its own validated tensor map.

1. Compare the original BF16 weights, IQ4_XS, Q4_K_XL and Q6_K_XL as
   inputs to the **same final expert quantiser**. Use identical routed
   activations, per-tensor bit budgets and calibration rows. Check
   reconstruction after requantisation to expose compounding error.
2. For surviving contenders, hold the compact table, tokenizer, MTP
   policy, KV precision, compute path, batch shape and document tokens
   fixed. Compare final bytes, teacher KL, agreement, routing drift,
   coding loops and perplexity on development data. Stream one source
   at a time and retain hashes and metrics.
3. Freeze the best eligible package and score fresh, disjoint documents
   against the same BF16 teacher. Report paired uncertainty and the
   target of **strictly below +2%** separately from the public benchmarks.
   Keep hybrid results separate from the BF16-only experiment.

## Reproduce the evidence

The first command replays the saved numbers and local receipts offline.
The second reads two public Markdown documents and pinned Hub metadata.
It creates a new result file and refuses to replace an existing one.
Neither command requests model weights.

```sh
python -m scripts.qwen4_unsloth_elbow
python -m scripts.qwen4_unsloth_elbow --refresh --output /tmp/qwen4-elbow-refresh.json
python -m pytest -q tests/test_qwen4_unsloth_elbow.py
```
