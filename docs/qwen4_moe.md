# Qwen4-35B-A3B first MoE layer

The first complete mixture-of-experts feed-forward branch fits in **340,593,933 bytes**.
It includes all 256 routed experts, the router, the shared expert, its gate and
the manifest. The corresponding BF16 tensors occupy 1,617,956,864 bytes.
The packed CPU module reproduced the direct mixed-precision outputs, route
IDs and routing scores exactly across 86 tokens from six short texts.

[Measurement record](../research/results/qwen4_35b_a3b_layer0_2026_12_13.json) ·
[Pinned model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)

## Quality and coverage

The model uses eight routed experts and one shared expert per token.
We used the official tokenizer's plain-text compatibility vocabulary,
the original BF16 embedding rows, hyper-connections and gated delta
attention to collect inputs to the first router. Each prompt starts with
fresh state. The CPU branch uses FP32 arithmetic on the original BF16 values
for the reference, router and shared branch.

Three calibration prompts produced 44 tokens and activated 120 experts.
For each expert, we compared the squared output error after weighting by
its routing probability. The 60 largest positive gains on calibration
selected W4. All remaining experts use W3. The fits use seed zero and
signed 128-wide Hadamard rotations. The other three prompts produced
42 tokens and activated 139 experts. Of these, 49 never appeared during
calibration. They account for 81 of 336 held-out routing decisions.

| Representation | Packed bytes for the 169 observed experts | Held-out relative RMSE, routed | With shared branch |
|---|---:|---:|---:|
| W3 | 204,022,208 | 15.00% | 8.44% |
| Mixed W3/W4 | 227,619,008 | 10.08% | 5.67% |
| W4 | 270,486,528 | 6.58% | 3.70% |
| Ternary PTQ1_0 | 116,726,272 | 49.35% | 27.76% |

Relative RMSE is the Frobenius norm of the output error divided by the
reference output norm. The table counts only the expert tensors observed
in the probe. The saved mixed module includes every expert, 7,344,128
bytes of protected weights and 601,613 bytes of metadata. Its held-out
mean output cosine is 0.99849. A separate synthetic check exercised each
of the 256 experts as first choice and checked finite outputs. This
experiment provides no full-model perplexity or throughput result.

## Storage outside the experts

The 33 checkpoint files contain 56,823,261,808 BF16 values and 35 integer
entries. The main decoder's routed experts account for 32,212,254,720
parameters. Another 20,480,458,752 come from the n-gram table, stored in
128 parts. An untied input embedding and output head, multi-token
prediction, vision and other weights also contribute to the full download.

We sampled 11,264 rows of width 128 across all 11 files holding n-gram
weights. All 704 selective lookups per format, including repeated IDs,
matched full reconstruction of the packed samples bit for bit.

| Table format | Projected table size | Mean row cosine | Relative squared error |
|---|---:|---:|---:|
| BF16 source | 40.96 GB | 1.0000 | 0% |
| W4 | 10.56 GB | 0.9961 | 0.78% |
| W3 | 8.00 GB | 0.9841 | 3.16% |
| Ternary PTQ1_0 | 4.48 GB | 0.9017 | 18.68% |

These samples are physical rows, unweighted by usage. The table projections
include signs, scales and codebooks. Applied to all eligible matrices,
the storage audit projects 29.92 GB at W4, 22.87 GB at W3 or 13.17 GB at
PTQ1_0 before file headers, execution buffers and cache. No full-model
artifact was built. The [eight-layer T4 follow-up](qwen4_prefix_t4.md) measures how
routing changes after each compressed block and benchmarks fused CUDA inference.

## Reproduce on CPU

Use the project's evaluation dependencies, Transformers 5.27.1 and curl.
Choose an empty directory for R. The range requests use the pinned revision.
The mixed branch packer reads all 256 experts. The two smaller studies
need only the relevant ranges. Omit the fetch flags to replay cached inputs.

```bash
export OMP_NUM_THREADS=4
python -m scripts.audit_qwen4_moe "$R/audit" --fetch
python -m scripts.qwen4_router_inputs --audit "$R/audit" \
  --cache "$R/context" --output "$R/inputs.safetensors"
python -m scripts.probe_qwen4_moe --cache "$R/probe" --fetch --max-fetch-mb 1200 \
  --inputs "$R/inputs.safetensors" --output "$R/probe/real.json"
python -m scripts.pack_qwen4_moe --cache "$R/probe" --inputs "$R/inputs.safetensors" \
  --study "$R/probe/real.json" --output "$R/packed" --fetch
python -m scripts.probe_qwen4_ngram "$R/audit" "$R/ngram" --fetch
```

`scripts.pack_qwen4_moe.load_moe` accepts the model directory and a trusted
manifest SHA-256. Pass pre-router FP32 activations with final dimension
2,048 to the resulting CPU module. The first attention block, embeddings
and n-gram table are separate from this artifact.
