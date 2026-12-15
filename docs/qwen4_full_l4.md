# Qwen4-35B-A3B full text model on a Colab L4

[Full measurements and layer-by-layer routing](../research/results/qwen4_35b_a3b_full_l4_2026_12_13.json) · [Eight-layer T4 study](qwen4_prefix_t4.md) · [Pinned source](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)

The reloaded checkpoint occupies **27,678,694,239 bytes** for all 40 decoder layers, the complete 160,003,584-row n-gram table, both vocabulary matrices, the final mixer, manifests and tokenizer. This is a 75.07% reduction against 111,036,131,864 bytes of original text tensors. The comparison excludes vision and multi-token prediction on both sides.

| Component | Original tensor bytes | Export bytes |
|---|---:|---:|
| 40 MoE branches, including protected routers and shared experts | 64,718,274,560 | 14,308,072,810 |
| N-gram table, 128 shards | 40,960,917,504 | 8,000,279,629 |
| Other text tensors | 5,356,939,800 | 5,357,023,464 |
| Compatibility tokenizer and top-level manifest | — | 13,318,336 |
| Total | 111,036,131,864 | 27,678,694,239 |

The optimiser selected 6,100 W3 and 4,140 W4 experts. It used the original hidden states from eight C4 windows for calibration. Within each layer it ranked routed experts by the drop in squared output error after applying their routing weights. Up to half of those seen in calibration received a W4 upgrade when the gain was positive. Unseen experts stayed W3. The 128-wide signed Hadamard rotations use Gaussian centroids and MSE scale selection with 8-bit affine scales for experts and FP16 scales for the W3 table.

The GPU scale search agreed with the original search on all 524,288 sampled groups at W3 and W4 across layers 0, 11, 29 and 39. The table had a mean row cosine of 0.98407 and relative squared error of 0.03163 over all rows.

## Perplexity and routing drift

The reference streamed the pinned BF16 source weights through each block in FP32, retaining the original mixer and LM head. The compressed pass reloaded the complete checkpoint from disk. The control pass then kept the same fitted experts and restored the exact source n-gram rows requested by these documents.

| Configuration | Perplexity | Change vs original | Top-eight overlap | Same leading expert | Identical set of eight |
|---|---:|---:|---:|---:|---:|
| Original text model | 31.6426 | — | 100% | 100% | 100% |
| W3/W4 experts and original n-gram rows | 30.9660 | −2.14% | 91.69% | 90.01% | 47.54% |
| W3/W4 experts and W3 table | 31.1301 | −1.62% | 90.95% | 88.92% | 43.82% |

All eight 128-token C4 test windows were disjoint from calibration and reused from the earlier eight-block experiment. Each window supplies 127 next-token targets. The paired document bootstrap (2,000 draws, seed 17) gave a 95% interval of **−3.89% to +0.84%** for the complete checkpoint. Five windows improved and three worsened. The sample is too small to establish a general quality improvement.

Compressing the table saved 32.96 GB. With the same experts, the W3 table changed perplexity by **+0.53%** (95% interval −1.78% to +2.86%). Those two runs chose 93.12% of the same experts. Their overlap with the original model differed by 0.73 percentage points.

Across 40,960 token-layer pairs the final model kept **298,033 of 327,680** original selections, preserving 93.35% of their normalised routing mass. Mean total variation was 0.0884. Overlap ignores order within the eight selected slots. The leading-expert metric compares the first slot.

| Layer index | Original choices retained out of 8,192 | Same leading expert | Identical set | Original mass retained |
|---|---:|---:|---:|---:|
| 0 | 8,192 | 100% | 100% | 100% |
| 1 | 7,917 | 96.29% | 74.32% | 97.77% |
| 8 | 7,622 | 91.70% | 50.20% | 95.05% |
| 16 | 7,278 | 87.89% | 33.59% | 91.74% |
| 24 | 7,252 | 85.16% | 30.66% | 91.37% |
| 32 | 7,196 | 82.71% | 30.76% | 90.85% |
| 39 | 7,406 | 87.79% | 40.53% | 92.78% |

All nine original router sets from the T4 prefix study matched the L4 reference on all 1,024 tokens. Restoring the original n-gram rows with the compressed experts also reproduced the earlier 7,690 retained selections at layer 8.

## End-to-end throughput

Colab could not allocate a G4 or A100. The measured run used an NVIDIA L4 with 22,564 MiB VRAM. It kept 29 expert banks on the GPU, 11 banks (3.828 GB) on the host and the full 8.000 GB packed n-gram table on the host. Each decode step stages only eight selected experts per offloaded layer. Prefill stages one complete bank at a time. PyTorch allocated 20.456 GB for the loaded model and peaked at 20.915 GB during timed generation.

| Batch one | Prefill tokens/s | Cached decode tokens/s |
|---|---:|---:|
| Round 1 | 90.87 | 6.47 |
| Round 2 | 91.38 | 6.54 |
| Round 3 | 91.31 | 6.43 |
| Median | **91.31** | **6.47** |

Each request used a separate 128-token calibration prompt and 32 greedy updates with fresh state. Timing included argmax, the complete model forward, host transfers and cache updates, with CUDA synchronisation at both boundaries. Loading, compilation and one warm-up request were excluded. The warm-up and three timed runs generated identical token sequences. Routed experts used fused CUDA. Transformers used PyTorch reference paths for causal convolution and gated delta operations.

On the first held-out document, a 120-token prefix followed by eight cached updates matched all eight full-pass argmax decisions. Logits differed by a relative RMSE of 1.08 × 10⁻⁶ and maximum absolute error of 3.24 × 10⁻⁵. The checks covered ten KV layers, 30 recurrent layers, the attention indexer and n-gram history.

## Verification

All 92 focused tests passed on the L4. Locally 78 passed, with six CUDA tests skipped. The local replay check recomputed perplexities, routing overlap, mass retention, total variation, allocation choices and throughput medians from the archived tensors, per-expert records and timings. The complete checkpoint has 212 files. The private run folder also contains the source archive, per-file checksums, receipts and the original reference traces.

## Replay the saved model

Use the private run folder as `$RUN`. The `model/` directory alone contains the text checkpoint, configuration and compatibility tokenizer. Load it through RotQuant. The evaluation also uses the frozen `lock.json` and `teacher.safetensors` beside it. The original 111 GB source cache is unnecessary for either operation.

The measured environment was Colab Linux, Python 3.13.18, PyTorch 2.14.1+cu130, Transformers 5.27.1, huggingface-hub 2.7.0, tokenizers 0.23.3, kernels 0.19.1, safetensors 0.8.0, NumPy 2.4.6 and Triton 3.8.0. Use a CUDA-enabled PyTorch environment with nvcc and a compatible GPU. Keep enough host RAM for the compressed table and any expert banks that do not fit on the GPU. The L4 runtime had 52 GiB of system RAM.

```bash
mkdir -p /content/replay
cd /content/replay
echo "4879219637779f87355ce0a55c138539112c12ddefbbdc3666e7501df296fb44  $RUN/c6.zip" | sha256sum -c -
unzip -n "$RUN/c6.zip"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 HF_HUB_OFFLINE=1
export ROTQUANT_DISABLE_FAST_HADAMARD=1 TOKENIZERS_PARALLELISM=false
python -m scripts.optimise_qwen4_full measure \
  --work "$RUN" --lock-sha256 01f5eb617c906fe824b70df337a467c1373e5aacf6df153d15193999c85099a9 \
  --output "$(mktemp -d)/evaluation"
```

For a single prompt after unpacking the same sources, use the manifest digest below. The first pass consumes the complete prompt. Each subsequent pass advances the same cache by one token.

```python
import os
from pathlib import Path
import torch
from tokenizers import Tokenizer
from scripts.optimise_qwen4_full import load_model

root = Path(os.environ["RUN"]) / "model"
model, branches, table = load_model(root, "444d03fe6b8634ca68e125f9684d0c837bdbfd2c8c16c1a852770603fe455037")
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
ids = tok.encode("The capital of France is", add_special_tokens=False).ids
logits, cache = model(torch.tensor([ids], device="cuda"), use_cache=True)
generated = []
for _ in range(32):
    token = logits[:, -1].argmax(-1, keepdim=True)
    generated.append(token)
    logits, cache = model(token, cache=cache, use_cache=True)
print(tok.decode(torch.cat(generated, dim=1)[0].tolist()))
```

## Rebuild from the pinned weights

The source archive includes the audited header files and frozen window IDs. From its unpacked directory, create a fresh workspace with at least 150 GB free. The preparation step fetches the original weights over HTTPS. The later stages work offline.

```bash
WORK=$(mktemp -d)
python -m scripts.prepare_qwen4_full --audit audit --records records.json --cache "$WORK/cache"
python -m scripts.optimise_qwen4_full table --cache "$WORK/cache" --work "$WORK/out" --bits 3
python -m scripts.optimise_qwen4_full fit --cache "$WORK/cache" --work "$WORK/out" --cuda-scale-search
DIGEST=$(sha256sum "$WORK/out/lock.json" | cut -d' ' -f1)
python -m scripts.optimise_qwen4_full measure \
  --work "$WORK/out" --lock-sha256 "$DIGEST" --output "$WORK/eval" \
  --reference-cache "$WORK/cache"
```

The final option repeats the held-out pass with the original n-gram rows for those windows. It verifies the source and all 128 shard hashes, swaps only the lookup for this pass, and restores the compressed table afterwards. This control follows the timed runs. The compact original rows cover the frozen windows only.

The source archive includes the final loader and verification checks. The live run used c1 for table packing, c4 for fitting and c6 for the measured reload. The accompanying receipts record the hashes, inputs, per-layer choices, timings, routes and losses. Fit timings are recorded in the manifests of the experiment, so new runs have their own lock digests.
