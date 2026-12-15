# Joint weight and cache compression

Use `rotquant compress --joint` or pass `CompressionConfig(joint=True)` to
`rotquant.auto.compress`. By default it searches for the smallest measured
weight recipe that satisfies the quality and memory constraints. It can pick
different methods for different projections. A technique can be tested
without appearing in the final checkpoint.

## Run on a T4

Use the [eval installation](../README.md#install) with a CUDA build of PyTorch,
a matching CUDA toolkit with `nvcc` and a fresh output directory. Keep the
cache private as it includes activation samples.

```bash
python -m rotquant compress Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --joint --target-device cuda --dtype float16 --seed 0 \
  --bits ternary,4,5,6 --ternary-blocks 128 --vocabulary auto \
  --refine-sites 4 --rotation-trials 1 --rate-steps 2 --qat-steps 4 \
  --calibration-tokens 128 --block-trials 12 --max-trials 6 \
  --context-length 32768 --eval-length 256 --kv-cache auto \
  --max-bytes 1GB --max-vram 2GiB --max-ppl-increase 2% \
  --compute-budget 40m --no-history --cache-dir ~/.cache/rotquant \
  --output runs/qwen35-joint
```

Use `--plan-only` to inspect the architecture. The plan shows fixed-width
sizes before compression. Joint mode defers those size checks until real
encoded costs are available. The full optimiser loads the source model.
Use the separate [streaming path](streaming.md) to study individual blocks
when the source does not fit.

## Maximise quality within a fixed size

The [2.65 GB T4 follow-up](joint_265_t4.md) kept the locked text
projections and mixed W3/W4 in the vision tower. The complete artifact
is 2,648,647,449 bytes. Greedy decode reached 11.68 tokens/s on a T4
with the packed vocabulary and 12.73 with an extra 1.27 GB FP16 head
cache. The [Qwen4 MoE pilot](qwen4_moe.md) separately
tests one complete routed and shared expert branch on CPU. The
[eight-layer study](qwen4_prefix_t4.md) compares two W3/W4 allocations,
measures routing drift and benchmarks the fused expert kernel on a T4.

The [full Qwen3.5-4B T4 run](joint_4b_t4.md) produced a 2.7488 GB
multimodal checkpoint. The two C4 splits measured +0.53% and +1.33% PPL.

Pass `--objective quality --max-bytes 2.75GB --max-ppl-increase 2%` to rank
passing trials by selection perplexity, then total tensor bytes. The budget
includes the processor, tokenizer, file headers and manifest. The search
measures a minimum export, reserves up to 4 KiB per projection for changes to
the headers and checks the actual locked directory independently.

For Qwen3.5 multimodal checkpoints, `--vision-bits 6` fits the attention,
MLP and merger matrices. Biases, convolutions, normalisation and position
embeddings retain their source precision. Text perplexity covers the text
decoder. Evaluate vision separately.

To include a previous v3 rotated scalar checkpoint with a tied W6 vocabulary,
pass `--prior-checkpoint DIR --prior-sha256 HASH`. Use the SHA-256 of its
`rotquant_config.json`. The optimiser verifies the files, source vocabulary,
projection coverage and rotations. It rescores the stored fits on current
calibration activations and prices their raw and Huffman encodings. Quality
search compares an in-budget prior, a fresh allocation and upgrades that
spend spare bytes without downgrading other prior fits.

The Python API accepts a `data` dictionary of four nonempty lists of
`torch.long` tensors shaped `[1, length]`. Supply `calibration`, `selection`,
`test` and `long_test` using disjoint source documents. It rejects duplicate
windows and out-of-range IDs. No tokenizer call, truncation or reshuffling
changes these windows.

## What runs

1. **Mixed precision.** Collect calibration activations once. Fit scalar
   alternatives and PTQ1_0 ternary weights. The ternary layout includes
   scales and partial groups. It uses 28 bytes per 128 weights, or 1.75
   bits per weight before rotations, biases and file overhead. Vision stays
   dense by default. Recurrent controls stay dense. Auto uses W6 for eligible tied vocabularies
   and retains unsupported vocabularies. CUDA fits a tied vocabulary in
   1,024-row chunks. Its cached fits are isolated from CPU fits and other
   GPU configurations. Use `--vocabulary keep` for a dense control.
2. **Learned rotations and rate-constrained GPTQ.** At the projections
   identified by `--refine-sites`, try signed Hadamard block updates with
   activation-weighted reconstruction error and a rate penalty. For W3,
   W4 and W5 targets the scalar grid has one extra index bit. GPTQ uses
   the rotated calibration second moment and a smoothed pilot histogram.
   `--rate-lambda` sets the cost of rare symbols. The nominal width is a
   target. The real page bytes decide whether the candidate is competitive.
3. **Ternary training.** On the same sites, train hard ternary assignments
   and rounded scales in tiles against the original projection. The training
   loss combines relative output MSE, temperature-scaled teacher KL and
   differentiable ternary entropy. `--entropy-beta` scales the entropy term.
   Keep the best hard assignment including step zero. This teacher operates
   on projection outputs. There is no full-model fine-tuning in this search.
4. **Resident entropy pages.** Compare plain and Huffman-coded versions of
   every eligible fit. Include tables, offsets, partial pages, scales,
   centroids, signs and biases in the tensor cost. Screen with the verified
   raw parent. Persist only the selected representation. A v5 checkpoint
   stores coded projections, with 32-bit bases and 16-bit deltas in groups
   of 64 page offsets. The decoder recovers the quantised representation
   exactly. Quantisation itself changes source weights.
5. **Cache and serving budget.** Rank complete recipes by measured selection
   perplexity and tensor bytes. With auto KV, compare dense, K4/V4 and adaptive
   2–4-bit rotated cache where supported. Charge the projected retained cache
   at the requested context plus workspace and weights. Pick the smallest
   eligible cache on the first passing weight recipe. Pool paired cache KL
   and top-1 agreement over all labelled positions that see packed tokens.
   Compare against the same weights with dense KV. If all windows are too short, only dense KV
   can qualify automatically. An explicit cache policy is fixed.
   The final serving estimate also includes measured peak
   allocation plus projected cache growth.

Use group size 128. The defaults refine four sites. `--block-trials` adds
whole-block comparisons. The optimiser evaluates complete models on selection
text and freezes a single recipe and cache policy in `selection-lock.json`.
Only the locked checkpoint is reloaded for both held-out splits and a
teacher-forced continuation. Full-window perplexity and its paired upper bound
determine source quality. Continuation perplexity is diagnostic. Packed caches
must pass the paired cache check. On failure the run retains its report and
publishes no model. The frozen seed-zero data in `scripts.optimise_joint_4b`
is a regression set. Pass `--holdout-data` and a shared `--holdout-ledger`
for an independent confirmation.
The experiment API option `keep_rejected=True` retains a failed verification
under `rejected_model/` for diagnostics. Only a qualified run produces `model/`.
Reruns require a new output path. See the [data protocol](auto_compress.md#inputs-and-evidence)
for split definitions and fresh evaluation.

On a POSIX host with a C++17 compiler the page codec builds a temporary
shared library. If compilation is unavailable it uses NumPy. Set
`ROTQUANT_DISABLE_HUFFMAN_CPP=1` to force the portable reference. Both
paths use the same on-disk format. The optional CUDA kernel is built
separately with `nvcc`.

## Serve the selected policy

```python
from transformers import AutoTokenizer
from rotquant import load_packed_model, packed_inference

path = "runs/qwen35-joint/model"
tokenizer = AutoTokenizer.from_pretrained(path)
model = load_packed_model(path, device="cuda", fallback=False).eval()
inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")
with packed_inference(model, kv_config="selected") as session:
    output = model.generate(**inputs, **session.model_kwargs(model), max_new_tokens=16,
                            do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

Create a fresh session per request. On supported Linux CUDA devices (SM75+),
replay expands a temporary matrix for PyTorch reductions. The entropy stream
remains resident between calls. For experimental single-token fused reductions
use `replay=False` and measure drift separately. Portable execution can be
much slower. The optimiser's runtime probe includes first-use overhead and
measures up to 16 dense or 128 packed decode steps per probe. Use a warmed,
isolated benchmark for speed.

## Reproduce the component checks

```bash
python -m scripts.probe_joint_optimizer --device cuda --warm --output-dir runs/joint-fixture
python -m scripts.benchmark_entropy --source /path/to/model.safetensors-00001-of-00001.safetensors \
  --tensor model.language_model.layers.0.mlp.gate_proj.weight --output runs/gate.json
python -m scripts.probe_joint_qwen38 --cache /path/to/frozen-block-cache --output-dir runs/block0
python -m scripts.check_joint_tile --source runs/block0/tile.safetensors \
  --sha256 "$(shasum -a 256 runs/block0/tile.safetensors | cut -d ' ' -f 1)" --output runs/tile.json
```

The two-layer fixture checks routing, cache reuse and reload under a deliberately
permissive test threshold. The gate benchmark uses real weights and seeded
Gaussian inputs. The Qwen3.8 check requires the [previous fitted tiles](ternary_hybrid.md)
and replays the frozen block using the same 16 prompts.

## Colab T4 results

The [full-model measurements](../research/results/qwen35_joint_t4_2026_12_13.json)
use Qwen3.5-0.8B at the pinned revision above. Relative changes compare each
checkpoint to the same FP16 source on 1,016 short and 510 longer targets.
The separate cache test uses a 240-token prefill and a 16-token continuation.
These experiments reuse the same articles. An independent quality claim would
require fresh documents and downstream task tests.

| Checkpoint | File bytes including tokenizer | Short PPL change | Longer PPL change | KV | Decision |
| --- | ---: | ---: | ---: | --- | --- |
| Fixed-width W6, dense vocabulary | 1,109,258,050 | −0.67% | −1.51% | K4/V4 | Passed |
| Joint W6, dense vocabulary, same cache and trial count | 1,103,224,203 | −0.86% | −1.04% | K4/V4 | Passed |
| Joint W4/W5/W6, dense vocabulary | 1,052,953,519 | +1.88% | +1.71% | Adaptive | Failed continuation |
| Joint W6, W6 vocabulary, single validation window | 789,625,946 | −1.06% | −0.74% | Adaptive | Failed continuation |
| Joint W6, W6 vocabulary, six validation windows | 789,625,942 | −1.06% | −0.74% | FP16 | Passed |

The automatic run's PPL was 36.2110 and 31.1250 against FP16 references of
36.5972 and 31.3584. Continuation PPL fell from 4.7974 to 4.4839. The
checkpoint is 28.81% smaller than the fixed-width control. Most of this
saving came from fitting the tied vocabulary. Both passing joint runs
selected the same projection recipe.

On validation, the worst single-document increases against dense KV were
3.07% for K4/V4 and 5.90% for adaptive KV on the W6 vocabulary run.
The resulting dense cache costs an estimated 422,412,432 bytes at 32K,
including recurrent state. The measured 256-token peak was 847,280,640
bytes. The 32K serving estimate, including the 256 MiB workspace reserve,
was 1,459,878,012 bytes. The corresponding estimate for the passing joint
model with dense vocabulary and K4/V4 was 1,478,384,204 bytes. At that
context the estimated serving difference is 18.5 MB despite a 313.6 MB
difference on disk.

Both passing joint checkpoints were independently reloaded on the T4.
CUDA replay and fused single-token decode generated identical eight-token
continuations on one reading-comprehension prompt. The complete checkpoint
hashes also matched after download. This generation check covers one prompt.

With the vocabulary kept dense, the same six-trial budget and the same fixed
K4/V4 serving policy, joint mode reduced the complete export from
1,109,258,050 to 1,103,224,203 bytes. Both checkpoints passed. The joint
recipe used 150 coded scalar projections, including four learned rate-GPTQ
fits. It used no ternary weights. The effect of the codec alone can be read
from the stored tensor sizes. Its 150 streams saved 6,006,932 bytes over the
same quantised indices in fixed slots. The two models use different fits.

A nine-trial search found a smaller, mixed recipe with 20 W4, 56 W5 and 74 W6
projections. It passed both held-out text windows. Adaptive KV raised
continuation perplexity by 13.99% against the source. The optimiser rejected
the export. With W6 vocabulary, a cache policy chosen on just one validation
document also failed the continuation check against the same weights with
dense KV. The current selector checks all eligible validation documents.
Learned refinements use calibration rows. The optimiser uses validation
text for full-model trial scores and cache selection.

### Qwen3.8-27B block 0

The [block and tile results](../research/results/qwen38_27b_joint_2026_12_13.json)
compare against the previous hybrid with shared signs, at 99,164,608 tensor
bytes. Coding the four ternary projections freed 4,483,516 bytes. Upgrading
`linear_attn.in_proj_z` from W3 to W4 spent 3,932,352 bytes. The result used
98,613,444 bytes, leaving 551,164 bytes. Relative block output MSE on CPU
fell from 2.12075% to 1.93296%, improving on all 16 reused prompts.
A 1,024 × 5,120 QKV tile on the T4 shrank from 1,152,000 to 1,084,861 bytes.
Packed restoration and CUDA replay were exact. Maximum absolute error in
fused single-token execution was 0.0009765625. These are block and tile
measurements. Full-model perplexity was only evaluated for Qwen3.5-0.8B.

### T4 projection timings

Median single-token latency in milliseconds on Qwen3.5-0.8B layer 0
`mlp.gate_proj`, with three warm-ups and ten CUDA event samples. Each pair
uses the same quantised representation. The W4 rate target uses a five-bit
index grid. Its fixed-width comparator uses those same five-bit indices.

| Fit | Fixed tensor bytes | Coded tensor bytes | Fixed native ms | Fused entropy ms |
| --- | ---: | ---: | ---: | ---: |
| Ternary QAT | 803,840 | 757,062 | 0.1602 | 0.4066 |
| Rate GPTQ, W4 target | 2,324,032 | 1,801,742 | 0.1980 | 0.3801 |

Both representations restored exactly. Fused reductions showed a maximum
absolute difference of 0.00024414 from the reference. They were slower than
the fixed-width native kernels on this GPU. The saving applies to persistent
tensors. This projection benchmark does not establish a generation speedup.
