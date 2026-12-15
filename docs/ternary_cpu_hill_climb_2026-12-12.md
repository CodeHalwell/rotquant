# RotQuant CPU performance and ternary fitting

12 December 2026 · Baseline `0639e6417400886d1bbc326621fb5b3594654509` · [Raw samples, hashes and source identities](../research/results/ternary_cpu_hill_climb_2026_12_12.json)

On three Qwen3.5-4B-Base layers, the new initialiser reduced mean held-out projection error by **26.5%**. A separate two-layer model with random weights took **96 ms** for prefill and eight predictions, down from **311 ms**. These are local CPU measurements. Model-level perplexity, task scores, completed chat turns and CUDA throughput remain unmeasured.

## Reconstruction on real weights

The benchmark used snapshot `1001bb4d826a52d1f399e183466143f4da7b741b`, seeds 0, 1 and 2, four fitting iterations and groups of 128. It samples every 144th output row in the gate and up projections, giving 64 rows per projection with all 2,560 input channels. It propagates the original FP32 teacher through the linear-attention prefix. Baseline and candidate input token hashes and activation hashes matched at every layer.

Each result is the sum of squared packed projection errors divided by the sum of squared teacher outputs. The table averages these ratios equally across seeds, projections and documents. Each layer contributes 12 comparisons.

| Layer | Original | Updated | Reduction | Improved |
|---|---:|---:|---:|---:|
| 0 | 0.146914 | 0.104837 | 28.6% | 12/12 |
| 1 | 0.155302 | 0.114481 | 26.3% | 12/12 |
| 2 | 0.107708 | 0.082083 | 23.8% | 12/12 |
| All | 0.136641 | 0.100467 | 26.5% | 36/36 |

The fit used the first 512 tokens of `README.md`. Evaluation used 512 tokens from `CHANGELOG.md` and 462 from `CONTRIBUTING.md`. Median fit time across 18 projection slices fell from 448 ms to 121 ms on four CPU threads. Timings exclude activation capture and scoring.

1. The original method changed zero symbols on the first layer at seed 0. Searching for the best legal single-symbol change per group and accounting for cross-group covariance reduced mean layer 0 error from 0.146914 to 0.118672 across three seeds in development. The new scale update evaluates the rounded FP16 change using the scalar quadratic.
2. To limit fitting to the calibration sample, I tried 12 diagonal regularisation strengths on layer 0. I fitted on the first 384 README tokens and ranked the settings on the remaining 128. Adding the mean diagonal energy to each diagonal entry won, with validation error 0.08754 against 0.10064 without regularisation. I then fixed that setting for all layers. Each row must still improve on the original covariance and the existing block validation can reject the result.
3. Development used Transformers 5.23.0. The table reports a separate run under the previous 5.9.0 pin. Three fallback training tests failed on 5.23.0 at that point. The [library update](ternary_library_update_2026-12-12.md) fixed those failures and repeated the comparison under 5.27.1.

## PyTorch inference

The measurements below used macOS arm64, Python 3.12.16, Torch 2.15.0, Transformers 5.9.0 and two CPU threads. For each workload the median pools five measured repetitions after one warm-up at each of two seeds. Seed 0 ran candidate first and seed 1 ran baseline first. All 28 pairs of output hashes matched. For generation and capture the hashes cover token IDs. For the tensor operations they cover every output element.

| Workload | Original ms | Updated ms | Speedup |
|---|---:|---:|---:|
| W6 unpack, 1,024 × 2,560 | 12.630 | 0.974 | 12.96× |
| W6 dequantise, same shape | 11.703 | 1.735 | 6.75× |
| One W6 embedding | 0.831 | 0.072 | 11.57× |
| 32 W6 embeddings | 4.997 | 0.856 | 5.84× |
| 32-token prefill and eight greedy predictions | 311.10 | 96.02 | 3.24× |
| Capture references for one matching history | 2,239.14 | 551.66 | 4.06× |

Unpacking now operates on word-aligned periods. Lookup gathers the requested packed rows before decoding them. Group scales broadcast without a second full-size scale matrix. The CPU inference transform reuses two buffers. The embedding benchmark uses a synthetic 248,320 × 2,560 vocabulary. Generation uses a random two-layer Qwen3.5 model with hidden size 128 and an 8,192-row W6 vocabulary. It projects only requested logits when supported.

Capture uses an identical teacher and candidate continuation, so it benefits from reusing the verified trajectory. Different continuations still require separate comparisons. Host load affected absolute times. The separate Transformers 5.23.0 comparison measured 1.94× for generation and 3.20× for reference capture.

## Native CPU and teacher checks

The native two-layer W2/G128 and W6 fixture used 8,192 vocabulary rows and a 4,160-token context. In each of two rounds per version, two warm-ups preceded ten timed 16-token no-output prefills followed by one compact prediction. Across the 20 observations per version median latency fell from 63.60 to 58.56 ms. Limiting output reservation to 16 rows and keeping the sampler attached for zero-output prefill reduced the largest reported CPU compute buffer from 280.36 to 83.45 MiB. Scheduler reservations fell from 25 to 3 per round. This buffer is only one part of total memory.

The compact token and 16 selected rows matched in both rounds. A separate 128-token prompt filled the small test context and matched across both builds. A trace of the small fixture showed no head output for zero-output prefill and four bytes copied for each compact token. All 12 CPU operator cases passed.

For the teacher check, the first version failed the mass check on a nearly uniform 248,320-class distribution. The new path combines retained scores and the log of the remaining mass before normalisation. Both a one-token shortlist with required IDs and a full union passed. The individual brace and bracket IDs 90, 92, 58 and 60 were retained with the local Qwen tokenizer. A separate check compared loss and gradients with an FP64 reference.

On seeded random logits of shape 1 × 16 × 248,320 with 128 top tokens, two warm-ups and ten interleaved samples per version, median teacher capture took 7.15 ms versus 9.38 ms. KL and backward took 7.68 ms versus 11.36 ms. Maximum gradient difference between versions was below 9 × 10⁻¹¹.

## Reproducing the Python comparisons

Run from the candidate checkout with the local snapshot path in `SNAPSHOT`. The baseline comes from an archive and all measurements go into a new temporary directory. The benchmark scripts use the same interpreter and source documents for both variants.

```bash
set -eu
root="$PWD"
run=$(mktemp -d)
mkdir "$run/base"
git archive 0639e64 rotquant scripts README.md CHANGELOG.md CONTRIBUTING.md | tar -x -C "$run/base"
bench_python() {
  uv run --no-project --python 3.12 --with torch==2.15.0 --with transformers==5.9.0 \
    --with numpy --with safetensors --with scipy --with pyyaml python -B "$@"
}
for side in candidate base; do
  src="$root"
  if [ "$side" = base ]; then src="$run/base"; fi
  (cd "$src" && PYTHONPATH="$src" bench_python "$root/scripts/benchmark_ternary_initialise.py" \
    "$SNAPSHOT" --layers 3 --seed 0 1 2 > "$run/layers-$side.json")
done
for tag in candidate0 base0 base1 candidate1; do
  src="$root"
  case "$tag" in base*) src="$run/base";; esac
  PYTHONPATH="$src" bench_python "$root/scripts/benchmark_packed_decode.py" \
    --seed "${tag: -1}" --repeats 5 --output "$run/$tag.json"
done
```

See [the parity protocol](ternary_research_v2.md#reading-a-cached-parity-result) for the generation boundary. The previous T4 run remains failed under its original protocol. These CPU checks do not certify that run.
