# RotQuant library update and CPU checks

12 December 2026 · [Raw timings, package versions and hashes](../research/results/ternary_libraries_2026_12_12.json)

## What changed

The Python 3.11–3.15 lock uses [PyTorch 2.15.0](https://pypi.org/project/torch/2.15.0/), [Transformers 5.27.1](https://pypi.org/project/transformers/5.27.1/), Hub 2.7.0, Tokenizers 0.23.3, Datasets 5.2.0 and Accelerate 1.16.0. Python 3.10 uses Torch 2.14.1, Transformers 5.20.2 and Accelerate 1.15.0. The optional GPTQModel baseline resolves to 7.12.2 on Python 3.11 and newer because [7.14.0 requires Transformers below 5.24](https://pypi.org/pypi/gptqmodel/7.14.0/json).

The native and ternary Colab installers check the version and path of the inherited CUDA Torch. The shared installation now verifies the active package pins before model work. The Linux dependencies resolved for Python 3.10 through 3.15, including an additional Python 3.12 check with Torch 2.14.1. CUDA execution still needs a fresh parity run.

The Qwen checks cover explicit text positions after generation, current and legacy cache names, structured generation outputs and FP32 reference operations. Training now preserves causal attention when replaying a block with an implicit mask. Before the fix, changing the last three tokens changed 383 of 384 values in the first three positions of a six-token test.

## Same code with two library stacks

On the updated checkout, median time for a 32-token prefill and eight greedy predictions fell from **237.23 ms to 204.50 ms** in the two-layer synthetic CPU test. This is a **13.8%** reduction in this sample. Both seed pairs produced matching token hashes. Timings varied substantially between repetitions.

Both runs used macOS arm64, CPython 3.12.16 and PyTorch 2.15.0 with two threads. The older stack used Transformers 5.9.0, Tokenizers 0.22.2 and Hub 1.33.0. The newer stack used the project lock. The run order was older then newer for seed 0, newer then older for seed 1. Each process seeded Torch immediately before calling `hybrid()` in [the decode benchmark](../scripts/benchmark_packed_decode.py), then ran `timed(decode, 10)` with one warm-up. This test omits the other workloads that advance the random generator in the full benchmark.

## Same libraries with two code versions

Both sides used the updated stack. The baseline was `0639e6417400886d1bbc326621fb5b3594654509`. The candidate included the [packed decode and ternary fitting changes](ternary_cpu_hill_climb_2026-12-12.md). All 28 workload and seed pairs matched their output hashes. All 36 projection comparisons improved with identical input and activation hashes between versions.

| Measure | Baseline | Candidate |
|---|---:|---:|
| Mean held-out projection NMSE | 0.136641 | 0.100459 |
| Median time to fit one projection slice | 565 ms | 186 ms |
| Median prefill and eight predictions | 339 ms | 158 ms |
| Median reference capture for matching histories | 3,057 ms | 605 ms |

Projection error covers sampled gate and up rows in the first three Qwen3.5-4B-Base layers, three seeds and two held-out documents. The decode and reference tests use random weights. Neither measurement establishes full-model accuracy or GPU throughput.

To repeat the paired code comparison, run `uv sync --locked --extra dev --extra eval` and follow the [CPU reproduction steps](ternary_cpu_hill_climb_2026-12-12.md#reproducing-the-python-comparisons) with this replacement for the interpreter function.

```bash
bench_python() {
  "$root/.venv/bin/python" -B "$@"
}
```

The receipt records both lock hashes. Updating Python 3.15 wheel sources and the optional baseline after measurement left all 114 installed third-party packages identical on the benchmark interpreter.
