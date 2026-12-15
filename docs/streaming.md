# Fit Qwen one decoder block at a time

Run from the repository root in the evaluation environment. The source is a
local Hugging Face directory with `config.json`, tokenizer files and either
`model.safetensors` or the index and all text shards. This supports dense
Qwen3.5 text and conditional-generation checkpoints, including Qwen3.8-27B's
Qwen3.5 architecture. The output covers the text decoder. It omits vision
and multi-token prediction weights.

## Plan from config alone

```bash
python -m scripts.stream_qwen /path/to/Qwen3.8-27B \
  --plan-only --target-device cuda --max-tensor-bytes 8GB
```

On revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` the FP16 plan
reports 64 blocks, a largest dense block of 766,546,368 bytes, and up to
607,347,232 bytes of candidate tensors for one block. The vocabulary uses
556,247,040 bytes. The all-ternary text estimate is 5,933,147,136 bytes.
The 8 GB example is a cap on packed **tensor bytes**. File sizes also
include headers, manifests and tokenizer files. The approach reserves enough
space for every later layer's cheapest recipe, apportions the rest by layer
size range, and rolls unused bytes forward. The result records actual bytes
for both tensors and the complete stream directory.

These figures do not measure peak GPU memory. They exclude CUDA workspace,
dequantised intermediates, activations, and allocator overhead. The T4
configuration uses FP16. A full 27B CUDA run and quality measurement are
still pending. Keep local disk space for the original 55.56 GB of weights,
the output, one temporary block, metadata and any separate v4 export.

## Fit and replay

```bash
python -m scripts.stream_qwen /path/to/Qwen3.8-27B \
  --target-device cuda --dtype float16 --max-tensor-bytes 8GB \
  --bits ternary,2,3,4 --ternary-blocks 1024,128 --trials 8 \
  --context-length 2048 --calibration-tokens 128 --max-ppl-increase 2% \
  --data /path/to/corpus.jsonl --output runs/stream-qwen-8gb
```

Use [the same data format as automatic compression](auto_compress.md).
The generic splitter reserves a selection split. This run uses only calibration
for fitting and leaves selection unused. Give it independent documents for
`calibration`, `selection`, `test` and `long_test`. The smoke alternative
uses `--smoke` in place of `--data` and cannot establish quality.

* The local shard index identifies tensors belonging to each layer. Meta
  construction allocates no dense storage. Source weights are memory mapped.
  Only the current decoder block moves to the accelerator. Embedding lookup
  reads requested rows and both vocabulary matrices are fitted in tiles.
  Tied models store a single matrix.
* Each layer evaluates signed Hadamard ternary rotations and rotated scalar
  alternatives. Individual substitutions are measured against dense teacher
  activations using the student prefix. Their marginal changes rank feasible
  combinations. Up to `--trials` shortlisted recipes are scored jointly on
  the block. Its winner is written atomically with the unchanged norms and
  recurrent controls. Discarded candidates stay in per-block temporary storage.
* Repeat the identical command with `--resume` to verify completed blocks
  and replay activation prefixes without refitting those blocks. Source files,
  runtime, settings and sampled token windows must match. Use a fresh directory
  for different inputs or budgets. Successful replays write numbered reports
  and preserve the original report.
* `model/stream.json` locks the export before held-out evaluation. Both the
  dense source and the reloaded winner are then scored one block at a time.
  Next-token cross-entropy uses a running log-sum-exp across the complete
  tiled vocabulary and respects document boundaries. The process returns 2
  if either held-out split misses the strict relative perplexity limit.
  Read `report.json` for the result, timings and actual CUDA peak allocation
  when available. A readable stream checkpoint can still miss the target.

## Use the export

```python
import torch
from rotquant.stream_qwen import evaluate_stream, export_checkpoint

directory = "runs/stream-qwen-8gb/model"
result = evaluate_stream(directory, {"sample": [torch.tensor([10, 87, 21, 42])]},
                         target_device="cuda")
print(result)
```

For a separate standard RotQuant v4 checkpoint, pass `--export-v4 NEW_PATH`
when fitting. The conversion assembles the selected packed weights on CPU
and writes a second artifact. Keep room for those packed weights and the
serializer. The streaming evaluator above reads the original stream directory
directly and does not need the v4 copy.

## T4 block measurements

The [T4 results](../research/results/qwen38_27b_stream_t4_2026_12_12.json)
cover block 0 of Qwen3.8-27B, using 69 calibration and 64 held-out tokens.
Each seed-0 fit used the same BF16 source converted to FP16 on a Tesla T4,
eight joint trials at most, and the budget allocator for 64 blocks. Each
winner was reloaded before testing. Peak allocated GPU tensor storage
was 5,878,223,360 bytes in all three runs.

| Planned text budget | Block cap | Packed block | PTQ1_0 sites | Portable relative MSE | Fused relative MSE | Fit |
|---|---:|---:|---:|---:|---:|---:|
| 8 GB | 117,369,451 | 115,578,112 | 0 / 6 | 0.829% | — | 50.3 s |
| 6.8 GB | 98,490,144 | 97,236,240 | 3 / 6 | 1.926% | 1.926% | 51.2 s |
| 6 GB | 85,903,939 | 84,852,160 | 6 / 6 | 5.765% | 5.765% | 52.9 s |

The 8 GB plan chose scalar W2/W4 throughout, so enabling fused trits had
no effect. At 6.8 GB, the gate and up projections used 1,024-wide ternary
rotations and the down projection used width 128. The recurrent projections
kept W3/W2/W3. At 6 GB every eligible projection was ternary. Both ternary
runs had a maximum absolute block output difference of 0.0078125 between
portable and fused execution. Relative MSE compares the block output to
the dense FP16 block. No full 27B model or perplexity was measured.

To repeat, run from a Linux CUDA environment with nvcc and use a new output
file for each budget. Initial fetch uses only the pinned ranges for this
block and its input embeddings. Cached files are checked before reuse.

```bash
for budget in 8000000000 6800000000 6000000000; do
  python -m scripts.probe_qwen38_stream_cuda --cache "$CACHE" --fetch \
    --budget "$budget" --output "$NEW/block0-$budget.json"
done
```
