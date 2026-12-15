# Mixed precision for the Qwen3.5-4B vision sidecar

The mixed file stores individual QKV, attention output, MLP and merger
matrices at 4, 5, 6 or 8 bits. It includes one FP32 Gaussian codebook per
selected width. Each projection retains its sign vector and FP16 scales for
groups of 128. Positional embeddings, patch convolution, biases and
normalisation tensors remain in their source representation.

## Measured size and numerical drift

The [mixed run](../research/results/qwen35_vision_mixed_2026_12_12.json)
selected 35 W4, 48 W5 and 15 W6 matrices from 98 sets of candidates. No W8
candidate fit the winning allocation. The **203,311,464-byte** vision file and
2,296,629,581-byte text archive total **2,499,941,045 bytes**, leaving 58,955
bytes under the 2.5 GB distribution limit. The restored vision sidecar alone
is 667,061,152 bytes.

The CPU replay reloaded all 297 tensors and used the original FP16 tower
and merger as reference. The three evaluation grids were separate from the
calibration grids. After the merger, relative mean squared error fell on
each evaluation grid compared with uniform W4.

| Synthetic grid | W4 relative MSE | Mixed relative MSE |
| --- | ---: | ---: |
| Ramp | 0.03989 | 0.02573 |
| Checker | 0.09964 | 0.06836 |
| Seeded noise | 0.10174 | 0.05183 |
| All 48 output rows | 0.08177 | 0.04820 |

This is a **41.05%** relative reduction in aggregate output MSE. The mean
token cosine rose from 0.9620 to 0.9768. Uniform W8 achieved 0.9997 on
these same tensors and needs 343,165,704 bytes of packed vision storage.

## Reconstruction

Use a fresh path to reconstruct the FP16 weights before loading the vision model.

```sh
python -m rotquant.vision_mixed vision-mixed.safetensors vision-fp16.safetensors
```

The distribution size includes the packed vision file and the lossless text
archive. Reconstruction needs additional disk. The vision model consumes
the expanded weights. No image, visual task or language generation is used
in the vision probe.

## Reproduction

The [uniform probe](../scripts/probe_vision_drift.py) accepts a pinned
configuration, the FP16 sidecar and four compatible packed files. It measures
the complete 24-block tower and merger using three synthetic grids, each
containing 64 patches in spatial merger order. The [uniform
receipt](../research/results/qwen35_vision_drift_2026_12_12.json) records
input hashes, strict parameter coverage and drift by pattern.

```sh
python -m scripts.probe_vision_drift \
    --config "$BASE/original/config.json" --original "$BASE/auxiliary.safetensors" \
    --w4 "$RUN/vision-4.safetensors" --w5 "$RUN/vision-5.safetensors" \
    --w6 "$RUN/vision-6.safetensors" --w8 "$BASE/vision-w8.safetensors" \
    --output uniform.json
```

Use a fresh local study directory with `BASE=$ROOT/mixed-2750` and
`RUN=$ROOT/hybrid-2500`. The [allocation probe](../scripts/probe_mixed_vision.py)
also uses `$RUN/lossless/model.gguf.rqans` and its `receipt.json`.
It verifies the donor files and the text digest before fitting.

```sh
python -m scripts.probe_mixed_vision --root "$ROOT" --output mixed.json --publish
```

The script estimates sensitivity on separate 4×4 sine, sawtooth and clipped
Gaussian grids. A single frozen teacher pass records input activations and
output energy for every projection. The script measures FP32 linear
reconstruction error at 48 evenly spaced output channels for each donor
width, extrapolates it to the complete width and divides by the projection's
output energy.

Dynamic programming minimises the sum of these scores under the available
code budget. The allocator reserves 16 KiB beyond the W4 file for extra
codebooks and header changes. It saves the selected widths and losses
in `mixed-allocation.json` before replaying the original synthetic patches.
The script verifies the actual archive size, decodes the sidecar and loads
the reconstructed FP16 tensors strictly. With `--publish`, a candidate with
lower aggregate relative MSE than W4 gets a separate local
`lossless/mixed-payload/` directory containing two hardlinks. No files
are uploaded.
