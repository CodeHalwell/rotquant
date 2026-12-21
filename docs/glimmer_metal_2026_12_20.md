# Muse Glimmer 1.5 30B at 11.997 GB on Apple Metal

The selected text model occupied **11,997,077,923 bytes** in the measured
packet stream. That saves **23.52%** against the 15.686 GB Unsloth Q4
teacher and 5.16% against the earlier byte-exact archive. Both fresh
panels met the 2% perplexity limit, including their one-sided 95% upper
bounds. The teacher was already quantised. These measurements do not
establish a comparison with BF16.

## Fresh evaluation

| Panel | Q4 PPL | Metal PPL | Change | 95% upper bound | Top-1 agreement | Teacher KL, nats |
|---|---:|---:|---:|---:|---:|---:|
| A, 64 documents | 3.9003 | 3.9130 | +0.326% | +0.593% | 99.15% | 0.001503 |
| B, 64 documents | 4.7812 | 4.8193 | +0.796% | +1.370% | 98.86% | 0.002903 |
| Pooled, 128 documents | 4.3184 | 4.3426 | **+0.561%** | **+0.864%** | **99.01%** | **0.002203** |

The [locked configuration](../research/results/glimmer_metal_2026_12_20/lock.json)
was selected by byte count before scoring. Each panel included 32 rendered
macOS manual pages and 32 Homebrew C headers. The shared ledger reserved
all 128 file hashes and 128 token-window hashes before evaluation. Each
96-token window contributed 48 predictions, with no cross-document cache.
Top-1 agreed at 6,083 of 6,144 positions. Forward KL used the full vocabulary.
The confidence bounds use 2,000 paired document bootstrap samples with seed
17. The pooled two-sided 95% interval was +0.265% to +0.919%.

By document type, the change was +0.594% for manuals and +0.527% for C
headers. The three-bit range covers 60.8% of token IDs. It appeared in 116
documents, accounting for 736 of 12,288 input tokens and 384 of 6,144
prediction targets. A multilingual panel with more tokens in that range
would be a useful next check. This evaluation covers short technical text.
It does not establish long-context, image or chat quality.

## What ran on the Mac

All 52 attention gates matched GGML bit for bit after Metal decoding.
The complete GGUF input matched its pinned SHA-256. The batched run took
774 seconds including streaming, packing, the two forward passes and
scoring. The [packet manifest](../research/results/glimmer_metal_2026_12_20/model.json)
records lengths and SHA-256 digests for all 466 packets and the whole
container.

The Mac reached the 6 GiB free-space reserve after layer 36. The writer
removed its own incomplete file and finished hashing and measuring the
stream. There is **no retained standalone checkpoint**. Earlier results
and published models were left in place. The replay command below
regenerates the evaluated bytes on a volume with sufficient free space.

The [direct Metal next-token check](../research/results/glimmer_metal_2026_12_20/replay.json)
consumed token ID 19,873 and predicted ID 13. It checked 416 transformer
products and 25 output tiles. The largest relative L2 difference from an
expanded FP32 Metal multiply on the same vector was **2.52 × 10⁻⁶**.
The run reused 8,108,482,720 bytes from the in-progress output and rebuilt
the rest from pinned source ranges. Its complete SHA-256 matched the
batched evaluation, including metadata and all raw tensors. Its time
includes waiting for the export, rebuilding weights and computing both
products. This verifies one position. Steady-state decode speed remains
unmeasured.

## What changed

The reference is the [pinned Unsloth UD-Q4_K_XL text GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/2f2d818a542e31d00203291df69713c8fbbf11bf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf).
The [previous trial](glimmer_2026_12_19.md) measured +3.63% perplexity when
the attention gates alone were rotated and requantised to three bits.
This experiment preserved those gates. It involved no training or changes
to the rotation. The size limit applies to the text weights and their
container. It excludes the separate vision projector, KV cache and working
memory. GB is decimal.

| Configuration | Complete bytes |
|---|---:|
| Unsloth Q4 | 15,686,273,120 |
| Previous lossless rANS archive | 12,649,237,867 |
| Metal rANS with 18-bit metadata outside attention gates, all original codes | 12,194,877,093 |
| Three-bit vocabulary rows starting at ID 81,920 | 12,010,264,623 |
| Selected start at 73,728 | **11,997,077,923** |
| Next smaller start at 65,536 | 11,983,892,724 |

The [rate scan](../research/results/glimmer_metal_2026_12_20/scan.json)
contains actual encoded lengths for every projection, with both encodings
for eligible vocabulary tiles. Combining those lengths yields 25 possible
splits without evaluating documents. The selected split changes the fewest
tiles within budget on this grid. Both tables keep IDs 0–73,727 and
196,608–202,047 at four-bit code precision. Pairing adjacent codes for IDs
73,728–196,607 saved 99,143,357 bytes in the input table and 98,655,813
bytes in the output table. Each pair uses its midpoint with a 0.98 scale
factor. All 202,048 logits remain in the softmax.

The [encoder](../native/glimmer_rans.cpp) checks that the Q4_K block has
one shared pair of scale selectors. For each group of 256 weights the
attention gates keep both original half values, their two six-bit multipliers
and a four-bit shift. Every other matrix uses a nine-bit log-scale index
and a nine-bit zero point. These are metadata bits per group, separate
from the three- or four-bit weight codes. The latter are recentered and
entropy-coded with per-packet cumulative frequencies. This rANS step is
reversible. Rounding the metadata and merging pairs are lossy.

## Metal execution

Each packet carries its own block geometry, scale table, distributions,
metadata, stripe offsets, states and byte streams. The container holds
the source ID, original GGUF header, unchanged FP32 vectors and 466
length-prefixed packets in inference order. The [pinned tensor index](../research/results/glimmer_2026_12_19/glimmer15.json)
specifies their shapes. The original directory offsets apply only to
the source GGUF. The custom file requires the RotQuant reader.

The [Metal shaders](../native/glimmer_rans.metal) expand cumulative
frequencies into one reusable 512 KiB table. Each worker consumes one
independently addressed stripe. It must reach the end offset with the
expected rANS terminal state. Two paths share the decoder.

* Batched evaluation expands one projection at a time on the GPU, then
  runs the transformer with FP32 matrices for that layer. The vocabulary
  uses tiles of up to 8,192 rows. The Q4 reference uses GGML's CPU
  dequantiser and the same forward equations and batch shapes.
* The single-position path combines stream decoding, code reconstruction
  and multiplication directly in the Metal kernel. It reduces partial
  sums across stripes. The embedding lookup expands one tile. Attention,
  normalisation and other vector operations in this prototype run on the
  CPU. The optional verification path also expands each matrix to compare
  the two products for the same input.

The model byte count is a storage measurement. Neither path establishes a
12 GB peak memory footprint or interactive serving speed. This format is
independent of the stock llama.cpp server.

## Reproduction

Use the repository evaluation environment on an Apple silicon Mac with
the pinned GGUF index, Homebrew GGML and llama-tokenize, a C++17 compiler,
and PyTorch with MPS shader compilation. The recorded experiment is in
`runs/glimmer-metal-7a9PRnWu`. The old run and its results are unchanged.

Verify the [saved evaluation](../research/results/glimmer_metal_2026_12_20/scores.json)
without downloading the model. Add `--ledger` on the originating Mac
to check the source and token-window hashes against the original ledger.

```sh
py=.venv/bin/python
results=research/results/glimmer_metal_2026_12_20
"$py" -B -m scripts.glimmer_metal_report "$results"
```

To regenerate the selected file without consuming new holdouts, stream
the pinned teacher, check one fused next-token pass and require the complete
packed SHA-256 to match. Omit `--output` to verify without retaining weights.
Use a fresh path on a volume with room for the model plus a 6 GiB reserve.
Check the replay receipt's `retained` field before using the file.

```sh
work=$(mktemp -d runs/glimmer-replay-XXXXXXXX)
"$py" -B -m scripts.glimmer_metal_replay "$results" "$work/check.json" \
  --token 19873 --output "$work/glimmer.rqmt"
"$py" -B -m scripts.glimmer_metal_decode "$work/glimmer.rqmt" \
  "$results/model.json" "$work/decode.json" --prompt Hello --generate 2
```

The decode CLI returns greedy token IDs and timings. It reads and hashes
the file at startup, checks packets on demand and maintains a short-context
KV cache. It supports up to 2,048 positions.

To repeat the size search from scratch, create a fresh lossless archive
and use it for the scan. For another quality evaluation use a new folder.
The final command fetches the pinned source in ranges. Supply
`--archive "$work/teacher.rq"` to reuse a retained local archive. New
confirmations reserve different documents and can produce different metrics.

```sh
work=$(mktemp -d runs/glimmer-study-XXXXXXXX)
"$py" -B -m scripts.glimmer_archive --archive "$work/teacher.rq" --receipt "$work/teacher.json"
"$py" -B -m scripts.glimmer_metal_pack "$work/teacher.rq" "$work/scan.json"
"$py" -B -m scripts.glimmer_metal_eval "$work/trial" "$work/scan.json"
```
