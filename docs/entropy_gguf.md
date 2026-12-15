# Lossless archive for native-v3 GGUF

This is an offline distribution format. Restore the GGUF before loading it
into the existing runtime. GPU memory requirements do not change. The
encoder reads native-v3 tensor offsets using the local llama.cpp GGUF reader
and requires its Python dependencies. The C++17 codec compiles in a temporary
directory when invoked. Set `CXX` to a compiler executable if needed.

```bash
python -m scripts.entropy_gguf pack model.gguf model.gguf.rqans \
  --llama-cpp third_party/llama.cpp
python -m scripts.entropy_gguf unpack model.gguf.rqans restored.gguf \
  --expected-sha256 235f019144f44115774232a9ec2be30ecfec0ace3c46faf5fb51cb1aa612821f
```

The example SHA-256 belongs to the measured 4B file below. For other inputs
use the SHA-256 of your original file. Output paths must be fresh. Restoring
requires disk space for the reconstructed model and defaults to a 64 GiB
maximum. Set `--max-bytes` in bytes to change that limit.

Each native-v3 matrix contains a 64-byte header, an LSB-first stream of
packed integer codes, scale data and a codebook. The encoder counts symbols
directly from bounded chunks of the code stream, then writes a 12-bit
frequency table and four interleaved byte-renormalised rANS states.
Headers, scale data, partial words, signs, tokenizer data and GGUF padding
use DEFLATE, optionally with even and odd bytes separated. Every chunk keeps
its raw bytes if compression loses. Each uncompressed chunk is at most 4 MiB.
Restoration checks lengths, the decoder's final states and the original SHA-256
before publishing the output.

## Qwen3.5-4B measurement

For the [2.75 GB experiment](qwen35_mixed_2750.md), the text component of
`w8mixed_1_step0` contains 201 rotated scalar matrices. The archive saved
109,900,499 bytes of text storage. The restored file and the source produced
the same SHA-256 in independent on-disk checks.

| Region | Original bytes | Stored bytes |
| --- | ---: | ---: |
| W3 | 31,457,280 | 29,738,373 |
| W4 | 1,363,148,800 | 1,301,359,651 |
| W5 | 471,859,200 | 457,399,464 |
| W6 | 476,774,400 | 463,946,333 |
| Other | 63,290,400 | 44,185,712 |
| Archive header | 0 | 48 |
| **Total** | **2,406,530,080** | **2,296,629,581** |

The archive SHA-256 is
`c987f98ff55243ccb080b071fef4c7ca88a0e46c1fa70d31be8f583c490fb1d1`.
Packing took 67.0 seconds and unpacking took 77.3 seconds in this run.
The numbers cover the text file only. The vision sidecar remains separate.


## Restore the 4B archive and vision pair

The [two-file payload receipt](../research/results/qwen35_entropy_2500_2026_12_12.json)
records 2,475,167,765 bytes in total. The 4-bit vision sidecar is lossy.
Reconstructed vision weights have 2.03% relative L2 error. This is a weight
comparison only. No visual task score was measured. The text file restores
byte-for-byte to the previously evaluated W3/W4/W5 model with W6 vocabulary.

Run from the RotQuant repository in the evaluation environment. Set `PAIR`
to the directory containing `payload/` and `receipt.json`. The example
creates a fresh `restored/` directory. Allow at least 3,073,591,232 bytes for
the restored weights, plus temporary workspace.

```bash
export PAIR="/path/to/lossless"
mkdir "$PAIR/restored"
python -m scripts.entropy_gguf unpack "$PAIR/payload/model.gguf.rqans" \
  "$PAIR/restored/model.gguf" \
  --expected-sha256 235f019144f44115774232a9ec2be30ecfec0ace3c46faf5fb51cb1aa612821f
python - <<'PY'
from pathlib import Path
import os
from rotquant.checkpoint import _sha256
from rotquant.vision_packing import unpack_vision

root = Path(os.environ["PAIR"])
vision = root / "payload" / "vision-4.safetensors"
if _sha256(vision) != "5464e873bb306d3271d0def239edabe6a8c5b79321666961083a47b4dd475e50":
    raise ValueError("vision SHA-256 mismatch")
unpack_vision(vision, root / "restored" / "auxiliary.safetensors", expected_bits=4)
PY
```

Use the patched RotQuant GGUF runtime for text. Image use requires a vision
loader for the reconstructed sidecar. Neither file in the archive is a
directly loadable native text model. See `docs/qwen35_mixed_2750.md` for
the text baseline.
