# How the Qwen4-35B-A3B text releases were compressed

Both releases start from Unsloth’s mixed-precision UD-IQ1_S backbone. RotQuant
[removed the unused multi-token prediction branch and split packed projections](qwen4_metal_recovery.md#how-we-selected-the-checkpoint),
compressed the n-gram table and calibrated the outputs. Neither release used
rotation-aware training or quantisation-aware fine-tuning. The 15 GB table
uses fixed rotations during post-training quantisation.

| Component | [12 GB receipt](../research/results/qwen4_blind_2026_12_14.json) | [15 GB receipt](../research/results/qwen4_14998_report_2026_12_14.json) |
| --- | --- | --- |
| Complete text package | 11,994,454,509 bytes | 14,998,010,288 bytes |
| GGUF including tokenizer | 9,273,238,624 bytes | 9,265,292,384 bytes |
| N-gram table including its manifest | 2,721,215,557 bytes | 5,732,717,614 bytes |
| Package manifest | 328 bytes | 290 bytes |
| Compression and effective bits per original text weight | 9.26× and 1.728 bits | 7.40× and 2.161 bits |
| Table encoding | Centred IQ4_NL source rows, circular trellis with 10 state bits, 128 code bits and one scale byte per row | One signed 128-dimensional Hadamard rotation per shard, Gaussian 2-bit and 3-bit codebooks, FP16 row scales. One ternary shard, 112 two-bit and 15 three-bit shards |
| Calibration | Inherits the 15 GB output scaling. Router ×0.85, routed and shared down projections ×0.925 and ×1.025, layer 1 PLE value ×0.94, English frequency and confidence corrections | Output ×0.960709 fitted on 64 English C4 windows and folded into Q4_K scales |

The [source inventory calculation](../scripts/qwen4_14998_report.py#L84-L100)
counts 35,037,607,040 backbone weights and 20,480,458,752 n-gram values.
Divide eight times the package bytes by 55,518,065,792 for effective bits per
weight. The reference payload of 111,036,131,864 bytes includes 35 integer
lookup entries. Both comparisons exclude vision, multi-token prediction,
runtime buffers and the KV cache.

## What the GGUF headers contain

Both 40-layer backbones use the same formats. Counts below refer to layers
per projection. Each routed tensor covers 256 experts.

| Projection | Stored formats |
| --- | --- |
| Routed gate and up, each | IQ1_S × 24, IQ1_M × 8, IQ2_XXS × 8 |
| Routed down | IQ2_XXS × 32, IQ2_XS × 8 |
| Shared gate, up and down | Q5_K × 40 each |
| Full attention query, key, value and output | Q5_K × 10 each |
| Recurrent QKV, gate and output | Q4_K × 30 each |
| Routers and normalisation | FP32 |
| Token embeddings and output projection | IQ4_NL and Q4_K respectively |

Follow the [15 GB rotation and scale fitting](../scripts/qwen4_small_table.py#L59-L138)
or the [12 GB trellis encoder](../scripts/qwen4_dense17.py#L247-L264).
The 12 GB exporter [changes expert scales while preserving integer codes](../scripts/qwen4_trellis_recover.py#L97-L124)
and [applies a confidence correction](../scripts/qwen4_confidence.py#L61-L95)
using [62 fitted coefficients](../research/results/qwen4_confidence_fit_2026_12_14.json).

## Separate experiments

Earlier prototypes used [rotated expert weights](qwen4_hill_l4.md#L66)
and [teacher-guided scale fitting with rank-nine corrections](qwen4_routing_l4.md#L9-L13).
Those expert implementations did not ship. A later [12 GB distillation trial](qwen4_student_distillation.md#L3-L23)
updated only output calibration. Eleven of twelve variants lowered teacher KL,
but all raised development perplexity. The published weights stayed unchanged.

## Recheck local package metadata

From the checkout, set `MODEL12` and `MODEL15` to the two package directories
containing `backbone.gguf`. Use the prepared evaluation environment and pinned
llama.cpp checkout. This checks metadata and file lengths without inference
or a full payload hash.

```bash
uv run --offline --no-sync python - "$MODEL12" "$MODEL15" <<'PY'
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path
from scripts.qwen4_hybrid_backbone import _reader

for size, folder in zip(("12gb", "15gb"), sys.argv[1:], strict=True):
    root = Path(folder)
    receipt = Path(f"research/results/qwen4_fidelity_{size}_2026_12_15.json")
    expected = json.loads(receipt.read_bytes())["candidate"]
    raw = (root / "manifest.json").read_bytes()
    table = (root / "ngram" / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected["manifest_sha256"]
    assert hashlib.sha256(table).hexdigest() == json.loads(raw)["table"]["manifest_sha256"]
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    assert total == expected["artifact_bytes"]
    layout = json.loads(table)["config"]["layout"]
    print(size, total, Counter(layout["bits"]) if "bits" in layout else layout)
    reader = _reader(root / "backbone.gguf")
    print(Counter((re.sub(r"^blk\.\d+\.", "", t.name), t.tensor_type.name)
                  for t in reader.tensors))
PY
```
