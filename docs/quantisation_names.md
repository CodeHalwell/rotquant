# Naming measured RotQuant checkpoints

Use **Qwen4-35B-A3B-RQ-BT-1.58bpw** in a model picker. Use
**Qwen4-35B-A3B-RQ-BT-H128-Givens-QAT4-W5-PLEsign-1.58bpw** when comparing recipes.
The first name describes the same package as the second. RQ1 through RQ8 are
planning tiers. A finished package gets its rate from the files on disk.

## How the rate is measured

Divide eight times the complete package size in bytes by the number of original
floating-point parameters represented. Round once to two decimals for display.
The JSON descriptor retains the counts and unrounded ratio.

For the measured direct Qwen4 text package, the numerator includes the expert
frames, body, vocabulary, n-gram table, protected tensors, tokenizer and
manifests. The denominator includes the untied output head and the large n-gram
table. The model's advertised 35B count and active parameter count cover
different subsets. The pinned source inventory lists 55,518,065,792 BF16
parameters and 35 integer lookup entries separately. The 35 entries contribute
bytes only. Vision, multi-token prediction, training logs and runtime buffers
are outside the text package.

| Measurement | Value |
| --- | ---: |
| Source tensor bytes, including integer entries | 111,036,131,864 |
| Complete measured package bytes | 10,987,783,355 |
| Measured bits per parameter | 1.5833092451 |

## Reading the recipe

| Label | Meaning |
| --- | --- |
| RQ-BT | Routed projections use both binary and ternary rows. B and T denote single-alphabet variants. |
| H128 | A signed Hadamard transform operates on 128-element groups. |
| Givens | At least one stored projection retained nonzero angle corrections. |
| QAT4 | Four quantisation-aware optimiser steps were run. The selected state may come from an earlier step. |
| PTQ | The verified recipe used zero optimiser steps. Unknown step counts are omitted. |
| Refine2x8 | Two rounds of discrete refinement considered up to eight code edits per row each. |
| W5 | Five-bit body setting. Protected tensors retain their declared exceptions. |
| PLEsign, PLEtrellis10 or PLEtrellis10Refined | Encoding used for the n-gram embedding table. |
| Gains | At least one layer accepted a fitted correction to its expert scales. |
| DF11aux | The separately supplied archive losslessly compressed the remaining BF16 data. The quantised model still has approximation error relative to its source. |
| rANS | The archive also saved bytes by entropy coding non-BF16 streams. |
| BF16-DF11 | Reserved for lossless coding of an original BF16 model. |

The name describes the artifact being measured. When a DF11 teacher
feeds a quantisation run, keep the teacher digest in the experiment
record. Put `DF11aux` on the resulting student only if its own transport
archive contains compressed BF16 data. Unpacking that archive restores
the student exactly. The original teacher has a separate name and size.

## Using the descriptor

For a direct package, supply a trusted model manifest digest. Older training
runs can also supply a pinned configuration and its neighbouring layer receipts.
Both the configuration and the layer hashes must match. A verified recovery
manifest can supply the optimiser count directly.

```python
import json
from pathlib import Path
from rotquant.naming import qwen4_name

run = Path("my-run")
name = qwen4_name(
    run / "model",
    manifest_sha256,
    recipe=run / "config.json",
    recipe_sha256=config_sha256,
)
print(name.short_name)
print(name.detailed_name)
print(json.dumps(name.to_dict()))
```

For a DFloat11 archive, also pass `auxiliary=archive / "receipt.json"` and
`auxiliary_sha256=receipt_sha256`. The helper checks the receipt's bit-exact
round-trip result, original manifest and byte count, and the measured length and SHA-256
of the adjacent `model.rqdf`. The displayed rate then uses the archive length.

For another architecture, construct
`QuantisationName("Example-7B", "W4", 3_680_000_000, 7_000_000_000)`
from independently verified counts. Its short name is
`Example-7B-RQ-W4-4.21bpw`. The general constructor trusts the caller's
measurements. The Qwen4 helper verifies them against the package.

`filename()` suggests a filesystem-safe name. Passing an extension such as
`filename("gguf")` only changes that suggestion. These helpers leave all
files untouched. Use the manifest or archive digest to distinguish packages
that round to the same displayed rate.
