# Planning text compression for six multimodal models

These are **estimated tensor sizes in decimal GB** from the RotQuant SDK on
15 December 2026. Each link identifies the exact source configuration. The
planner constructed the declared Transformers class on the meta device.
It read no weights and ran no inference. Quality, speed and final file sizes
remain unmeasured for these plans.

| Source configuration | Text projections | Parameters covered | W3 | W4 | W5 | W6 | W8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json) | 400 | 88.9% | 15.378 | 18.419 | 21.460 | 24.501 | 30.583 |
| [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/1297fd7dfeac4598948a5d15886968435c81c2b7/config.json) | 416 | 84.5% | 18.865 | 22.011 | 25.156 | 28.302 | 34.593 |
| [google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B/blob/433813a669639fd7eaa83155828e9000ed357d53/config.json) | 276 | 36.8% | 7.174 | 7.409 | 7.644 | 7.878 | 8.348 |
| [google/gemma-4-E4B](https://huggingface.co/google/gemma-4-E4B/blob/11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd/config.json) | 343 | 50.0% | 9.459 | 9.956 | 10.452 | 10.949 | 11.942 |
| [google/gemma-4-12B](https://huggingface.co/google/gemma-4-12B/blob/1a2c7729392586f5ecddae8807ee2ef741eabb9a/config.json) | 328 | 91.1% | 6.295 | 7.658 | 9.020 | 10.383 | 13.108 |
| [google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B/blob/5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89/config.json) | 410 | 93.6% | 15.191 | 18.852 | 22.513 | 26.174 | 33.496 |

W4 assigns four bits to each eligible text projection weight. Each total
includes packed codes, scales, associated metadata and the remaining model
tensors. The coverage percentage uses all parameters in the instantiated
model. Source-only tensors ignored by Transformers, file headers, tokenizer
files, workspace and the KV cache are outside the estimate.

## Reading the results

- **Gemma 4 E2B and E4B** keep large per-layer embedding tables. At W4 the
  E2B estimate is only 0.249 GB smaller than the 12B estimate. At W3 the
  12B estimate is smaller. Compare planned bytes before selecting a model.
- **Gemma 4 12B** uses the unified model class. The planner preserves its
  image and audio projections. All dense Gemma plans leave KV capacity
  unknown because global and sliding attention use different head dimensions
  and some models reuse KV across layers. A strict VRAM limit blocks the plan.
- **[Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B/blob/24548b62aa021d562695c04aaf7758a1ea47990b/config.json)**
  has 128 experts per layer. The dense planner rejects the 22,837,985,280
  fused expert parameters it cannot pack. This variant needs an expert recipe.
- **Qwen3.8-27B** uses the Qwen3.5 architecture. The [streaming experiment](streaming.md)
  has a different budget because it isolates the text decoder and packs
  vocabulary matrices. The existing T4 measurements cover one block.
- **Muse Glimmer** keeps the vision encoder, both adapter matrices and final
  vision projection dense. Its 52 text blocks each contribute eight projections.

## Reproduce a plan offline

Place one linked configuration in a local directory as `config.json`. With
Transformers 5.27.1 and the repository's evaluation dependencies, run the
following from the repository root. The explicit vocabulary setting preserves
Gemma's embedding scale and Glimmer's embedding normalisation.

```python
from pathlib import Path

from rotquant.sdk import run_recipe

result = run_recipe(
    {
        "format": "rotquant-recipe-v1",
        "model": Path("path/to/config-directory"),
        "settings": {
            "bits": [3, 4, 5, 6, 8],
            "context_length": 2048,
            "dtype": "float16",
            "kv_cache": "fp16",
            "vocabulary": "keep",
        },
    },
    offline=True,
    plan_only=True,
)
for bits, estimate in result["plan"]["per_bit"].items():
    print(f"W{bits} {estimate['tensor_bytes'] / 1e9:.3f} GB")
```
