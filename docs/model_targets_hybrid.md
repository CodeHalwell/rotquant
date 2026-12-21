# Muse Glimmer and Nemotron recipe plans

**Planning only, 15 December 2026.** All three BF16 sources were public and
ungated when checked. The sizes below count tensor bytes from the pinned shard
indices, including auxiliary tensors. The local check used Transformers
5.27.1 with the original configs, remote code disabled and RotQuant's
`plan_model` on the meta device. No weights were loaded or compressed.

| Source and pinned config | Tensor index | Current outcome |
| --- | --- | --- |
| [Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/1297fd7dfeac4598948a5d15886968435c81c2b7/config.json) | [59.553 GB](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/1297fd7dfeac4598948a5d15886968435c81c2b7/model.safetensors.index.json) | Metadata plan succeeds for 416 text projections. |
| [NVIDIA Nemotron 3.5 Lightning 30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/config.json) | [65.842 GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/model.safetensors.index.json) | Blocked by fused expert coverage. |
| [NVIDIA Nemotron 3.5 Bolt 74B-A9B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16/blob/e09a4cedb1787db1760375ee5539f222cae0c672/config.json) | [149.770 GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16/blob/e09a4cedb1787db1760375ee5539f222cae0c672/model.safetensors.index.json) | Blocked by the unrecognised language submodel. |

## Muse Glimmer

`muse_glimmer` wraps `text_config.model_type=muse_glimmer_text`. The 52
decoder layers use 13 full and 39 sliding attention blocks with a 2,048-token
window. The configured context is 131,072. Excluding the three vision
bridge matrices leaves 25,163,726,848 text projection parameters. With
BF16, groups of 128 and the vocabulary retained, estimated tensor storage
is 22.011 GB at uniform W4 or 18.865 GB at uniform W3. These estimates
exclude file overhead, cache and workspace.

For a text study, require exactly 416 projections under
`model.language_model.layers` including each attention gate. Keep
`vision_tower`, `vision_adapter`, `vision_projection`, embeddings and
the untied output head at source precision. Start with RQ4 and compare RQ3
on the same development text. Check cached logits across the window boundary
and include an image prompt to catch processor or bridge regressions.

## Nemotron 3.5 Lightning

`nemotron_h` has 23 Mamba, 23 MoE and six attention blocks. The index
stores separate `backbone.layers.*.mixer.experts.*.{up,down}_proj.weight`
matrices. Transformers stacks these as rank-three tensors. The generic
planner rejects 29,374,808,064 uncovered routed parameters.

Implement a two-matrix, squared-ReLU expert adapter first. Check top-six
agreement among 128 experts per block. Preserve the router and its correction
bias, shared experts, Mamba state and convolution, and account for the separate
`mtp.*` tensors. Budget 262,144 positions from the config. The
[NVIDIA deployment table](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16#hardware-matrix)
lists 1M for specific runtime and hardware combinations.

## Nemotron 3.5 Bolt

`nemotron_h_omni` wraps `llm_config.model_type=nemotron_h_puzzle`. Resolve
that configuration with a reviewed loader before attempting inference.
The 262,144-position language model contains 40 Mamba, 40 MoE and eight
attention blocks. Read each `llm_config.block_configs` entry to derive the
expert count (240–496) and width (1,536–2,560). Verify all 13,824 routed
expert pairs under `language_model.backbone` before packing.

Reuse Lightning's up/down kernel only after validating the 1,024-dimensional
latent path. Keep the latent projections, router, shared experts, recurrent
parameters and visual path unchanged. Measure top-nine routing drift per
block and test image and video inputs separately.

For each recipe, retain complete file sizes and development results, freeze
the chosen mix, then follow the [fresh confirmation protocol](studies.md)
for paired perplexity, teacher KL and top-1 agreement. A text result covers
only the measured text workload.
