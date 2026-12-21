# Prepare a compression recipe

## Paste a model link

Open **Agents → Prepare a recipe** or **Models → Compression sources → Plan from URL**.
Paste a public link such as [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
or an `owner/model` ID. Pasting starts the lookup. When typing, press Return
or **Plan model**. Use **Refresh** to check a newer revision. Studio saves
each successful lookup under a new `runs/recipe-drafts/draft-*/` directory.

The local planner requests public Hub metadata and, when listed, the root
`config.json` pinned to the resolved commit. Links to files select the repository
and revision. Even for a link to a weight file, the file itself is never requested.
No login token, model weights, tokenizer, repository code, GPU or external
agent is needed. The two requests can require an internet connection even
when uv and Transformers run in offline mode.

For a supported decoder, the planner uses built-in Transformers classes to
construct a model of tensor shapes on the PyTorch meta device. Review the
architecture, parameter coverage, size estimates and available cache estimate.
Expand **Optimisation steps** for calibration, mixed precision and held-out
evaluation. These are proposed experiments. The planner never launches them.

A missing or restricted config, an adapter, an already packed export, an
unsupported task or an unhandled expert layout gets a design brief when
public metadata is available. Private or missing repositories can fail lookup.
A config-only estimate with no standard safetensors source requires locating
the original tensors before a study. The planner reuses a bundled profile
only when model ID, commit and config digest match.

## Work offline

Choose **Catalogue** to clear a link, then select a model. You can also
search by name, publisher or architecture in **Models → Compression sources**.
These are the [11 bundled plans](../recipes/model-plans.json).

| Selection | What the draft gives you |
| --- | --- |
| Qwen3.8 27B, Muse Glimmer 30B, Gemma 4 E2B, E4B, 12B and 31B | [Five uniform size estimates](model_targets_dense.md) and a metadata-only SDK recipe |
| Inkling 2 Mini Base | [Config and index inspection](special_models.md#inspect-without-weights) for the original mixed-precision experts. Base needs raw completion scoring. |
| Gemma 4 26B-A4B | A design brief for [fused expert coverage](model_targets_dense.md#reading-the-results) |
| Nemotron 3.5 Lightning and Bolt | [Separate design briefs](model_targets_hybrid.md) for the fused Mamba/MoE layout and the nested variable-width loader |
| Qwen4 35B-A3B | A brief referencing the two existing [release evaluations](qwen4_fidelity_2026-12-15.md) |

## How the local agent chooses tiers

For a model with estimates, set a file limit in decimal GB or leave **0**
for no limit. The agent filters the uniform 3, 4, 5, 6 and 8-bit estimates.
**Smaller file** keeps the three smallest candidates. **Higher precision**
keeps the three highest precisions within the limit. If none fit, the agent
leaves the shortlist empty and keeps all five estimates available for
inspection. Either way, allow space for checkpoint headers and auxiliary
files. Tensor bytes and peak serving memory are separate measurements.

For example, at 8 GB, Gemma 4 12B has two candidates at **6.295 GB** and
**7.658 GB**. These calculations use 16-bit vocabulary and multimodal
tensors. Quality and speed remain unmeasured. KV capacity stays unknown
where the layer layout requires a more specific estimate.

After editing the goal or selecting a bundled plan, **Save draft** writes a new `runs/recipe-drafts/draft-*/` folder every time.

- `plan.json` includes the pinned revision and config digest, target and protected
  components, checks, settings and any recommended tiers.
- `recipe.json` contains the selected workflow. The six bundled SDK recipes have
  `plan_only: true`. Inkling Base accepts inspection only. The four
  `rotquant-design-v1` briefs describe future work and cannot be executed.

**Ask another agent to review** is optional. [Provider review](agents.md)
sends the draft on request. It cannot approve a study. **Assign a study**
uses the separate setup in Optimise. The suggested acceptance rule for
future runs is a one-sided 95% upper bound below +2% perplexity increase
on fresh documents, alongside teacher KL, top-1 agreement and complete
artifact size.

## Export or verify from a checkout

The [CLI](../scripts/plan_recipe.py) uses `--url` for a public lookup and
`--model owner/model` for the bundled catalogue. It exports the full baseline plan. Studio
also offers interactive shortlisting. Use an unused output directory.

```bash
uv run --offline --no-sync python -m scripts.plan_recipe \
  --url https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct \
  --output runs/smollm2-plan-001
uv run --offline --no-sync python -m scripts.plan_recipe
uv run --offline --no-sync python -m scripts.plan_recipe \
  --model google/gemma-4-12B --output runs/gemma-12b-plan-001
```

With the evaluation environment installed, supply a local copy of the
[pinned config](https://huggingface.co/google/gemma-4-12B/blob/1a2c7729392586f5ecddae8807ee2ef741eabb9a/config.json)
to repeat the calculation. The verifier checks its exact file digest,
copies only that file to a temporary directory and compares the SDK's
projection count, coverage, cache availability and each byte estimate.
Omit `--verify` to check just the digest for any of the 11 models.

```bash
uv run --offline --no-sync python -m scripts.plan_recipe \
  --model google/gemma-4-12B --config /path/to/config.json --verify
```

The 15 December planning check used Transformers 5.27.1. All 11 config
hashes matched and all 30 tensor estimates reproduced offline. The
catalogue is embedded in the Mac binary. Rebuild Studio after changing
the source manifest.
