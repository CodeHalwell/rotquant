# Clef-2 and Inkling-2-Mini recipes

Clef-2 and Inkling-2-Mini test routed expert compression against the original release.
Each trial writes a source-dependent overlay, reloads its packed bytes into the
original architecture and compares predictions on the same development inputs.
**Inkling-2-Mini-Base supports inspection and size planning only.**
Every report has `qualified: false`. No full-model quality or serving result
has been measured here.

## Verified layouts

The following figures come from inspecting the pinned Hub configs and tensor
indices. Sizes count decimal GB. The indexed tensor total excludes separate
files such as Clef's 0.218 GB joint head and Inkling's speculative decoder.

| Recipe and pinned release | Physical layers | Applications per token | Routed experts per layer | Routed source GB | Indexed GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Cloudflare/clef-2](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df) | 40 | 40 | 8 of 256 | 64.425 | 113.647 |
| [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c) | 24 | 48 | 8 of 128 | 15.670 | 19.526 |
| [thinkingmachines/Inkling-2-Mini-Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a) | 24 | 48 | 8 of 128 | 15.670 | 19.526 |

* **Clef** uses the [release loader and joint schema head](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/joint_schema_model.py).
  Only the Qwen4 MoE routed BF16 matrices change. The vision encoder, shared
  experts, n-gram table, output embedding, routers and schema head stay intact.
  CUDA runs place the n-gram table on CPU. The default is four bits.
* **Inkling** starts from the released quantised weights. Layers 0–19 use NVFP4
  and 20–23 use MXFP8. Transformers converts the original scale and weight tensors
  to BF16 before fitting. The release's global NVFP4 tag is removed in memory so
  the architecture-specific converter handles both formats. The default is three
  bits, with four bits in layers 6–17. Those 12 layers run three times each and
  get packed once. The loop gates, small convolutions, attention, vision and
  output parameters stay unchanged. The optional MTP decoder is excluded.
* **Inkling Base** has the same tensor index and loop schedule as Mini, with
  separate weights, configuration and source hashes. The [Base model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/blob/b733a3f3232b24bf3f8015d80ca16705d972d40a/README.md)
  reports 26.4B total parameters and 5.4B active including the repeated passes.
  Its config sets a 524,288-token context. The release has no chat template.
  Before enabling experiments, validate raw completion scoring against Base
  and compare perplexity, teacher KL, top-1 agreement and per-pass routing.

## Inspect without weights

Run from the checkout with Python 3.11 or newer. The CPU regression tests use
Transformers 5.27.1 and small, randomly initialised decoder blocks. Inspection
requires only two metadata files per release.

```sh
uv run --extra eval python - <<'PY'
import json
from pathlib import Path
from huggingface_hub import snapshot_download
for name in ("clef-2", "inkling-2-mini", "inkling-2-mini-base"):
    spec = json.loads(Path(f"recipes/{name}.json").read_text())
    snapshot_download(spec["model"], revision=spec["revision"], local_dir=f"sources/{name}",
                      allow_patterns=["config.json", "model.safetensors.index.json"])
PY
uv run --extra eval python -m scripts.special_models recipes/clef-2.json \
  --source sources/clef-2 --output results/clef-inspect-001
uv run --extra eval python -m scripts.special_models recipes/inkling-2-mini.json \
  --source sources/inkling-2-mini --output results/inkling-inspect-001
uv run --extra eval python -m scripts.special_models recipes/inkling-2-mini-base.json \
  --source sources/inkling-2-mini-base --output results/inkling-base-plan-001
```

The Base recipe estimates a **14.748 GB lower bound** using 3-bit experts
outside the repeated core and 4-bit experts inside it. With `--bits 1` the
bound is **7.104 GB**. The `plan` field counts protected tensors, expert codes
and one byte of scale codes per 128 weights. It counts each shared layer once.
Rotation signs, secondary scales, codebooks, headers and side files add bytes.
These figures are planning estimates only. No weights are loaded.

Inspection checks both file hashes and complete expert key coverage. Experiments
also verify the pinned file inventory, Git blob IDs and LFS SHA256 digests
including the Clef processor and custom Python before loading it. Use a clean
snapshot directory per release and keep outputs elsewhere.

## Run an experiment

Choose Clef-2 or the post-trained Inkling-2-Mini. Limit the loop above to that
model and load its full inference snapshot by omitting `allow_patterns`
in the download above and using `ignore_patterns=["mtp.safetensors"]`. This
reference path expands the experts to BF16. Allow roughly 73 GB for Clef weights
on GPU plus about 41 GB host memory, or roughly 53 GB for Inkling on GPU, **plus**
conversion, activations and temporary tensors. A T4 cannot hold these dense
replays. `--device cpu` runs the same experiment in host memory.

For example, create a label-free selection batch for Clef, then run up to three
trials. The verification command prints a pin for the suite. Save it as
`SUITE_PIN` for paired scoring.

```sh
uv run --extra eval python -m scripts.verification_suite prepare banking77 \
  --role selection --count 8 --ledger results/tasks.sqlite3 --output results/clef-dev-001
uv run --extra eval --with tiktoken --with torchvision python -m scripts.special_models \
  recipes/clef-2.json --source sources/clef-2 --stage experiment \
  --prompts results/clef-dev-001/prompts.jsonl --rounds 3 --output results/clef-study-001
uv run --extra eval python -m scripts.verification_suite score \
  --suite results/clef-dev-001 --pin "$SUITE_PIN" --ledger results/tasks.sqlite3 \
  --teacher results/clef-study-001/trial-000/teacher.jsonl \
  --candidate results/clef-study-001/trial-000/candidate.jsonl \
  --output results/clef-pair-001.json
```

For Inkling, select a generation task and a fresh output directory.

```sh
uv run --extra eval python -m scripts.verification_suite prepare gsm8k \
  --role selection --count 8 --ledger results/tasks.sqlite3 --output results/inkling-dev-001
uv run --extra eval --with torchvision python -m scripts.special_models \
  recipes/inkling-2-mini.json --source sources/inkling-2-mini --stage experiment \
  --prompts results/inkling-dev-001/prompts.jsonl --rounds 3 --output results/inkling-study-001
```

The Inkling recipe limits greedy completions to 32 tokens for smoke tests.
Increase `max_new_tokens` in a recipe copy for longer answers. Both paths reject
excessive input lengths. For a separate RQ1 stress test, add `--bits 1` to set
all routed weights to one bit, including Inkling's repeated core. This override
accepts 1–8. Scales, signs and protected tensors still count towards size.

## Inputs and measurements

Use the suite's `prompts.jsonl` directly. The runner checks its selection role,
reservation, source pins, prompts and image hashes. It rejects confirmation
batches and answer fields. A standalone JSONL file can also supply development
examples with distinct string IDs. It is the caller's responsibility to keep
these separate from final holdouts. Example rows for Clef follow.

```jsonl
{"id":"choice-1","prompt":"My card expired","options":["replace card","change address"]}
{"id":"bool-1","prompt":{"items":4},"question":{"type":"noul","instructions":"Are there at least three items?"}}
```

Clef accepts one `choice`, `score` or `noul` question per row. Its probabilities
follow the supplied option order, or the native schema order for typed questions.
It measures full categorical teacher KL and top-1 decision agreement. Inkling
expects a text prompt, optionally choices, and generates text. Either model can
read an `images` list of paths relative to the prompt directory. Inkling measures
next-token perplexity on the rendered prompt excluding image placeholder targets,
teacher top-64 plus tail KL and exact top-1 agreement. Its `ppl_increase` is a
fraction relative to the released mixed-precision teacher. Generated answers are
scored separately. Routing overlap compares top-k sets on identical prompt
tokens, including a separate breakdown for each loop pass.

## Agent and artefacts

`scripts.special_models.run_recipe(..., stage="experiment", rounds=3, adviser=...)`
accepts a callable in place of `rotquant.adviser.advise`. Every completed trial
feeds the policy the architecture, widths, estimated bytes and development
metrics. It can shrink or recover widths, refine the rotation seed, or stop
for inspection. Each round reloads the original weights. Search stops on a
duplicate, an inspection request, or the budget of 1–16 trials. For multiple
rounds, the top-level `report.json` lists the non-dominated trials by estimated
payload and decision KL or prompt perplexity increase. Each `trial-NNN` folder
holds its own report, predictions and packed experts. A single trial writes
directly in the output directory. Existing directories are never overwritten.

Each overlay stores rotated codes in groups of 128 with eight-bit scales,
signs, per-file hashes and a manifest. `overlay.bytes` counts the actual files.
`estimated_payload_bytes` subtracts the original routed matrices and their
scales from the verified inference snapshot and adds the overlay. It estimates
a future repack. Actual disk use includes the original source and **every**
overlay. Serving speed, compressed GPU residency and standalone export remain
unmeasured.
