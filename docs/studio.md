# RotQuant Studio

Studio opens in **Chat** with the 12 GB Qwen4 release selected. Send a message to try it, or open **Models** to choose your own files.

| I want to… | Start here |
| --- | --- |
| Chat with Qwen4, Glimmer or a local GGUF | [Chat and Models](#serve-and-chat) |
| Compare replies, speed or measured quality | [Compare and Quality](#compare-replies-and-check-quality) |
| Compress a Transformers checkpoint | [Optimise](#create-a-study) · [Agents](#assign-a-study) · [Colab](#run-on-colab) |
| Find a previous run or recover its files | [Results and History](#read-results) · [Colab recovery](#colab-storage-and-recovery) |

## Launch from the checkout

On an Apple Silicon Mac, install Rust with Cargo, `uv`, Git, CMake and the Xcode command-line tools. Check the [memory and disk requirements](qwen4_quickstart.md#before-you-start), then run these commands from the repository root.

```bash
uv sync --locked --extra eval
cargo run --release --locked --manifest-path app/Cargo.toml
```

For Finder, run `bash app/package-macos.sh` then `open app/dist/RotQuant.app`. The [packager](../app/package-macos.sh) uses the Bitshift icon and local ad hoc signing by default. It accepts a PNG or ICNS path and `--no-sign`. Keep the checkout and Python environment in place. Repackage after moving them.

## Serve and chat

1. In **Models → Chat models**, choose **Open chat** on Qwen4-35B-A3B **12 GB** (11.994 GB) or **15 GB** (14.998 GB). The first load can download the package, verify it and build the Metal server.
2. In **Chat**, try “Explain why the sky is blue in two sentences.” Sending loads the model automatically. **Load model** starts it without a prompt. **Unload** before switching models or changing context.
3. **Thinking** opens as the local model streams reasoning. After generation, click the heading to reopen it. The heading appears only when the server returns separate reasoning. **Copy** and the next prompt use answer text only.
4. Expand the timing under a reply. **First model output** includes reasoning. **First visible answer** measures the wait for answer text. Check decode tokens/s and cached prompt tokens separately. **Retry** replaces the latest answer. **New chat** starts over. Find up to 30 conversations in **Recent chats** until you quit.

If a long passage repeats exactly, Studio stops that request. **Show stopped output** reveals the partial answer. **Retry with repetition protection** resends the question once with llama.cpp’s DRY sampler for that attempt. The stopped exchange stays in the local transcript and is skipped in future prompts. **Compare** shows each model’s reasoning separately and leaves it out of exported answers.

**Settings** offers Balanced, Precise and Creative presets. Qwen4 uses Low reasoning with a 512-token budget. **Save settings** saves numeric controls and toggles per model. Conversation text, system prompts and stop sequences stay in memory. **Copy API URL** copies the running server’s local base URL including `/v1` for [API clients](qwen4_quickstart.md#use-the-local-api).

### Serve Glimmer on Metal

Choose **Models → Chat models → Glimmer 1.5 · 11 GB → Open chat**.
Send a prompt or use **Load model**. On first use Studio downloads the public
[11 GB checkpoint](https://huggingface.co/HallD/Muse-Glimmer-1.5-30B-RotQuant-11GB),
verifies it and prepares the tokenizer. Your first prompt stays queued until
Metal is ready. Later launches use the cached files. To use an existing copy,
select its folder in **System → Local models → Glimmer 11 GB** and **Save paths**.
The [Glimmer serving guide](glimmer_serving.md) covers disk space, the cache
and the local API. Glimmer has a fixed 2,048-token context and
uses greedy decoding. Its settings omit llama.cpp sampling and DRY controls.

### Add a GGUF

In **Models → Chat models → Add GGUF**, choose an original, single-file GGUF v2 or v3 with a supported text decoder and tokenizer. Split files, adapters, symlinks and a RotQuant `backbone.gguf` alone are unsupported. Studio records the path, checks it again on load and lets llama.cpp handle the model’s chat template. **Forget** leaves the file on disk.

If Studio cannot find `llama-server`, build it with `bash scripts/build_rotquant_llama_cpp.sh` or select a trusted executable in **System → Local models → Qwen4 files → llama-server** and **Save paths**.

### Reuse a local release

In **System → Local models → Qwen4 files**, select a [complete published folder](qwen4_quickstart.md#start-a-chat) and the patched `llama-server`. Keep both manifests, `backbone.gguf` and all 128 n-gram shards together. **Save paths** stores the selection in `~/Library/Application Support/RotQuant/Studio/machine.json`. Blank model paths use automatic setup.

Saved paths take precedence over `ROTQUANT_12GB_MODEL`, `ROTQUANT_15GB_MODEL` and `ROTQUANT_LLAMA_SERVER`. Choose **Use environment → Save paths** to adopt those values.

### Check memory

**Chat → Settings → Context** starts at 8,192 tokens, capped by a smaller declared GGUF context. The prompt, history, reasoning and answer share the context. **Auto fit** uses current free RAM and the reserve in **System** (initially 2 GiB). GGUFs without a reliable cache estimate show file size only and cannot use Auto fit.

**System** shows CPU, GPU, memory and disk readings. After load, compare the [memory estimate](hardware.md#estimated-memory-for-one-metal-slot) with the change in system-wide available RAM. Other apps can affect that figure. Placement, KV cache, recurrent state and workspace sizes come from server logs when reported. **Appearance** previews colours and icons.

## Compare replies and check quality

- **Compare** runs one shared prompt on two models, one at a time. Unload Chat first. Studio uses a common context, greedy decoding and seed 0. The Qwen4 pair uses Low reasoning. Other pairs use model templates. **Repeat with warm cache** sends each request twice per load. Check the cache counters for actual reuse. **Copy comparison JSON** includes your prompt, replies and timings.
- **Quality** reads saved [Qwen4 evaluations](qwen4_fidelity.md#interpret-the-report) from [research/results](../research/results). **Awaiting evaluation receipt** means there’s no report for that release yet. **Refresh** rereads the files. Expand **Why did the score change?** for [earlier and current measurements](qwen4_fidelity_2026-12-15.md#why-the-scores-changed). Each fresh report compares one release with its BF16 teacher on 512 documents. Lower perplexity (PPL) and KL are better. Top-1 agreement is the share of matching next-token predictions. Grouping the teacher’s tail beyond its top 64 tokens gives a lower bound on KL. **Confirmed below 2%** requires both the PPL increase and its one-sided 95% upper bound to be below 2%. The [12 GB distillation check](qwen4_student_distillation.md) uses development data only.

## Plan before starting a study

Open **Agents → Prepare a recipe** or **Models → Compression sources → Plan from URL**.
Paste a public Hugging Face link. The [local agent](recipe_planning.md) reads
metadata and saves a plan and recipe automatically. Expand **Optimisation steps**
to see the proposed experiments. Choose **Catalogue** to use the 11 bundled plans
offline. Preparing a recipe needs no agent provider, source weights or GPU.

## Create a study

For a first run with no files, choose **Optimise → Try a sample**. Studio generates an untrained one-layer Llama, four short documents and an offline CPU recipe in a new folder under `runs/studio-examples/`. **Inspect model** shows the estimated file and memory sizes. Choose **Back to Optimise → Review → Start study** to compare RQ3 and RQ4 on the example text. These scores demonstrate the workflow only. **Back to my setup** restores the previous form. **Assign to agent** opens a review screen. Only **Assign study** contacts the provider.

For a quick offline check, choose **Optimise → CPU check · your model**, supply a small local Transformers folder and click **Run CPU check**. This uses synthetic text to check the pipeline.

For a measured compression study, follow the five steps in **Optimise**. Use the buttons at the top to jump between **Model**, **Compute**, **Text**, **Targets** and **Review**.

1. **Choose a model.** Use **Local decoder** with a folder such as `/models/mistral-7b` containing `config.json`, tokenizer and safetensors. **Models → Compression sources → Choose folder** inspects headers and offers **Open in Optimise** for eligible checkpoints. For **Qwen3.5 4B**, leave the override blank to keep the [pinned model](../recipes/qwen35-4b.json).
2. **Choose where to run.** Select **Local** or [**Google Colab**](#run-on-colab). **Storage and network** controls results, cache and the shared holdout ledger.
3. **Provide development text.** **Check file** checks the structure of a local file up to 4 MiB without uploading text. Tokenisation happens in the study. Enter `data/development.jsonl` with distinct `calibration` and `selection` documents, or use plain text separated by blank lines. [Generate development data](verification_suite.md#text-for-automatic-compression). Keep confirmation off during tuning.
4. **Set the search range.** Try RQ4 for one round, then compare RQ3–RQ5. RQ1 is experimental. A tier sets the starting precision. Trials can mix widths. Under **Override recipe targets**, try **Best quality within limit**, **File limit** `2.65` GB and **Perplexity increase** `2` for a 2% limit. File sizes use decimal GB and VRAM uses GiB.
5. **Review and start.** **Inspect model** estimates coverage and memory without data. **Start study** measures compressed candidates. The built-in optimiser uses development scores to choose the next trial.

Use the dedicated [Qwen4 hybrid](qwen4_fidelity.md) and [Clef-2 and Inkling-2-Mini](special_models.md) runners for those architectures.

### Assign a study

Set hard limits in Optimise, then choose **Assign to agent**. In **Agents**, review the study, choose an installed and signed-in Claude Code, Codex or Antigravity adapter and enter a goal such as “Compare RQ3 and RQ4 by size and development perplexity. Recommend the next trial.” Click **Assign study** and review permission requests. The adapter can request one configured study and see development metrics. **Cancel agent** ends the agent’s turn. Use **Activity** to stop a local job. Colab requires an existing session. See [agent setup and permissions](agents.md) and [Colab MCP](colab_mcp.md).

### Confirm on fresh text

Enable **Confirm finalists on fresh data** before starting. Set **Fresh batches** to a directory with [one unused batch per tier](studies.md#confirm-finalists-on-fresh-text), each containing `test` and `long_test` documents. Studio freezes finalists before confirmation. On Colab all visible .txt and .jsonl files in this folder are uploaded. Keep the same SQLite holdout ledger across studies. Set **Holdout ledger** to `runs/holdouts.sqlite3` for a new series or reuse the path from your existing receipt. An interrupted run can consume a batch.

## Read results

- **Results** shows a plan or measured study. Hover over points to see bytes and selection PPL. The size–quality frontier can include trials over budget. Look for `qualified: true` in the [confirmation report](studies.md#read-the-evidence). `development_only` still needs confirmation.
- **History** searches `runs/` and the selected results folder. Open a report, duplicate an eligible configuration or reconnect to Colab. **Results → Open report** accepts a saved `study.json` elsewhere.
- **Activity** shows session logs and job controls. **Copy log** helps with diagnostics.

## Run on Colab

Sign in from Terminal on the same Mac as Studio.

```bash
uvx --from google-colab-cli==0.8.1 colab --auth=oauth2 sessions
```

Under **Optimise → Google Colab**, enter an exact GPU session name such as `study-t4`. **New GPU** can consume compute units even for inspection. Choose a Hub model or explicitly enable **Upload this local model to Colab**. Studio sends the recipe, sources and selected inputs to a new `/content/rq-<id>/`.

Choose **Download checkpoints with the reports** before starting if you want weights from passing confirmations. Development weights are temporary. By default, Studio collects reports and logs under `runs/rq-<id>/output/`.

### Colab storage and recovery

| Destination | Setup on an existing session |
| --- | --- |
| Runtime disk | Collect before the runtime expires. |
| Google Drive | **Mount Google Drive**, approve in Terminal and the browser, then **Check storage**. The default folder is `/content/drive/MyDrive/rotquant`. |
| Custom mount | Enter a subfolder on a real mount, for example `/mnt/data/rotquant`. |

**Check storage** shows runtime disk, GPU memory and volume capacity. Computation still needs runtime disk. To reuse weights, put a complete safetensors folder under `models/dense-1/` on the volume. In step 1 choose **Use mounted model**, enter `dense-1` and supply development text for the study. The worker verifies the files and loads them offline from runtime disk. Check `output/results/staged-model.json` for hashes.

- **Running job.** Wait for **Copy receipt path** before **Detach**. Use **History → Reconnect** with the original `receipt.json`. Reconnect within an hour if the worker is waiting for the controller to register document fingerprints.
- **Finished archive.** Keep the original receipt, private `.volume-key` and shared ledger locally. After a runtime expires, mount the same volume at the same path on a replacement session. Enter its name, choose **Restore archive** and select the original receipt. Studio verifies the signed result and downloaded bytes. A progress snapshot alone cannot restore interrupted computation.

### CLI and Python API

<details>
<summary>Submit, reconnect and inspect from a terminal</summary>

This example launches a separate development study. Replace the receipt placeholder with the path the command prints.

```bash
uv run --no-sync python -m rotquant.colab run recipes/qwen35-4b.json \
  --session study-t4 --tiers RQ3,RQ4 --rounds 3 --detach \
  --holdout-ledger runs/holdouts.sqlite3
receipt="runs/rq-REPLACE_WITH_JOB_ID/receipt.json"
uv run --no-sync python -m rotquant.colab status "$receipt"
uv run --no-sync python -m rotquant.colab resume "$receipt"
```

At submission, use `--volume /content/drive/MyDrive/rotquant` for mounted archives and optionally `--volume-model dense-1 --data data/development.jsonl`. To confirm and collect weights, include `--data data/development.jsonl --confirm --holdout-data data/confirmation --weights`. Add `--restore-session replacement` to `resume` to recover a completed archive.

The [Python controller](../rotquant/colab.py) also supports inspection and collection.

```python
from rotquant import colab

job = colab.submit("recipes/qwen35-4b.json", session="study-t4", plan_only=True)
print(colab.status(job["receipt"])["state"])
print(colab.resume(job["receipt"])["colab"]["directory"])
```

</details>

See the [Unsloth source review](unsloth_review_2026-12-15.md) for the workflows that informed Studio’s design.
