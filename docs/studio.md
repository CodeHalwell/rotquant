# RotQuant Studio

Use **Optimise** to compare compressed versions of a dense decoder locally or on a Colab GPU. Use **Serve** to chat with either published Qwen4-35B-A3B hybrid on Apple Silicon. The native [Rust app](../app/src/main.rs) runs the Python optimiser and the patched llama.cpp server from this checkout.

| Goal | Start here |
| --- | --- |
| Fit a local Transformers model or the pinned Qwen3.5-4B recipe | [Create a study](#create-a-study) |
| Check measured bytes, perplexity and fresh confirmation | [Read results](#read-results) |
| Use an installed coding agent to supervise a study | [Assign a study](agents.md) |
| Run a public 12 GB or 15 GB release locally | [Serve and chat](#serve-and-chat) |
| Evaluate the published hybrids, Clef-2 or Inkling-2-Mini | Use the separate [Qwen4 fidelity](qwen4_fidelity.md) or [specialist model](special_models.md) runners. These architectures have their own loaders and evaluation protocols. |

## Launch from the checkout

Install Rust with Cargo, `uv` and the Xcode command-line tools on macOS. For Qwen4 serving, also install Git and CMake. Studio uses API-only mode, so the browser UI build is optional. See the [Mac prerequisites](qwen4_quickstart.md#before-you-start) for disk and memory guidance.

```bash
uv sync --locked --extra eval
cargo run --release --locked --manifest-path app/Cargo.toml
```

To create a Finder app, run the [packaging script](../app/package-macos.sh) from the checkout.

```bash
bash app/package-macos.sh
open app/dist/RotQuant.app
```

The script uses the Bitshift icon by default. It accepts a PNG or ICNS path and supports `--no-sign` to skip local ad hoc signing. The bundle records the checkout location in `ROTQUANT_ROOT` and a launch path for `uv`. Keep the checkout and its Python environment in place. Repackage after moving them. The bundle contains the desktop executable and icon. Models download separately.

## Create a study

1. Open **Optimise** and select **Local** or [**Google Colab**](#run-on-colab). For **Dense decoder**, choose a local model folder with config, tokenizer and safetensors. For **Qwen3.5 4B**, leave **Source model** blank to keep the [pinned Hub revision](../recipes/qwen35-4b.json).
2. Choose **Inspect model** to read the architecture, estimated tensor sizes, serving floor, cache and workspace requirements, and any budget conflicts. Inspection produces estimates. A measured export requires **Start study**.
3. For local offline work, supply a **Development** JSONL file with `calibration` and `selection` rows. The [verification suite](verification_suite.md#text-for-automatic-compression) creates these files. **Storage and network** controls the results directory, local cache, holdout ledger and file access. The [local recipe](../recipes/local-dense.json) requires offline operation.
4. Keep the recipe settings or enable **Custom targets**. Choose **Smallest file** or **Best quality within budget**. The latter requires a positive file limit. File size uses decimal GB, VRAM uses GiB and zero removes the respective limit. Enter `2` for a strict 2% PPL limit. Other controls cover time, context, KV policy, RTN or GPTQ, device, rotation trials, seed and centroid refitting. Packed KV requires a compatible attention path. Studio saves custom recipe snapshots under `runs/studio-recipes/` and preserves the original.
5. Select tiers and **Rounds per tier**, then click **Start study**. The initial selection is RQ3, RQ4 and RQ5 with three rounds each. RQ1 is experimental. A tier sets the initial width for eligible projections. The optimiser can mix other widths, and total bytes include protected weights and metadata. A round can compare several allocations. The time budget spans the study.

The built-in policy uses development measurements to propose each next trial. It works without a provider account. **Assign to agent** lets an installed Claude Code, Codex or Antigravity adapter request one configured study and review development metrics. See [agent setup and permissions](agents.md). The separate [Colab MCP server](colab_mcp.md) exposes a restricted development workflow to external MCP clients.

### Confirm on fresh text

Leave **Confirm finalists on fresh holdouts** off while tuning. To confirm, enable it before starting a study and set **Fresh batches** to a directory with one unused batch per requested tier. Use `test` and `long_test` splits. [Prepare fresh batches](studies.md#confirm-finalists-on-fresh-text) and reuse the same SQLite ledger across local and Colab studies. Keep the ledger when changing output directories. An interrupted confirmation can consume a batch.

The optimiser freezes all finalists before it scores any confirmation batch. It keeps confirmation scores out of proposal generation. For example, a 2.65 GB limit with a 2% PPL target describes the requested search. Only a qualifying confirmation report establishes that a model met those limits on the specified data.

## Run on Colab

First authenticate from a terminal on the same machine and account as Studio. The [controller](../rotquant/colab.py) invokes this pinned CLI through `uvx`. Complete the Google sign-in if prompted.

```bash
uvx --from google-colab-cli==0.8.1 colab --auth=oauth2 sessions
```

Under **Optimise → Google Colab**, enter the exact name of an existing GPU session or choose **New GPU** and an accelerator. Both inspection and compression require a CUDA runtime. **Request GPU and inspect** and **Request GPU and start** can consume compute units. Availability depends on the account. Agent assignments require an existing session.

- For a public model, leave the pinned recipe in place or supply a Hub ID such as `owner/model`. Changing the model drops the original revision pin. For local files, explicitly enable **Upload local model to Colab**. Inspection sends the local config and optional index. A study also sends selected tokenizer files and safetensors.
- Colab receives the RotQuant sources, rewritten recipe and selected data under a fresh `/content/rq-<id>/`. Supply fresh data explicitly for confirmation. The local ledger stays on the controller. **Use only cached Hub files on Colab** applies to Hub access on the worker. The worker still needs its Python dependencies.
- Select **Download checkpoints** before submission to include retained weights in the returned archive. The default retrieves reports and logs. Development weights are temporary. A passing confirmation can retain an export. Reconnecting cannot add weights omitted at submission.

Keep Studio open until **Copy receipt path** appears. **Detach** stops local monitoring and leaves Colab running. Use **History → Reconnect** or **Optimise → Google Colab → Reconnect** with the original `receipt.json`. Keep that file at its original path. Before using new development documents or scoring a confirmation, the worker waits up to one hour for the local controller to register fingerprints. Reconnect promptly if detached. An expired or reset runtime can lose uncollected results.

Archives above 16 MiB travel in checked parts. Collection verifies the full archive and records the file inventory in `collected.json`. For the built-in recipes, the local directory is `runs/rq-<id>/output/` with `result.json`, `run.log` and `results/`. The controller releases a runtime it requested after collection. It leaves a supplied session running. History keeps interrupted verification and runtime release available for reconnection.

An explicit ledger takes precedence over the recipe's `holdout_ledger`. Otherwise the SDK uses `holdouts.sqlite3` in the recipe cache directory (default `~/.cache/rotquant`). Changing only the results directory keeps this ledger. To continue studies from an older job, use the exact ledger path recorded in its receipt.

### Colab storage and recovery

In **Optimise → Google Colab**, select an existing session. **Check storage** shows the runtime disk, GPU memory and capacity reported by the selected mount. **Refresh every minute** updates the readings while this page is visible. These controls do not request a new GPU or grant access to files.

| Results archive | How to set it up |
| --- | --- |
| Runtime disk | Default. Collect before the runtime expires. |
| Google Drive | Choose **Mount Google Drive** on macOS. Complete Google's consent flow in Terminal and the browser, then **Check storage**. The destination is `/content/drive/MyDrive/rotquant`. |
| Custom mount | Enter a subfolder on an existing mount, for example `/mnt/data/rotquant` or `/content/drive/Shareddrives/Research/rotquant`. Mount the storage on that runtime first. |

Grant Drive access only on a trusted runtime. A folder with the right name on temporary disk does not count as a mount. A busy mount point needs inspection in Colab before retrying. Agents can use a destination you select. They cannot grant Drive access.

The equivalent terminal workflow uses the same controller as Studio. Only the first command requests consent. Skip it if Drive is already mounted.

```bash
uv run --no-sync python -m rotquant.colab storage --session my-session --mount-drive --interactive
volume=/content/drive/MyDrive/rotquant
uv run --no-sync python -m rotquant.colab storage --session my-session --volume "$volume"
uv run --no-sync python -m rotquant.colab run recipes/qwen35-4b.json \
  --session my-session --volume "$volume" --tiers RQ3,RQ4 --rounds 3 \
  --holdout-ledger runs/holdouts.sqlite3
```

The worker stages inputs and computes on the runtime disk. Model downloads and temporary tensors still need local space. Each run has its own `rq-<id>/` on the mount. A small `progress.json` carries a timestamp, state, free bytes and available trial counts and measurements. It updates at state changes and about every 30 seconds during compute. The worker copies `output.zip`, checks its length and SHA-256, then writes a signed `status.json` last. The ZIP includes reports and logs. **Download checkpoints** (`--weights`) also includes retained weights. If copying fails, collect the runtime copy before disconnecting.

Keep the original local job directory, including `receipt.json`, the private `.volume-key`, and the original shared holdout ledger at its recorded path. Never upload the key to the results volume. To recover a completed archive after a runtime expires, mount the same volume at the same path on a replacement runtime. Enter that session's name in Studio, select **Restore archive** and choose the original receipt. The terminal equivalent is

```bash
receipt="runs/rq-REPLACE_WITH_JOB_ID/receipt.json"
uv run --no-sync python -m rotquant.colab status "$receipt" --restore-session replacement
uv run --no-sync python -m rotquant.colab resume "$receipt" --restore-session replacement
```

Recovery verifies the signed job identity and downloaded bytes. It will restore a missing output directory and refuse changes to existing files. A heartbeat alone shows an unverified snapshot, marked stale after two minutes. To continue a running study or approve outstanding document reservations, **Reconnect** to the original runtime. A replacement runtime can retrieve a finished archive only. It cannot restart interrupted GPU work.

### Reuse model files across Colab sessions

For repeated studies of the same dense model, put a complete Hugging Face safetensors folder under `models/` in the selected volume once. For example, `/content/drive/MyDrive/rotquant/models/dense-1/` should contain `config.json`, the tokenizer and either `model.safetensors` or the index and all its shards. Use regular files, including in place of any Hub cache links.

Choose **Use mounted model** and enter `dense-1` as the model folder. **Inspect model** reads only the config and optional shard index. For a study, choose a development file explicitly. The worker checks available disk, copies the selected files to runtime storage and verifies their hashes before loading. The study uses the staged copy offline. The worker still needs its Python dependencies. No model files travel from your Mac and the runtime leaves the source directory unchanged.

```bash
uv run --no-sync python -m rotquant.colab run recipes/local-dense.json \
  --session my-session --volume /content/drive/MyDrive/rotquant \
  --volume-model dense-1 --data ./development.jsonl --tiers RQ1,RQ4 --rounds 2
```

The local `output/results/staged-model.json` records the actual file sizes and hashes. Compare that inventory when reusing a name across experiments. The name alone does not pin a revision. For the published Qwen4 hybrid packages use **Serve** and the [dedicated evaluation](qwen4_fidelity.md).

### CLI and Python API

Replace `my-session` with an existing GPU session. This example submits one development study. Omit `--detach` to monitor and collect in the same command.

```bash
uv run --no-sync python -m rotquant.colab run recipes/qwen35-4b.json \
  --session my-session --tiers RQ3,RQ4 --rounds 3 --detach \
  --holdout-ledger runs/holdouts.sqlite3
```

Use the receipt path printed by the launch command. `status` checks the job. `resume` waits and collects it. Add `--once` to `resume` for a single check that collects a finished run.

```bash
receipt="runs/rq-REPLACE_WITH_JOB_ID/receipt.json"
uv run --no-sync python -m rotquant.colab status "$receipt"
uv run --no-sync python -m rotquant.colab resume "$receipt"
```

At submission, `--new-gpu T4` replaces `--session` for a new runtime. Use `--plan-only` for inspection. For a confirmation run, supply `--data path/to/development.jsonl --confirm --holdout-data path/to/fresh-batches --weights` alongside the shared ledger. `--weights` on resume only checks the original archive choice.

The same operations are available in Python. This example performs a separate metadata inspection.

```python
from rotquant import colab

job = colab.submit("recipes/qwen35-4b.json", session="my-session", plan_only=True)
print(colab.status(job["receipt"])["state"])
report = colab.resume(job["receipt"])
print(report["colab"]["directory"])
```

`colab.run(recipe, **options)` combines submission and monitoring. Use `tiers=["RQ3", "RQ4"]`, `rounds=3` and the same inputs as the CLI for a study.

## Read results

- **Results** shows the current plan or study. Hover over chart points to inspect a measured export and its selection PPL change. The frontier highlights size and quality trade-offs. It can include trials above the requested quality limit. Check each confirmation's `qualified` field and the [evidence requirements](studies.md#read-the-evidence) before claiming a result. `development_only` leaves fresh quality unverified.
- **History** searches saved reports and receipts under `runs/` and the chosen results directory. Filter by local, Colab, pending or issues. Pending reflects the saved receipt. Reconnect to check the worker. Use **Results → Open report** for a saved `study.json` outside the index.
- **Activity** shows the current session's logs and separate job, server and chat controls. Use **Copy log** for diagnostics. Preserve the run directories for durable evidence.

## Serve and chat

On Apple Silicon, choose the **12 GB** (11.994 GB) or **15 GB** (14.998 GB) published release in **Serve**. The default context is 8,192 tokens. **Auto fit** uses recent available RAM and the reserve set in **System**. The [memory estimate](hardware.md) covers the model, KV, recurrent state and workspace. The prompt, history, reasoning and answer share the selected context.

Click **Start server**. The first start may download the package and build the Metal runtime. Studio checks server health and the expected model ID. **Copy URL** copies the local OpenAI-compatible base URL, including `/v1`. The port starts at 8125 and can change. Use that URL in the [API examples](qwen4_quickstart.md#use-the-local-api). Stop the server before switching releases or resizing context.

**Run settings** includes Balanced, Precise and Creative presets, sampling parameters, penalties, seed, maximum output, system prompt and stop sequences. Low reasoning uses a 512-token budget. **Save settings** stores the numeric sampling settings and toggles per release in `~/Library/Application Support/RotQuant/Studio/chat-<release>.json` on macOS. Chat text, system prompts and stop sequences stay in memory. Use **Retry** to replace the latest answer. Per-turn usage and speed appear when reported by the server.

Expand the timing line under a reply to see prompt tokens, KV cache reuse, prefill speed and the finish reason when available. Studio measures elapsed time from launching the local request. **First model output** includes streamed reasoning. **First visible answer** measures the wait until answer text arrives. The server's decode rate covers generation. Cache reuse counts tokens and does not indicate KV compression. Retrying a turn replaces its measurements and preserves earlier turns.

**System** displays local CPU, GPU, memory and disk readings. Adjust the reserve or pause live updates there. **Appearance** previews icons and accent colours for the current workspace. Changing a preview leaves the packaged app icon unchanged.

### Reuse a local release

In **System → Local Qwen4 files**, select one or both published model directories and the trusted patched `llama-server` executable. Choose the original files, avoiding symlinks. **Save paths** checks the layout and stores the selection in `~/Library/Application Support/RotQuant/Studio/machine.json`. Save or discard edits before starting the server. Leave a model directory blank for the standard launcher.

For a terminal launch, these environment variables supply defaults. Existing saved paths take precedence. Choose **Use environment** then **Save paths** to adopt the environment values.

```bash
export ROTQUANT_12GB_MODEL="/absolute/path/to/12gb-package"
export ROTQUANT_15GB_MODEL="/absolute/path/to/15gb-package"
export ROTQUANT_LLAMA_SERVER="/absolute/path/to/patched/llama-server"
cargo run --release --locked --manifest-path app/Cargo.toml
```

Each directory must contain the [complete published package](qwen4_quickstart.md#start-a-chat), including `backbone.gguf`, both manifests and all 128 n-gram shards. When you start the server, Studio verifies the pinned release digest and runtime compatibility. Opening a dense study report leaves these two serving choices unchanged.
