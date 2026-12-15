# Connect an MCP client to a Colab study

This optional local server uses the [official MCP Python SDK](https://py.sdk.modelcontextprotocol.io/servers/)
over stdio. It delegates work to `rotquant.colab` in the same checkout. You choose an
existing authenticated Colab session and a dedicated input directory when
starting the server. A client can submit work to that session, which can consume
compute. It cannot create, stop or switch sessions.

## Start the server

Run these commands from the checkout, replacing `my-session` with the exact
existing session name. Create a private directory containing only public,
reviewed development inputs. Use its physical path without symlinks.

```bash
uv sync --locked --extra eval
inputs=$(mktemp -d "$HOME/colab-inputs.XXXXXXXX")
cat > "$inputs/dense.json" <<'JSON'
{
  "format": "rotquant-recipe-v1",
  "model": "unsloth/Qwen3.5-4B",
  "revision": "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636",
  "settings": {"max_ppl_increase": 0.02, "compute_budget": 1800}
}
JSON
uv run --no-sync --with 'mcp>=2.3,<3' python -m rotquant.colab_mcp \
  --root "$inputs" --session my-session
```

For an MCP host, use `uv` as the command and set its working directory to
this checkout. Supply the arguments after `uv` as separate strings, replacing
the shell variable with the same absolute directory each time. The last
command waits for an MCP client. It installs no permanent project dependency.

## Optional storage on an existing mount

By default, the worker uses temporary Colab storage and the controller collects
results on the host. To also archive reports on a volume, mount it in the same
session before starting the server. For Google Drive, run the following in an
interactive terminal and complete Google's consent prompt.

```bash
uv run --no-sync python -m rotquant.colab storage --session my-session \
  --mount-drive --interactive
```

Choose a dedicated folder. The example uses MyDrive. For an existing shared
drive or another mounted filesystem, substitute a folder such as
`/content/drive/Shareddrives/Team/rotquant` or `/mnt/data/rotquant`.

```bash
volume=/content/drive/MyDrive/rotquant
uv run --no-sync python -m rotquant.colab storage --session my-session --volume "$volume"
uv run --no-sync --with 'mcp>=2.3,<3' python -m rotquant.colab_mcp \
  --root "$inputs" --session my-session --volume "$volume"
```

Check that the first command reports `"mounted": true`. Each submission checks
the mount again before upload. The worker computes on local runtime disk and
writes progress and a results archive to a new job folder on the volume. The
server pins the volume at startup. Clients cannot choose another path, mount
Drive, grant consent or restore through another session.

### Use a model already on the volume

To use an existing safetensors snapshot in `$volume/models/Qwen3.5-4B/`,
start the server with both options. Only the operator can select this source.

```bash
uv run --no-sync --with 'mcp>=2.3,<3' python -m rotquant.colab_mcp \
  --root "$inputs" --session my-session --volume "$volume" --volume-model Qwen3.5-4B
```

Use one folder name of up to 96 ASCII letters, digits, dots, underscores and
hyphens, starting with a letter or digit. The worker stages the model on the
runtime disk. The host sends the recipe and selected development data without
uploading weights. The model loads offline. The recipe still requires a valid
Hub ID and any supplied revision must pass validation. The staged files take
precedence and the Hub revision is omitted from the working copy.

For a metadata plan, call `colab_start` with
`{"recipe":"dense.json","plan_only":true}`. For a study, supply an explicit
development file such as `{"recipe":"dense.json","data":"development.jsonl"}`.
Clients cannot override the selected model. Restart with the same volume and
model name to reconnect to jobs created under this configuration.

## Tools

| Tool | Example arguments | Effect |
| --- | --- | --- |
| `colab_storage` | `{}` | Read capacity for the configured session without starting work |
| `colab_start` | `{"recipe":"dense.json","plan_only":true}` | Submit a metadata plan and return a job ID |
| `colab_start` | `{"recipe":"dense.json","tiers":["RQ1","RQ4"],"rounds":3}` | Start a detached development study |
| `colab_status` | `{"job_id":"rq-0123456789abcdef"}` | Check remote state without downloading the report |
| `colab_resume` | Same job ID | Poll once and recover completed results locally |
| `colab_collect` | Same job ID | Also return available numeric trial measurements |

`colab_storage` returns the session, recognised GPU name and `mounted` flag.
`local_free_bytes` and `local_total_bytes` describe runtime disk. The
`gpu_` pair describes VRAM. `free_bytes` and `total_bytes` describe the
selected volume. Unavailable measurements are `null`. With no volume selected,
`mounted` is false. The response omits paths, log output and mount details.

Use the returned job ID. Poll until completion and call `colab_collect` to
retrieve results. A pending job continues in Colab. The default tier is RQ4,
with three rounds. The bounds and interpretation of [study tiers](studies.md)
apply here. `increase` is the fractional selection perplexity change and
`bytes` counts a measured export. These development results cannot qualify
a release. The local result directory is relative to the configured root.

## Input and access limits

* Use plain filenames directly under the input directory. The recipe must
  be a dense JSON object up to 64 KiB containing only `format`, `model`, `revision`
  and `settings`. Revision is optional and must be a full Hub commit SHA when
  supplied. Without a pinned volume model, an optional `model` argument can replace the public Hub ID.
  Choosing a different model drops the original revision pin.
* Hub studies can omit `data` for the worker's default WikiText data. For custom development
  text, pass a JSONL filename up to 16 MiB, for example
  `"data":"development.jsonl"`. Include both `calibration` and `selection`
  splits. Only the text and split are staged. No local weights, extra recipe
  paths, holdouts, client-supplied commands or credential arguments are accepted.
  Review the text before sharing it. Pattern checks cannot identify every secret.
* Keep the private `.rotquant-colab` subdirectory intact for restarts, including
  the local `.volume-key` for each archived job. Only jobs issued through this
  root with a matching receipt digest, session, volume and model selection are
  accepted. Raw logs and backend errors stay out of tool responses.
  Use the local CLI to investigate a failed submission before starting another.

Keep polling `colab_status` after starting a job. During `reserving`, even a
development-only worker pauses until the controller records the next batch of
document fingerprints. A status poll handles that registration. During
`syncing`, the worker is writing the archive. If `volume_synced` is false,
collect the local report while the original runtime is still available.
The restricted MCP server keeps its ledger inside `.rotquant-colab/holdouts.sqlite3`.
Use this same ledger for later independent confirmation on the host.

## Offline checks

```bash
uv sync --locked --extra eval --extra dev
uv run --no-sync --with 'mcp>=2.3,<3' python -m pytest -q tests/test_colab_mcp.py
```

The tests exercise the SDK stdio handshake, argument validation, job scoping
and result projection with simulated Colab responses. No GPU session is needed.
