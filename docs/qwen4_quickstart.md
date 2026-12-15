# Run Qwen4-35B-A3B on an Apple Silicon Mac

Start with `12gb` for the smaller download. Both public checkpoints support
text chat through a local browser or an OpenAI-compatible client. The
launcher builds the RotQuant version of llama.cpp with Metal support.
You can skip Hugging Face login and you don't need a separate llama.cpp install.

## Before you start

- **Hardware.** Use an Apple Silicon Mac running a native arm64 terminal.
  The [Metal tests](qwen4_metal_60.md) used an M5 Max with 64 GiB of unified
  memory. Allow memory for macOS, the context and compute buffers in addition
  to the checkpoint. We haven't established a minimum RAM capacity.
- **Storage.** Budget about 30 GB free for one model or 45 GB for both,
  including room for downloads, dependencies and compilation. These are
  estimates. Check your available space with `df -h "$HOME"`.
- **Tools.** Install the Xcode command-line tools, Git, CMake and uv.
  Browser chat also uses Node.js and npm. We recommend Node.js 24.
  uv sets up Python 3.12 and the Hugging Face tools from the project lockfile.
- **Network.** The first launch fetches source, packages and model files.
  Inference runs locally.

If `xcode-select -p` reports missing tools, run `xcode-select --install`
and complete the installer before continuing. If you use Homebrew, you can
install the remaining tools in Terminal.

```bash
brew install cmake uv node@24
export PATH="$(brew --prefix node@24)/bin:$PATH"
```

For API-only use, `brew install cmake uv` is enough after the command-line
tools are installed. Use `--api-only` below to skip the browser build.

## Start a chat

```bash
git clone https://github.com/CodeHalwell/rotquant.git
cd rotquant
./run.sh --model 12gb
```

The first launch downloads the selected model, verifies its contents and
builds the server and browser UI. Keep the terminal open. When the server
is ready, visit [http://127.0.0.1:8125/](http://127.0.0.1:8125/) if the
browser didn't open automatically. Press **Ctrl+C** in the terminal to stop.

To switch models, stop the server and run `./run.sh --model 15gb` from the
same checkout. The models share a runtime, so you can keep both on disk.

| Model on Hugging Face | Download | API model ID | Evaluation |
| --- | ---: | --- | --- |
| [HallD/Qwen4-35B-A3B-RotQuant-12GB](https://huggingface.co/HallD/Qwen4-35B-A3B-RotQuant-12GB) | 11.994 GB | `rotquant-qwen4-12gb` | [512 C4 documents](qwen4_blind.md) |
| [HallD/Qwen4-35B-A3B-RotQuant-15GB](https://huggingface.co/HallD/Qwen4-35B-A3B-RotQuant-15GB) | 14.998 GB | `rotquant-qwen4-15gb` | [256 C4 documents](qwen4_14998_report.md) |

Each download contains a GGUF backbone, the compressed n-gram table in 128
shards and two manifests. The backbone alone cannot run in stock llama.cpp.
The [manual build guide](../integrations/llama.cpp/README.md#manual-build-and-model-pins)
lists the exact Hub revisions and manifest SHA-256 digests.

### Launcher options

| Command | Behaviour |
| --- | --- |
| `./run.sh` | Starts the 12 GB model and opens browser chat on port 8125. |
| `./run.sh --model 15gb --port 8126` | Starts the 15 GB model on a different local port. |
| `./run.sh --no-open` | Serves the browser UI and API without opening a browser tab. |
| `./run.sh --api-only` | Serves just the API and skips Node.js and the UI build. |

The default context holds **8,192 tokens** across the prompt, history,
reasoning and reply. [Low reasoning](qwen4_chat_low.md) allows up to 512
reasoning tokens per response. You can change the setting under **+ → Reasoning**
in the chat composer.

## Use the local API

Leave the launcher running. In a second terminal, check that the server is
ready and read the model ID from `data[0].id`.

```bash
curl -fsS http://127.0.0.1:8125/health
curl -fsS http://127.0.0.1:8125/v1/models
```

### curl

This example uses the 12 GB model. For the larger model, change the ID to
`rotquant-qwen4-15gb`. If you changed the port, use it in each URL.

```bash
curl -fsS http://127.0.0.1:8125/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "rotquant-qwen4-12gb",
    "messages": [{"role": "user", "content": "Explain a rainbow in two sentences."}],
    "max_tokens": 1024
  }'
```

Read the answer from `choices[0].message.content`.

### Python

This example runs the OpenAI Python client in an isolated uv environment.
The local server listens on loopback and requires no API key. The client
accepts `local` as a placeholder and discovers the active model.

```bash
uv run --no-project --python 3.12 --with openai python - <<'PY'
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8125/v1", api_key="local")
model = client.models.list().data[0].id
reply = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Explain a rainbow in two sentences."}],
    max_tokens=1024,
)
print(reply.choices[0].message.content)
PY
```

## Cache and troubleshooting

The default cache is `~/Library/Caches/RotQuant`. Checkpoints live under
`models/<size>/<revision>/model/` and builds under `builds/`. Each launch
verifies the model and reuses matching downloads and builds. Keep the entire
model directory intact. To use another disk, set `ROTQUANT_HOME` to a
writable directory before launching and use the same setting on later runs.

```bash
export ROTQUANT_HOME="/Volumes/Models/RotQuant"
./run.sh --model 12gb
```

| Symptom | What to check |
| --- | --- |
| `run.sh` missing | Run from the RotQuant root in a current clone of `main`. |
| Compiler or Metal error | Check that `uname -m` prints `arm64` and `xcrun --find clang++` finds the compiler. For `CMAKE_OBJCXX_COMPILE_OBJECT` errors, use the latest RotQuant checkout with the Apple build fix. |
| Node or npm missing | Check `node --version` and `npm --version` in the same terminal. If you installed `node@24` with Homebrew, repeat the PATH command above. Use `--api-only` to skip the UI. |
| Interrupted download | Restore connectivity and rerun the same command. Check free space on the cache disk. |
| Manifest, checksum or missing-shard error | Check that the GGUF, table and manifest belong to one revision. Try a fresh `ROTQUANT_HOME` to preserve the old files and download a clean copy. |
| Port already in use | Add `--port 8126` and open `http://127.0.0.1:8126/`. |
| No browser page | Check `/health` and the port. Restart without `--api-only` for browser chat. |
| Response cuts off during reasoning | Start a shorter chat or leave more output tokens. Reasoning consumes part of the completion allowance. |
