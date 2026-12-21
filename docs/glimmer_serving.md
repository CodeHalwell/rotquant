# Serve Muse Glimmer 1.5 on Apple silicon

In **RotQuant Studio → Models → Chat models**, choose **Open chat** on
**Glimmer 1.5 · 11 GB**. Send a message to load the model and queue the
first turn, or click **Load model**. Once **Local** appears, **Copy API URL**
gives you the live base URL including `/v1`. Studio chooses a free loopback
port. **Unload** stops its server and frees the model memory.

The [Rust launcher](../app/src/glimmer.rs) starts the same
[local server](../scripts/glimmer_server.py) as the command below. It
uses the native Metal decoder, the [final-layer draft](glimmer_hidden_2026_12_20.md)
and rotated 8-bit keys and values. The full model verifies draft tokens
before clients see them. **Thinking** and the visible answer stream separately.

## First load

Leave **System → Local models → Glimmer 11 GB** blank for automatic setup.
Studio downloads [the public release](https://huggingface.co/HallD/Muse-Glimmer-1.5-30B-RotQuant-11GB/tree/c1b28555175f9bc5b3d0e1f3fb1d9573cd10880b)
without a Hugging Face login. The chat header shows progress while Studio
prepares Python, downloads and verifies the two files, builds the tokenizer
and loads Metal. **Cancel** stops setup. Retry with **Load model** or send
your prompt again. Completed, verified files are reused. Open **Logs** to
diagnose a failed download or build.

- Allow about **20 GiB free on disk** for setup and **15.2 GiB of unified
  memory** plus room for other apps. The server needs 6 GiB free on both
  the checkout and model volumes. Metal expands the projections into 14.10 GB
  of buffers, with up to 53.63 MiB of KV and a 2 GiB workspace allowance.
- Studio uses the same locked Python environment and setup lock as Qwen4
  under `~/Library/Caches/RotQuant` (override with `ROTQUANT_HOME`).
  `models/glimmer-11gb/c1b28555175f9bc5b3d0e1f3fb1d9573cd10880b/`
  holds `model.json` and `model.rqmx`. Both files are checked by size and
  SHA-256. The 10,999,463,664-byte [text checkpoint](glimmer_budget_2026_12_20.md)
  has SHA-256 `e0326435f1c90763ef631a7399e8423c12179c9bf1b9a5614d0c9c14ef17db71`.
- The [launcher](../scripts/glimmer_setup.py) builds a standalone
  `llama-tokenize` and caches the matching GGUF reader from llama.cpp
  1.2.0 (`7b923e60af99239b876f33c192b736623ab573cf`) under `builds/`.
  This version supports Glimmer’s `inkling2` pre-tokenizer.
  It uses uv to supply CMake if needed. The [draft](../research/results/glimmer_hidden_2026_12_20/)
  and [index](../research/results/glimmer_2026_12_19/glimmer15.json) ship
  in the checkout. No separate llama.cpp install or checkout is required.
- To reuse your own model, select the folder containing both files in
  **System → Local models → Glimmer 11 GB → Save paths**. Studio validates
  this folder and leaves it untouched. Clear the field and save to switch
  back to the managed cache. To use `ROTQUANT_GLIMMER_MODEL` with saved
  settings, choose **Use environment → Save paths**.

If building Studio from source, use an Apple silicon Mac with Xcode command
line tools, Git, Rust and uv. Run from the repository root and keep the
checkout in place after packaging.

```bash
app/package-macos.sh
open app/dist/RotQuant.app
```

## Local API

To reuse a running Studio model, click **Copy API URL** and use that URL
as `base` in the example client below. To start the same automatic setup
outside Studio, run this command from the checkout. Add `--model /path/to/folder`
for an explicit local copy. Stop with Ctrl-C.

```bash
uv run --no-project --python 3.12 python -Bu -m scripts.glimmer_setup --port 18943
```

```bash
base=http://127.0.0.1:18943/v1
curl -fsS "$base/models"
curl -N -H 'Content-Type: application/json' "$base/chat/completions" \
  -d '{"model":"rotquant-glimmer-11gb","messages":[{"role":"user","content":"Which planet is the Red Planet? Answer in one word."}],"temperature":0,"max_tokens":1024,"stream":true}'
```

- The server accepts local JSON clients only. `GET /health` reports readiness.
  Use `stream: false` for a single JSON answer. Streaming sends server-sent
  events with `reasoning_content` and `content`, then usage, timings,
  RotQuant metadata and `[DONE]`.
- Send an optional system message followed by alternating user and assistant
  text, ending with the new user message. Pass only visible assistant text
  back in the history. Each request starts with a fresh KV cache.
- Greedy decoding uses Low reasoning. The **2,048-token** limit covers the
  template, history, thinking and answer. The server caps the requested
  output at the remaining space. If thinking fills the budget the answer can
  be empty. Start a new chat for an oversized prompt (HTTP 400).
- One generation runs at a time. Wait or stop the current stream on HTTP 429.
  Images, tool calls, sampler presets and repetition penalties are unsupported.

## Verification on M5 Max

The [two-turn API run](../research/results/glimmer_serve_2026_12_20/chat.json)
matched both visible answers and both generated token hashes from the
[serial KV8 run](../research/results/glimmer_draft_2026_12_20/conversation-serial.json).
The streamed first turn generated 936 tokens at 35.45 decode tokens/s. The
JSON follow-up generated 861 at 28.76. Decode rates exclude loading, prefill
and the first token. These two turns do not establish sustained 36 tokens/s.

The opt-in Studio test downloads the checkpoint if needed, sends both turns,
checks the visible replies and separate thinking events, unloads and switches
back to Qwen4. The template includes the date in the prompt. The test uses
20 December 2026 to reproduce the original input token hashes. Normal Studio
chats use the current date. The first command runs installer and HTTP tests
without weights in the development environment.

```bash
.venv/bin/python -B -m pytest -q tests/test_glimmer_setup.py tests/test_glimmer_server.py
cargo test --manifest-path app/Cargo.toml --locked glimmer_studio_chat -- --ignored --nocapture
```
