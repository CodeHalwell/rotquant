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

## Files and setup

- Keep `model.json` and `model.rqmx` from the [11 GB text checkpoint](glimmer_budget_2026_12_20.md)
  together. The weights are 10,999,463,664 bytes with SHA-256
  `e0326435f1c90763ef631a7399e8423c12179c9bf1b9a5614d0c9c14ef17db71`.
  They stay local. Studio neither downloads nor copies them.
- For a custom location use **System → Local models → Glimmer 11 GB → Save paths**
  or set `ROTQUANT_GLIMMER_MODEL` to the folder before launch.
  With no override, the server checks `models/glimmer-11gb` and then searches
  `runs/glimmer-*/model` for a matching receipt and weight file.
  On the development Mac it finds `runs/glimmer-budget-cabggbRJ/model`.
- Keep `final.json`, `final.npz`, `fallback.json` and `final.profile.json` together
  in [the draft directory](../research/results/glimmer_hidden_2026_12_20/).
  The reader also verifies the [Glimmer index](../research/results/glimmer_2026_12_19/glimmer15.json).
- Allow about **15.2 GiB of unified memory** plus room for other apps.
  Metal expands the compressed projections into 14.10 GB of buffers. The
  estimate includes up to 53.63 MiB of KV and a 2 GiB workspace allowance.
  Keep at least 6 GiB free on both the checkout and model volumes.

For a new checkout use Xcode command-line tools, Git, Rust, uv and Homebrew
on Apple silicon. Run from the repo root. Homebrew supplies
`/opt/homebrew/bin/llama-tokenize`. For GGUF metadata validation use the
same pinned source as the [Qwen4 build](../scripts/build_rotquant_llama_cpp.sh).
Skip the Git steps if that checkout is already present.

```bash
brew install llama.cpp
uv sync --locked --extra eval
if [ ! -e third_party/llama.cpp ]; then
  git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
  git -C third_party/llama.cpp checkout --detach 17252c769a63c1cb650ce98ae309cf4de0da7778
fi
app/package-macos.sh
open app/dist/RotQuant.app
```

The Mac bundle points to this checkout and its `.venv`. Keep them in place.
Rebuild the bundle if you move the checkout. Glimmer does not need a running
llama-server or a Qwen4 checkpoint.

## Local API

To serve outside Studio, run the following in a terminal. Omit `--model`
to use auto-detection. Stop with Ctrl-C. To reuse a loaded Studio model,
skip this command and use **Copy API URL** in the example client instead.

```bash
.venv/bin/python -Bu -m scripts.glimmer_server --port 18943 \
  --model runs/glimmer-budget-cabggbRJ/model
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

The opt-in Studio test loads the real checkpoint, sends both turns, checks
the visible replies and separate thinking events, unloads and switches back
to Qwen4. Run the first command for HTTP tests without weights.

```bash
.venv/bin/python -B -m pytest -q tests/test_glimmer_server.py
cargo test --manifest-path app/Cargo.toml --locked glimmer_studio_chat -- --ignored --nocapture
```
