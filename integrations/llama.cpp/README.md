# Native RotQuant GGUF for llama.cpp

## Qwen4-35B-A3B hybrid chat on Apple Silicon

For browser chat, run `./run.sh --model 12gb` or `./run.sh --model 15gb`
from the repository root. The [Mac quick start](../../docs/qwen4_quickstart.md)
covers dependencies, the shared cache, API clients and troubleshooting.

The [12 GB](https://huggingface.co/HallD/Qwen4-35B-A3B-RotQuant-12GB) and
[15 GB](https://huggingface.co/HallD/Qwen4-35B-A3B-RotQuant-15GB) text packages
each require a GGUF backbone and 128 compressed n-gram shards. Keep the complete
`model/` directory together. Stock llama.cpp cannot run the backbone by itself.
The [builder](../../scripts/build_qwen4_server.py) extracts a fresh
archive of the pinned llama.cpp revision, verifies the v2 base, then applies
the Qwen4 graph, hybrid Metal, output calibration, chat and reasoning patches.
It copies the matching [native sources](../../native) into the build tree.
Local edits to a llama.cpp checkout do not enter that archive.

### Manual build and model pins

For a separate build outside the launcher's cache, run the following blocks
in order in the same terminal from the RotQuant root. Use an Apple Silicon
Mac with Xcode command-line tools, Git, CMake and uv. Set `SIZE=15gb` on
the first line to select the larger checkpoint. Each Hub revision pins the
weight upload and each SHA-256 pins its `model/manifest.json`. Both downloads
work without signing in.

```bash
SIZE=12gb
set -eu
case "$SIZE" in
  12gb)
    MODEL_REPO=HallD/Qwen4-35B-A3B-RotQuant-12GB
    MODEL_REVISION=f40d96e9c2a8daca9429a608e3a87654c276296f
    MANIFEST_SHA256=3118aaf96126ef05f11529389816c7961ca64ab23d9f2355928d82b0e4871c22
    ;;
  15gb)
    MODEL_REPO=HallD/Qwen4-35B-A3B-RotQuant-15GB
    MODEL_REVISION=265ae7b74e5f3314575d4e16c55b2c84f35355f6
    MANIFEST_SHA256=19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb
    ;;
  *) echo "Choose 12gb or 15gb" >&2; exit 2 ;;
esac
uv sync --locked --python 3.12 --extra eval
RUN=$(mktemp -d "$HOME/rotquant-qwen4.XXXXXXXX")
.venv/bin/hf download "$MODEL_REPO" --revision "$MODEL_REVISION" \
  --include 'model/*' --local-dir "$RUN/checkpoint"
MODEL_DIR="$RUN/checkpoint/model"
.venv/bin/python -m scripts.qwen4_hybrid verify \
  --model "$MODEL_DIR" --digest "$MANIFEST_SHA256"
```

Build the matching server. To reuse a llama.cpp checkout containing the pinned
revision, set `CHECKOUT` to its path and omit the two Git commands.

```bash
CHECKOUT="$RUN/upstream"
REV=17252c769a63c1cb650ce98ae309cf4de0da7778
git init -q "$CHECKOUT"
git -C "$CHECKOUT" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$REV"
.venv/bin/python -m scripts.build_qwen4_server \
  --checkout "$CHECKOUT" --metal-chat-low --output "$RUN/runtime"
SERVER="$RUN/runtime/build/bin/llama-server"
```

Start the API. The wrapper checks the complete file inventory, GGUF, table
binding and runtime support before listening on loopback.

```bash
.venv/bin/python -m scripts.qwen4_hybrid serve \
  --model "$MODEL_DIR" --digest "$MANIFEST_SHA256" --server "$SERVER" \
  --alias "rotquant-qwen4-$SIZE" --port 8125 --decode-threads 2 \
  --reasoning-budget 512 --ctx-size 8192
```

Use the [OpenAI-compatible API](../../docs/qwen4_quickstart.md#use-the-local-api)
at `http://127.0.0.1:8125/v1`. For browser chat, first run the initial code block
of the [Low reasoning UI build](../../docs/qwen4_chat_low.md#rebuild-from-pinned-source)
with Node.js and npm. Substitute `"$CHECKOUT"` for `third_party/llama.cpp` in the archive command.
Append `--chat-ui "$STAGE/tools/ui/dist"` to the server command and open
`http://127.0.0.1:8125/`. Only serve the compiled UI directory. The command
above matches the launcher's 8,192-token window and Low reasoning budget.

## Retained W5/scale8 models: use the new v2 integration

The retained W5 backbone + shared W6/W8 vocabulary uses
`rotquant-native-v2.patch`, **not** the historical v1 recipe below. Build with
`scripts/build_rq3_runtime.py` and use
`notebooks/qwen35_4b_native_gpu_validation_colab.ipynb` for the first CUDA checks.
See [native GPU validation](../../docs/native_gpu_validation.md) for exact commands,
validation boundaries, and the M5 tensor-API limitation. The v2 patch includes
the prior v1 changes and applies to the same clean pinned base; do not apply
both patches. The original `third_party/llama.cpp` checkout is left untouched.

The v1 throughput/cache observations below are historical: they do not validate
the retained W5/W6/W8 models or reinstate withdrawn KV quality claims.

## Historical v1 implementation

This integration preserves the deployed RotQuant representation instead of
dequantizing it and asking llama.cpp to quantize it again. Each quantized
projection is written as two GGUF tensors:

- `*.rqweight`: raw 4-bit Gaussian code indices and one fp16 scale per group
  of 128 values;
- `*.rqrotation`: the exact sign vector and learned 128-wide butterfly angles.

The included llama.cpp patch recognizes those tensors and evaluates them with
a native `ggml_custom` matrix operator. A stock llama.cpp build fails closed
because the ordinary `*.weight` matrices are intentionally absent.

## Current v1 scope

Native v1 supports the text trunk of Qwen3.5, the exact 4-bit Gaussian
codebook, group size 128, and FWHT or trained butterfly rotations with block
size 128. It does not yet export the vision tower or retained LoRA adapters.
The input checkpoint must therefore report `lora_rank: 0` for every packed
projection.

The joint-release extension also supports its exact frozen mixed K/V recipe:
Gaussian 2/3/4-bit codes, group size 64, one fp16 RMS scale per group, and
randomized FWHT-128 independently for keys and values. The eight
full-attention layers use the embedded maps and average 3.25 bits per value
including scale overhead. Persistent cache rows stay packed; each attention
layer is dequantized into transient fp16 graph storage before the existing
flash-attention operator. Cache shifting and non-flash V layouts fail closed.

The native operator has two implementations:

- a portable scalar CPU reference path; and
- an Apple Metal path that rotates each activation once, decodes packed
  Gaussian nibbles in place, and evaluates four output rows per threadgroup.

The packed weights and rotations remain on the GPU; no dense projection is
materialized. On an Apple M5 Max, the Qwen3.5-4B artifact measured about 23
prompt tokens/s for a 128-token prefill and 47 generated tokens/s for a short
greedy request through `llama-server`. Treat those numbers as a functional
baseline rather than a cross-machine promise.

## Build the pinned runtime

From the RotQuant repository root:

```bash
scripts/build_rotquant_llama_cpp.sh
```

This clones llama.cpp at commit
`17252c769a63c1cb650ce98ae309cf4de0da7778`, applies
`rotquant-native-v1.patch`, compiles the RotQuant metallib, and builds
`llama-cli`, `llama-server`, and `llama-bench`. On macOS Metal is enabled
automatically. Override the checkout/build locations with:

```bash
scripts/build_rotquant_llama_cpp.sh /path/to/llama.cpp /path/to/build
```

Set `ROTQUANT_LLAMA_METAL=OFF` for a CPU-only build.

## Export without double quantization

```bash
uv sync --extra eval
uv run python scripts/export_rotquant_gguf.py \
  HallD/qwen35-4b-rotquant-joint \
  qwen35-4b-rotquant-joint-kv3p25-native.gguf \
  --llama-cpp-dir third_party/llama.cpp
```

The exporter downloads a Hub checkpoint when given a model ID. For a local
artifact, pass its directory instead. It stores the tied text embedding once
and omits optional Qwen MTP weights that are not present in the checkpoint.
The joint checkpoint's deployment manifest supplies the frozen K/V map. For a
compatible checkpoint without embedded deployment metadata, pass
`--kv-cache-config configs/qwen35_4b_frozen_mixed_kv_3p25.json`.

For a release artifact, verify all native tensors against the source:

```bash
uv run python scripts/verify_rotquant_gguf.py \
  HallD/qwen35-4b-rotquant-joint \
  qwen35-4b-rotquant-joint-kv3p25-native.gguf \
  --llama-cpp-dir third_party/llama.cpp
```

This compares every code/scale byte and every float32 rotation value. It does
not compare merely reconstructed dense weights.

## Serve an OpenAI-compatible text API

On Apple Silicon, use the constrained wrapper. It selects one 4096-token slot
instead of llama.cpp's automatic four 262k-token slots, disables reasoning, and
caps default output at 64 tokens:

```bash
scripts/serve_rotquant_gguf.sh qwen35-4b-rotquant-joint-kv3p25-native.gguf 8085
```

Set `ROTQUANT_GPU_LAYERS=0` for the all-CPU reference path. First test the
kernel with llama.cpp's raw completion endpoint. This bypasses chat templates,
system prompts, and tool definitions:

```bash
curl -N http://127.0.0.1:8085/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","n_predict":4,"temperature":0,"stream":true}'
```

Once that works, call the OpenAI-compatible chat endpoint:

```bash
curl -N http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen35-4b-rotquant",
    "messages": [{"role": "user", "content": "Explain RotQuant briefly."}],
    "temperature": 0.2,
    "max_tokens": 16,
    "stream": true,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

This endpoint is text-only in v1. Do not pass images even though the source
Transformers checkpoint is multimodal.

### Browser UI latency

The llama.cpp web UI may attach a system message and tool definitions. A
one-word message can consequently become a prompt containing hundreds of
tokens, so the first response remains slower than the raw completion smoke
test. With the Metal kernel, a 329-token prompt should normally complete in
seconds rather than minutes. If the server reports less than one token/s,
confirm that `-ngl 99` is present and that startup logs compile/load both
`kernel_rotquant_rotate_f32` and `kernel_rotquant_mul_mv_f32`. Disable tools
and clear the system prompt when measuring raw model latency.

## Format notes

The GGUF contains `rotquant.format=rotquant-gguf`, `rotquant.version=1`, and
the exact format constants. A frozen-cache artifact additionally contains the
versioned `rotquant.kv_cache.*` contract, including 32-entry K/V bit maps.
llama.cpp may report a misleading model parameter
count or aggregate BPW because it sees opaque byte tensors rather than their
logical 4-bit matrix shapes. The on-disk file size is authoritative.
