# Choosing a Qwen4 context on Apple Silicon

In **Serve**, start at **8,192 tokens** or choose **Auto fit** before starting the server. Auto fit selects the largest context from 1,024 to 131,072 tokens in 256-token steps that leaves the RAM reserve set in **System**. It uses the selected [published checkpoint](qwen4_quickstart.md#start-a-chat). The prompt, chat history, reasoning and answer share that context.

The [launcher](../scripts/qwen4_chat.py) accepts the same range with `--ctx-size`. The GGUF advertises 1,048,576 tokens and the [server caps a slot at the training context](https://github.com/ggml-org/llama.cpp/blob/17252c769a63c1cb650ce98ae309cf4de0da7778/tools/server/server-context.cpp#L3999-L4008). Long-context quality and throughput remain unmeasured here.

## Estimated memory for one Metal slot

| Context | KV including index | 12 GB release | 15 GB release |
| ---: | ---: | ---: | ---: |
| 2,048 | 40 MiB | 11.77 GiB | 14.57 GiB |
| 8,192 | 220 MiB | 11.95 GiB | 14.74 GiB |
| 32,768 | 880 MiB | 12.59 GiB | 15.39 GiB |
| 65,536 | 1,760 MiB | 13.45 GiB | 16.25 GiB |
| 131,072 | 3,520 MiB | 15.17 GiB | 17.97 GiB |

The [estimator](../app/src/hardware.rs) adds the full package, KV allocation, recurrent state and a **512 MiB workspace allowance**. Auto fit also leaves **2 GiB** by default for other activity. Before launch, the spare or short figure includes that reserve. While the server runs, the display uses current system availability directly. Stop the server to resize its context.

These are planning estimates. Graph buffers can grow with context. The [upstream defaults](https://github.com/ggml-org/llama.cpp/blob/17252c769a63c1cb650ce98ae309cf4de0da7778/common/common.h#L627-L632) permit up to 32 context checkpoints per slot and an 8,192 MiB prompt cache. Their use varies with chat history. Raise the reserve for long conversations or competing workloads.

## How the estimate is calculated

- Count the [12 GB](qwen4_blind.md) or [15 GB](qwen4_14998_report.md) package once, respectively 11,994,454,509 and 14,998,010,288 bytes. Each includes the GGUF, manifests and 128 [CPU-mapped n-gram shards](../native/qwen4_llama.h#L42-L58). The [CPU and Metal mappings](https://github.com/ggml-org/llama.cpp/blob/17252c769a63c1cb650ce98ae309cf4de0da7778/src/llama-model.cpp#L1718-L1733) can overlap in unified memory. Actual resident pages depend on access.
- [Round context up to 256 cells](https://github.com/ggml-org/llama.cpp/blob/17252c769a63c1cb650ce98ae309cf4de0da7778/src/llama-context.cpp#L288-L296). Ten attention layers with two FP16 KV heads allocate `10 × 2 × (256 + 256) × 2 = 20,480` bytes per cell. Above 2,048 cells, the [Metal patch](../integrations/llama.cpp/rotquant-qwen4-hybrid-metal.patch#L8-L17) enables a [second cache](https://github.com/ggml-org/llama.cpp/blob/17252c769a63c1cb650ce98ae309cf4de0da7778/src/llama-memory-hybrid-idx.cpp#L45-L59) across the **entire** window. It allocates `10 × (128 + 256) × 2 = 7,680` additional bytes per cell.
- The [FP32 recurrent state](https://github.com/ggml-org/llama.cpp/blob/17252c769a63c1cb650ce98ae309cf4de0da7778/src/llama-hparams.cpp#L183-L250) uses `30 × 128 × 4096` state elements, `30 × 3 × (4096 + 2 × 16 × 128)` convolution elements and `3 × 3 × 4 × 2048` n-gram history elements. This totals 66,158,592 bytes per sequence.

Existing M5 Max logs at batch and microbatch 128 recorded the following allocations in MiB. The earlier indexed run provides a direct check of the auxiliary allocation. The patched short-context path skips it.

| Run | Context | Main KV | Index KV | State | Metal compute | CPU compute | CPU output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 GB confidence score | 512 | 10 | 0 | 63.09 | 486.00 | 3.14 | 0.95 |
| 15 GB earlier indexed score | 512 | 10 | 3.75 | 63.09 | 126.25 | 3.21 | 0.95 |
| 15 GB Low chat cache check | 2,048 | 40 | 0 | 63.09 | 122.25 | 3.51 | 0.95 |

## Live readings

[System counters](../app/src/telemetry.rs) refresh on a worker about every three seconds. Pause **Live updates** to use **Refresh** manually. A missing counter stays unavailable. The first CPU percentage requires two samples. Auto fit waits for a RAM sample less than nine seconds old.

Available RAM estimates free pages plus reclaimable inactive file-backed pages. Metal allocation limits can reduce usable memory. Disk space reflects the project volume. The [installation and download budget](qwen4_quickstart.md#before-you-start) is separate, and your model cache can live on another volume.
