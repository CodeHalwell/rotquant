# Connecting RotQuant to Unsloth Studio

**Use Studio as an optional chat client. Keep compression, evaluation and release selection in RotQuant.** At [Unsloth commit `b966009eb6ee`](https://github.com/unslothai/unsloth/tree/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio), the [React frontend][stack] depends on Studio’s own backend. Its components cannot run directly inside the [native Rust app](../app/Cargo.toml). A Studio fork makes sense if maintaining the entire web UI and backend is a product goal.

We reviewed the pinned source and toured the installed **Unsloth.app** on macOS, including Chat, Settings, Hub, Train, History, Recipes and API deployment. The walkthrough covered the interface. A live chat from Unsloth to the RotQuant backend still needs testing. For the independent desktop client, see [RotQuant Studio](studio.md).

## Try the existing chat protocol

On Apple Silicon, run the [local launcher](qwen4_quickstart.md#use-the-local-api) on the same machine as the Studio **backend**. Its [provider policy][address] must allow loopback.

```bash
./run.sh --model 12gb --api-only
```

In another terminal, verify the server directly.

```bash
curl -fsS http://127.0.0.1:8125/health
curl -fsS http://127.0.0.1:8125/v1/models
curl -fsSN http://127.0.0.1:8125/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"rotquant-qwen4-12gb","messages":[{"role":"user","content":"What causes a rainbow?"}],"stream":true,"max_tokens":1024}'
```

Add a [Custom OpenAI-compatible connection][provider] in Studio. Choose Chat Completions, enter `http://127.0.0.1:8125/v1` and select the returned model ID. The [streaming client][stream] appends `/chat/completions`. Studio’s [connection test][probe] can succeed after listing models alone. Verify streamed text, reasoning display, cancellation and a second turn in Studio. Stop the launcher before switching to `15gb` and refresh the ID to `rotquant-qwen4-15gb`.

Keep Studio’s own backend in place. Its [chat client][chat] also uses `/api/inference` and the [route table][routes] separates provider settings, model lifecycle and training from OpenAI’s `/v1`.

## How the interfaces map to RotQuant

| Surface | Studio dependency | RotQuant integration |
| --- | --- | --- |
| Model picker | [ModelOption][picker] exposes size, quantisation and loaded state. Studio [lists models][list] and [loads them][load] through private APIs. | Show measured bytes and precision from the [catalogue](catalogue/manifest.json). Resolve launchable entries by manifest digest against [pinned releases](../scripts/qwen4_chat.py#L32-L44). Mark loaded only after health and model ID match. |
| Compression | [Export][exp] queues an export operation with its own cancellation ID. | Use [`run_recipe`](../rotquant/sdk.py#L152-L174) for planning and single runs. Use [`run_study`](../rotquant/study.py#L184-L208) for tier and round limits. Show the [agent’s selection evidence](../rotquant/study.py#L326-L334) separately from fresh confirmation. |
| Job monitor | [Hardware telemetry][monitor] is separate from the [job-scoped training stream][training] and [event IDs][events]. | Capture SDK `progress` messages by run directory. Reopen `summary.json` or `study.json` after reconnect. Display trial count, budget, size, perplexity change and final status. A completed process alone cannot qualify a model. |
| Catalogue | [Library entries][library] describe uploaded or generated files. | Use [`model_catalogue.generate`](../scripts/model_catalogue.py#L764) and its [evidence labels](model_catalogue.md#reading-the-evidence). Link each card to its receipt. Compare only trials on the same selection data. Keep missing scores empty. |

**Protect serving.** The [Qwen4 packages](qwen4_quickstart.md#start-a-chat) require a patched runtime and 128 n-gram shards. RotQuant Studio's [server launcher](../app/src/engine.rs) accepts the two published release IDs. Its [standard setup](../scripts/qwen4_chat.py#L223-L234) and [local package overrides](studio.md#reuse-a-local-release) preserve the pinned digest, [artifact verification](../scripts/qwen4_hybrid.py#L152-L187), [runtime checks and loopback binding](../scripts/qwen4_hybrid.py#L292-L311). Opening an experiment report does not make its checkpoint selectable for serving.

## Clef needs a separate decision service

Studio supports a [System One connection][system]. RotQuant currently has an [offline evaluator](../rotquant/special_eval.py#L42-L83). A future adapter needs two operations.

- [Discovery][decision] uses `GET /v1/models?output_modalities=decisions`. Each `data[]` entry needs an ID and `decisions` in `architecture.output_modalities`.
- `POST /v1/systemone` accepts state and named questions. Studio’s [probe][noul] requires a numeric `noul` answer. Validate that mapping against Clef first. Preserve option IDs for choice probabilities and return [typed answers and usage][schema]. Reject unsupported media and multiple questions until tested. Compare against the same [offline examples](special_models.md) before enabling the service.

## Licence boundary

Unsloth [distinguishes its Apache-2.0 core from Studio’s AGPL UI][license]. The [picker source][picker] specifies `AGPL-3.0-only`. Keep [RotQuant’s MIT code](../LICENSE) independent and connect via HTTP. If copying or modifying Studio, review [distribution terms][dist] and retain notices. [AGPL §13][network] requires a modified networked version to prominently offer remote users its corresponding source at no charge.

[stack]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/package.json#L10-L55
[provider]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/backend/core/inference/providers.py#L465-L483
[address]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/backend/core/inference/providers.py#L1107-L1118
[stream]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/backend/core/inference/external_provider.py#L2236-L2248
[probe]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/backend/routes/providers.py#L941-L965
[routes]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/backend/main.py#L2373-L2406
[chat]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/chat/api/chat-api.ts#L2439-L2456
[picker]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/model-picker/components/model-selector/types.ts#L1-L19
[list]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/chat/api/chat-api.ts#L393-L417
[load]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/chat/api/chat-api.ts#L496-L514
[training]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/training/api/train-api.ts#L378-L403
[events]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/training/lib/training-sse-stream.ts#L7-L24
[monitor]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/monitor/monitor-page.tsx#L482-L500
[exp]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/export/api/export-api.ts#L329-L350
[library]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/library/api.ts#L12-L22
[system]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/backend/core/inference/providers.py#L609-L614
[decision]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/backend/core/inference/external_provider.py#L7683-L7723
[noul]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/backend/routes/providers.py#L1178-L1191
[schema]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/frontend/src/features/settings/lib/decision-request.ts#L16-L51
[license]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/README.md#L427-L428
[dist]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/LICENSE.AGPL-3.0#L196-L243
[network]: https://github.com/unslothai/unsloth/blob/b966009eb6ee3aa7c3ed40105299204051d5ef75/studio/LICENSE.AGPL-3.0#L540-L550
