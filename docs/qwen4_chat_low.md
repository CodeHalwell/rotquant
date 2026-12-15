# Low reasoning for the Qwen4 chat UI

The [Low reasoning patch](../integrations/llama.cpp/rotquant-qwen4-chat-low.patch) applies after the [browser tool defaults](qwen4_chat_ui.md). **Low** leaves reasoning enabled and gives the model up to 512 reasoning tokens, matching the Low setting used in the [chat evaluation](qwen4_14998_report.md). The answer still shares the total completion and context limits with reasoning. The UI leaves the Qwen4 prompt template unchanged.

Refresh the UI and open a new chat. Open **+ → Reasoning** in the composer. The menu shows **Low** on new and returning profiles without a saved choice. Picking a level on a blank chat changes the preference for future chats. Picking one inside a conversation changes just that chat. The desktop and mobile menus use the same preference. No stored conversation or browser setting is rewritten on load.

| Selection | Chat request |
|---|---|
| Default | Inherits the server budget. Existing chats show **Default (Low)** when the server advertises 512. |
| Off | Sets `enable_thinking` to false. |
| Low | Enables thinking with a 512-token budget. |
| Medium | Enables thinking with a 2,048-token budget. |
| High | Enables thinking with an 8,192-token budget. |
| Max | Sends an explicit `thinking_budget_tokens: -1` to remove the reasoning cap. |

Build the [matching server](qwen4_metal_60.md#reproduce-the-comparison) with `--metal-chat-low`. This build distinguishes an omitted budget from an explicit −1. Older servers can silently inherit the default for Max. Larger budgets remain subject to the server's context limit.

## Rebuild from pinned source

Run in the RotQuant root. Staging outside Documents avoids a directory scan that blocked esbuild on the test Mac. Use Node and npm with the project's lockfile.

```sh
set -eu
REV=17252c769a63c1cb650ce98ae309cf4de0da7778
STAGE=$(mktemp -d /private/tmp/rq4-ui-XXXXXXXX)
git -C third_party/llama.cpp archive "$REV" tools/ui | tar -x -C "$STAGE"
git -C "$STAGE" apply "$PWD/integrations/llama.cpp/rotquant-qwen4-chat-ui.patch"
git -C "$STAGE" apply "$PWD/integrations/llama.cpp/rotquant-qwen4-chat-low.patch"
(
  cd "$STAGE/tools/ui"
  npm ci --ignore-scripts --no-audit --no-fund
  LLAMA_BUILD_NUMBER=rotquant-low2-17252c7 npm run build
  cat > vitest.rotquant.ts <<'EOF'
import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vitest/config';
export default defineConfig({
  plugins: [sveltekit()],
  test: { environment: 'node', include: ['tests/unit/rotquant-*.test.ts'] }
});
EOF
  node_modules/.bin/vitest run --config vitest.rotquant.ts --configLoader runner --maxWorkers 1
)
```

Copy the built files to a fresh directory alongside the new results. Use the complete verified hybrid and the matching server executable.

```sh
UI_DEST=$(mktemp -d "$HOME/qwen4-low.XXXXXXXX")
cp -cR "$STAGE/tools/ui/dist" "$UI_DEST/dist"
.venv/bin/python -m scripts.qwen4_hybrid serve \
  --model "$WORK/plusfit" --digest "$SHA" --server "$SERVER" \
  --port "$PORT" --alias "$MODEL" --decode-threads 2 \
  --reasoning-budget 512 --chat-ui "$UI_DEST/dist"
```

Use the [existing model variables](qwen4_metal_40.md#reproduce-on-apple-silicon) and set `SERVER` to the full path of the updated llama-server. Verify that `/build.json` reports `rotquant-low2-17252c7` and that `/props` includes `default_generation_settings.params.reasoning_budget_tokens` equal to 512. The mounted UI is separate from the 14.998 GB checkpoint.
