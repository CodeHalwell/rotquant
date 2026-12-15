# Qwen4 chat defaults

The [optional llama-ui patch](../integrations/llama.cpp/rotquant-qwen4-chat-ui.patch) leaves **Current time** (`get_datetime`) and **Runtime info** (`get_info`) off for new chats if the browser has no saved tool selection. The change happens in the browser. Reasoning, other tools, the chat template and API requests from other clients remain unchanged. Previously saved choices, including enabling all tools, take precedence. Existing conversations retain their own tool settings.

Use the tools menu on a blank chat to choose the defaults for future chats. Inside an existing conversation, the same controls affect only that conversation. Refresh the page after switching UI builds and start a new chat to try the defaults.

## Build and verify

Run from the RotQuant root with Node and npm available. Use a new directory so the previous build stays available.

```sh
set -eu
REV=17252c769a63c1cb650ce98ae309cf4de0da7778
UI_BUILD=$(mktemp -d "$HOME/qwen4-chat-ui.XXXXXXXX")
git -C third_party/llama.cpp archive "$REV" tools/ui | tar -x -C "$UI_BUILD"
git -C "$UI_BUILD" apply "$PWD/integrations/llama.cpp/rotquant-qwen4-chat-ui.patch"
(
  cd "$UI_BUILD/tools/ui"
  npm ci --ignore-scripts --no-audit --no-fund
  LLAMA_BUILD_NUMBER=rotquant-chat-17252c7 npm run build
  # Run just the store tests. The full UI configuration also loads Storybook.
  cat > vitest.rotquant.ts <<'EOF'
import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vitest/config';
export default defineConfig({
  plugins: [sveltekit()],
  test: { environment: 'node', include: ['tests/unit/rotquant-chat-defaults.test.ts'] }
});
EOF
  node_modules/.bin/vitest run --config vitest.rotquant.ts --configLoader runner
)
.venv/bin/python -m pytest -q tests/test_qwen4_hybrid.py
```

Append `--chat-ui "$UI_BUILD/tools/ui/dist"` to the [hybrid server launch](qwen4_metal_40.md#reproduce-on-apple-silicon). This mounts the entire static directory on the same loopback origin. Keep only public UI assets in it. Omit the option to use the original embedded UI. Neither choice changes the checkpoint.

Verify the server returns `rotquant-chat-17252c7` at `/build.json`. On a fresh, uncached conversation with the original model template, reasoning on and no additional tools or system message, `hello` has 23 prompt tokens. Enabling both built-ins increases this to 231. Report generation speed separately from prompt processing.
