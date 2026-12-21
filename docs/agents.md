# Plan a recipe or assign a compression study

**Prepare a recipe** works before you have a model folder, development text
or compute. Paste a public Hugging Face model URL for an automatic draft,
or select a bundled model offline. The [local recipe agent](recipe_planning.md)
inspects metadata, identifies the architecture and proposes the next experiments.
**Save draft** writes a new copy after edits.
You can ask Claude Code, Codex or Antigravity to review the draft separately.
The review sends the plan and chosen limits to the selected provider on
**Request review**. Studio attaches no MCP servers, declines ACP permission
requests and displays advice without applying changes. Provider settings
govern any independent tools. Changing the model or limits clears old advice.

**Assign a study** is a separate action for an executable setup in Optimise.

RotQuant Studio connects to an installed agent over the Agent Client Protocol (ACP). The agent can choose among the tiers you approve, launch one study and review its development results. Studio runs the optimiser.

## Set up one provider

Sign in with the provider's own client. Make `uv` available to Studio and include Node.js on its `PATH` for npm adapters. If the adapter is missing, use the corresponding installation instructions below. Studio does not install adapters or sign in for you.

| Provider | Command Studio runs | Manual setup |
| --- | --- | --- |
| [Claude Code](https://github.com/agentclientprotocol/claude-agent-acp) | `claude-agent-acp` | `npm install -g @agentclientprotocol/claude-agent-acp` or use the [standalone release](https://github.com/agentclientprotocol/claude-agent-acp/releases) |
| [Codex](https://github.com/agentclientprotocol/codex-acp) | `codex-acp` | `npm install -g @agentclientprotocol/codex-acp` |
| [Antigravity](https://antigravity.google/docs/cli/acp/) | `agy acp` | Install the [Antigravity CLI](https://antigravity.google/docs/cli/) |

In **Agents**, choose the provider, press **Refresh** and check the displayed executable. To override it, open **Adapter executable** and enter the absolute path to a trusted executable without arguments. Use the ACP adapter for Claude Code or Codex. For Antigravity, select the `agy` file and Studio adds `acp`.

Discovery searches absolute `PATH` entries, Cargo's bin directory, `~/.local/bin`, `~/.cargo/bin`, `~/.npm-global/bin` and standard Homebrew and system bin directories. A cached npm adapter under `~/.npm/_npx` is a fallback. Studio checks the package name, stable version, declared entry point and executable link against the expected layout. It prefers versions matching a local Codypendent installation, then the newest installed stable version. These checks identify files without authenticating their contents. Discovery never runs `npx`, reads credentials or launches an agent. The [official ACP registry](https://agentclientprotocol.com/get-started/registry) lists the [distribution packages](https://cdn.agentclientprotocol.com/registry/v1/latest/registry.json).

## Run a study

1. In **Optimise**, choose the model, recipe, development data, tiers and rounds. For Colab, select an existing session. An assignment cannot create a GPU runtime.
2. Click **Review in Agents** or **Assign to agent** in step 5. Check the provider, brief, backend and tiers. A useful brief is “Compare RQ3 and RQ4 by size and development perplexity. Recommend the next experiment.”
3. Click **Assign study**. Review permission requests in **Agents**. The provider receives the brief, objective, limits, tiers, rounds, compute location and development feedback. Keep private information out of the brief. Its own account and tool permissions apply.
4. Follow progress in **Activity** and inspect the study in **Results**. **Cancel agent** ends the agent turn. Use **Stop study** separately for a running local study. **Detach** leaves a Colab job running.

For ACP permission requests, Studio offers **Allow once** and **Deny** for
recognised RotQuant calls. Check the proposed tiers or status wait time
before granting access. Studio declines opaque requests, persistent grants
and unrelated tools. This applies to requests sent through ACP. Review the
provider's own permissions for tools it can run independently.

Studio starts the [MCP tool server](../rotquant/assignment.py) through `uv` with `mcp==2.3.0`. Its first run can download that dependency. Each assignment gets its own directory in `runs/assignments/`.

- `start_study(tiers)` accepts the approved tiers or a nonempty subset once. Studio validates the request against its saved configuration.
- `study_status(wait_seconds)` waits up to 30 seconds and reports status, development measurements and the size–perplexity frontier. Each trial includes its development status and budget checks. Confirmation labels and scores are excluded. Exhausting the time budget, detaching from Colab and cancelling a run have distinct statuses.

The installed Claude Code, Codex and Antigravity adapters answered ACP `initialize` on the test Mac. This check sent no live prompts and did not exercise a provider's authentication, tool approval or study execution.

## Reproduce the assignment test

From a checkout with the evaluation dependencies installed, prime the MCP dependency once. Run the opt-in test offline.

```bash
uv run --no-project --with mcp==2.3.0 python -c "import mcp"
cargo test --manifest-path app/Cargo.toml --offline --locked --release assignment::e2e -- --ignored
```

The test connects Studio to a local ACP fixture. It uses the MCP client and server, runs two CPU RQ1 experiments on a synthetic decoder, rejects an out-of-scope tier and a duplicate launch, then checks the returned development measurements. It sends no provider prompts.
