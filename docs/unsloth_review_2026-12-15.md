# What RotQuant can learn from Unsloth

15 December 2026 · [Reviewed checkout](https://github.com/unslothai/unsloth/tree/8c34ad18012484807fa4b03acc3bf8f3f7582661) · [RotQuant Studio](studio.md)

**The next workflow to build is a repeatable comparison of two real checkpoints.** A user should be able to select the published 12 GB and 15 GB releases, see each memory plan, replay the same conversation on each and return to the exact recipe behind a result. That would connect decisions about compression to the speed and quality the user experiences on their machine.

## What we checked

We used a full working tree at `8c34ad18012484807fa4b03acc3bf8f3f7582661`, with a shallow commit history. The inventory covers all 14,656 tracked paths, including 14,027 source and test files. We parsed 8,734 Python files with the standard library AST, scanned other languages and read selected implementations, tests and workflows in depth. The 5.64 million source lines include tests, vendor code, blanks and comments. The count describes automated coverage. We did not manually inspect every line or run the cloned code.

The local Unsloth app walkthrough covered model discovery, training configuration and history, data recipes, export, deployment, chat and system settings. Its installed build was not assumed to match the checkout. All upstream links below point to one revision. We wrote the RotQuant changes independently and did not vendor the clone.

| Read this review | What it covers |
| --- | --- |
| [Desktop and frontend](unsloth_studio_review_2026-12-15.md) | All 40 feature areas, native shell, configuring and replaying runs, chat comparison, data preview, settings and diagnostics |
| [Backend](unsloth_backend_review_2026-12-15.md) | Loading, placement, inference engines, lifecycle, recovery, monitoring, MCP, setup and remote access |
| [Models and quantisation](unsloth_core_review_2026-12-15.md) | Full inventory, expert allocation, kernel dispatch, QAT, overlays, KV cache and export |
| [CLI and test infrastructure](#cli-and-test-infrastructure) | Model identity, GPU checks, model evaluation, cache reuse, comparisons and failure tests |

## What changed in RotQuant

- **Per-reply timings.** Unsloth's [timing control](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/studio/frontend/src/components/assistant-ui/message-timing.tsx#L80-L128) and [response sheet](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/studio/frontend/src/components/assistant-ui/message-response-details-sheet.tsx#L464-L510) distinguish cache use, prompt processing and generation. In RotQuant, expand the stats under an answer. The [stream reader](../app/src/engine.rs) records the first model delta, first visible text and elapsed request time. [Chat](../app/src/chat.rs) retains the original context size per turn, honours a measured zero cache hit and leaves missing values absent.
- **Staging and recovery.** [Studio's Colab controls](studio.md#colab-storage-and-recovery) check available space on the GPU runtime and a selected mount. A named safetensors checkpoint can be read once into local scratch without a fresh upload from the Mac. New jobs can mirror progress and store signed, verifiable result archives. Recovery checks the source job identity, files and holdout reservations. This is specific to RotQuant's study controller.
- **Checks on the Mac.** The patched Metal server loaded the verified 11.994 GB model with Low reasoning and 1,024 context. The first prompt asked for the capital of France in one word. The follow-up asked “And Germany?”. Studio showed Paris and Berlin and retained both sets of timings.

| Follow-up measurement | Observed |
| --- | ---: |
| Prompt tokens reused | 29 of 49 (59%) |
| Prefill | 137 ms |
| First model output | 165 ms |
| First visible answer | 593 ms |
| Total elapsed | 609 ms |
| Output including reasoning | 33 tokens |
| Server decode rate | 72.19 tokens/s |

This short check verifies the display and prompt reuse. Sustained throughput needs repeated longer conversations. Prompt reuse also says nothing about whether K and V are rotated or quantised.

## Recommended order

| Priority | User action | Change in RotQuant | Acceptance check |
| --- | --- | --- | --- |
| 1 | Compare a release or finalist | Save model and template hashes, exact input transcript policy, sampling, context, reasoning budget and build. Alternate A/B order sequentially on one machine. | An interrupted second run keeps the first. Report cold and warm results separately, measured cache hits, first-visible delay, valid turns and total timed decode tokens divided by total decode seconds. |
| 2 | See what will fit, then what actually ran | Record the [memory estimate](hardware.md) and compare startup logs, backend, scratch, KV and post-load readings. Show the device and placement for each major component. | Decreasing context changes the cache estimate. A server already in memory is counted once. A missing measurement stays unknown. |
| 3 | Duplicate a trial or continue after a disconnect | Freeze settings, input hashes and device constraints at submission. Journal job identity before remote start. Restore status and output from a receipt. | Kill the client before acknowledgement and reconnect without a second GPU allocation or repeat confirmation. A duplicate trial receives a new identity and fresh holdout reservation. |
| 4 | Ask the agent to improve a known model | Use development-only feedback. Compare current mixed-bit allocation against role-based floors for routers and recurrent state, allocating remaining bytes by measured expert sensitivity. | Match the complete byte cap and inputs. Require measured routing, teacher KL, top-1, latency and kernel use. Freeze a finalist before checking withheld text once. |
| 5 | Reuse a verification suite | Preview document counts and overlaps by split, token-length tails, task accuracy and context limits before starting. | Display exclusions by reason, reject a reused window and preserve a failed or missing task as its own outcome. |

## CLI and test infrastructure

### Match the model before applying settings

The [catalogue](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/_model_catalog.py#L785-L825) merges trained, exported, cached and local models by filesystem identity. The [resident-target check](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/commands/start.py#L2251-L2280) distinguishes the active model from other loaded components. Its [settings merge](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/commands/start.py#L2352-L2381) keeps existing settings when the user changes one field. The [loaded quantisation check](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/commands/start.py#L2633-L2678) makes the exact variant part of the decision.

For RotQuant, use the sealed manifest digest to identify a hybrid. Resolve aliases and duplicated paths separately for disk estimates. A hard-linked duplicate and an independent copy have different on-disk consequences. Show a clear reason if an inventory entry can be inspected but cannot be served by the patched binary. Keep a live server's model and owner separate from the selection in the next run form.

### Show evidence behind device selection

The [GPU verdict](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/commands/doctor.py#L407-L494) and [Apple checks](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/commands/doctor.py#L551-L680) turn device probes into actionable checks. The [T4 kernel probe](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/kaggle/t4_smoke/kernel_provenance.py#L12-L74) records installed distributions and the attention implementation. [Fetch timing](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/kaggle/t4_smoke/phase_timers.py#L22-L121) separates setup overhead.

Record detected hardware, requested backend, actually selected backend, fallback reason and build digest with each study. For GPU kernels, add execution counters or a profiler trace before attributing a speed-up. Distinguish model transfer, staging, model load, prefill, decode and verification timing. A successful CUDA compile cannot establish runtime dispatch.

### Test what the user sees

The [two-turn cache assertion](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/.github/scripts/assert-prompt-cache.sh#L42-L103) measures cache hits. The [Mac chat test](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/.github/scripts/studio_smoke/multi_turn_chat.py#L75-L194) checks the backend before testing repeated conversation behaviour. The [load responsiveness test](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/studio/load_freeze/test_load_orchestrator.py#L243-L319) checks how a deliberately blocked load affects health checks. [StudioBench](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/studio/studiobench/README.md#L1-L80) separates repeatable test inputs from performance analysis. Its [comparison checks](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/studio/studiobench/analysis/parity.py#L191-L262) reject incomparable UI states.

Apply these ideas to [RotQuant's chat harness](../scripts/qwen4_chat_bench.py) and the Rust client. Feed recorded, non-private streams to the renderer at fixed cadences and measure interaction delay as the transcript grows. Keep rendering time distinct from backend decode. During load, keep diagnostics, cancellation and storage checks responsive. A cancelled or truncated stream should never appear as a successful fast turn.

### Give the optimiser useful verification tasks

The [task resolver](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/commands/eval.py#L683-L745) accepts named tasks and local data. The [completion budget](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/commands/eval.py#L520-L583) sizes evaluation to tokenised inputs and answers. For RotQuant's [verification suite](verification_suite.md), freeze the template and scoring rule, show truncation and coverage, and store a task result per source. A lower perplexity alone cannot establish preserved task accuracy.

### Recover interrupted installs and jobs

Unsloth's [interrupted-install workflow](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/.github/workflows/interrupted-install-ci.yml#L1-L31) targets individual installation boundaries. The [container layout](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/docker/Dockerfile.studio#L14-L29) separates replaceable runtime files from persistent user state. RotQuant should test interruptions after upload, before launch acknowledgement, during a ledger reservation, during a multi-part download and between verification and release. User-selected volumes hold inputs and results. Executable code, per-job signing keys and the authoritative holdout ledger should remain under the controller's control.
