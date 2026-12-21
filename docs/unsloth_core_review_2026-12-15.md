# Unsloth core review for RotQuant

15 December 2026 · [Unsloth commit `8c34ad18012484807fa4b03acc3bf8f3f7582661`](https://github.com/unslothai/unsloth/tree/8c34ad18012484807fa4b03acc3bf8f3f7582661)

**Start with the Qwen4 allocation policy and a way to prove which kernels ran.** The most useful combination is to protect routing and stateful components based on their role, then spend the remaining bytes on experts using RotQuant’s own calibration data. Keep the present mixed-bit allocator as the control. There is no measured size, quality or speed gain from this review.

## Scope and coverage

A fresh `git clone --depth 1` included the complete tree at this commit. The local index has one path, component, byte length and SHA-256 per tracked file. I parsed all 8,734 included Python files with the standard library AST, without importing them. Other languages received a lexical scan for declarations and topic references. The notebook contributes its code cells. The table counts physical source lines, including blanks and comments. The test column is a subset of source files identified by test directories or filenames, including helpers. It counts files, not executed tests.

| Component | Tracked | Source | Test-related | Source lines |
| --- | ---: | ---: | ---: | ---: |
| `unsloth/` | 376 | 367 | 7 | 356,111 |
| `unsloth_cli/` | 107 | 105 | 73 | 70,136 |
| `tests/` | 3,466 | 3,425 | 3,425 | 1,072,171 |
| `studio/backend/` | 5,133 | 4,893 | 3,562 | 2,657,664 |
| `studio/frontend/` | 5,048 | 4,933 | 2,078 | 1,273,166 |
| `studio/src-tauri/` | 108 | 70 | 0 | 59,914 |
| Other Studio files | 46 | 27 | 0 | 57,902 |
| `scripts/` | 81 | 71 | 0 | 34,971 |
| `.github/` | 183 | 85 | 0 | 21,974 |
| `docker/` | 61 | 46 | 1 | 10,704 |
| `images/` | 34 | 0 | 0 | 0 |
| Root files | 13 | 5 | 0 | 21,621 |
| **Total** | **14,656** | **14,027** | **9,146** | **5,636,334** |

The source count includes vendored source, installers, shell scripts, Dockerfiles, templates, stylesheets, markup and SQL. Excluded from that count, but inventoried, were 132 binaries (images, fonts and compressed data), 486 text files (configuration, workflows, data, documentation and notices) and 11 generated files (five lockfiles, three generated catalogues and three bundled documentation assets). Python parsing had zero syntax failures. A manual read followed the paths and tests linked below. I did not manually read every line, install dependencies, execute Unsloth or run its tests. This checkout excludes separately maintained dependencies such as `unsloth_zoo` and llama.cpp.

**Reuse boundary.** The [README](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/README.md#L427-L428) describes the core as Apache 2.0. In the first 1,024 bytes of the 367 core source files, 259 have `AGPL-3.0-only` SPDX markers, three have `AGPL-3.0-or-later` and 13 name the GNU Affero GPL v3. The other 92 lack an SPDX marker there. Some have other notices, including [LGPL wording in the packing code](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/utils/packing.py#L1-L10). Check individual headers before any reuse. The proposals below are independent designs for RotQuant.

## What explains the small GGUF files?

The Python exporter [checks which IQ formats need an importance matrix](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/save.py#L263-L287) and [accepts a local matrix or retrieves an upstream one](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/save.py#L6898-L6925). The [CLI export parser](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth_cli/commands/export.py#L34-L55) accepts multiple quantisations but rejects those IQ requests. The code inspected does not establish the exact per-tensor settings or calibration corpus behind a published UD checkpoint. A label like IQ1_S alone cannot reproduce it.

RotQuant’s [pinned Qwen4 comparator](../scripts/qwen4_unsloth.py#L30-L41) lists **two shards** for each variant. Summing [both verified inputs](../scripts/qwen4_unsloth.py#L118-L147) gives 21,272,334,624 bytes for UD-IQ1_S and 27,681,796,384 bytes for UD-Q2_K_XL. The 9,752,076,384-byte file is only the first shard of the former. These figures are arithmetic from the recorded constants, without a new download. Report total deployed bytes, mapped bytes and resident bytes separately. Compare the same tokenizer, context, teacher and document windows before ranking any variant.

## Experiments in recommended order

### 1. Learn where to spend the next byte

**Current coverage is split across adapters.** [Generic discovery](../rotquant/adapters.py#L188-L216) selects linear modules. [Qwen4 routing](../rotquant/moe_cuda.py#L20-L36) explicitly preserves its shared path. [Specialist packing](../rotquant/special_experts.py#L25-L67) recognises fused expert banks and repeated core layers.

Unsloth’s [selectors](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/precision/selectors.py#L110-L146) check expert count and router width, exclude shared and routed expert subtrees, then [record why each protected module was chosen](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/precision/selectors.py#L291-L314). Its Qwen4 [hybrid NF4 policy](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/nf4_hybrid.py#L21-L45) can keep attention, state projections and shared experts at 16 bits. The [fit test](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/nf4_hybrid.py#L167-L180) checks whether the extra bytes force another GPU. Its [compressed-tensors calibration](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/_compressed_quantize.py#L251-L278) asks the external compressor to calibrate all experts.

**Experiment.** Inventory roles, source dtype, parameter count, packed bytes, aliases and reason for protection before allocating. Compare the current allocator against experts-only compression and a sensitivity-ranked mixed policy at equal total bytes. Flag an infeasible policy before running it. Keep [natural routing mass and next-router sensitivity](../scripts/qwen4_route_teacher.py#L104-L118) separate from extra calibration probes for rarely visited experts. Forced probes estimate error, never deployment frequency. Test a shared expert whose output width happens to equal the expert count, following the [family coverage test](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/test_precision_selectors_families.py#L713-L734).

### 2. Verify the fast path and tune it per machine

**Current coverage is partial.** [Entropy selection](../rotquant/entropy_cuda.py#L114-L151) uses SM75 shape heuristics and a bounded variant override. [Qwen4 graph replay](../scripts/qwen4_speed_graph.py#L46-L72) already counts captures and fallbacks. The [study record](../rotquant/study.py#L159-L181) lacks equivalent per-kernel evidence.

Unsloth [checks hardware and dtype compatibility](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/precision/hardware.py#L90-L124), [tracks actual low-precision dispatches](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/precision/engage.py#L147-L178) and keys its MoE tuning cache by [shape, dtype and Triton version](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/kernels/moe/autotune_cache.py#L52-L80) plus [device and driver](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/kernels/moe/autotune_cache.py#L493-L513). Its [driver regression](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/test_moe_autotune_driver_key.py#L90-L105) expects a cache miss after an update.

**Experiment.** Record requested and observed backend, eligible calls, executed calls, fallback reasons and peak scratch. Reject a speed claim if the requested kernel never ran. Tune prefill and single-token decode separately on identical packed inputs. Require numerical parity before timing, warm up without instrumentation, report repeated latency and cache by GPU, driver, compiler, source digest, layout, shape and dtype. A T4 winner needs an independent check on a different GPU. Keep Metal results separate.

### 3. Separate routing error from quantisation error

Unsloth [checks replayed routing weights](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/_routing_replay.py#L215-L258) over several logit scales and accounts for expert-specific scaling. The actual formula registry is an [external Zoo dependency](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/_routing_replay.py#L289-L316). RotQuant already [records per-pass expert choices](../rotquant/special_experts.py#L150-L193) and has [Qwen4 correction factors](../scripts/qwen4_route_patch.py#L28-L50).

**Experiment.** On development rows, evaluate the same packed experts under teacher choices and weights, then teacher IDs with recomputed weights, then fully natural routes. Measure the change in output error, KL, top-k set overlap and traffic per expert. Verify the replay formula against the original router first. Use a large gap on natural routes to prioritise router inputs or shared projections. Use a large error even with fixed routes to prioritise affected experts. Only the natural path is eligible for confirmation.

### 4. Recover accuracy against the exported representation

Unsloth [compares batched expert fake quantisation with an expert-by-expert reference](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/qat_expert_stacks.py#L144-L185). Its [test checks export values](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/test_qat_expert_stacks.py#L72-L134). The merged adapter path [budgets master weights, a transient refresh and reserve](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/_qat_lora_merged_experts.py#L125-L179). Its [teacher context](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/_qat_distill.py#L214-L252) disables adapters and simulated quantisation, then restores state. This requires access to the original unrounded weights.

**Experiment.** Extend the existing [ternary training loop](../rotquant/ternary_global.py#L110-L162) to a small expert bank. Fit scale or low-rank corrections, fold them and requantise before measuring loss. Compare batched outputs and gradients with independent experts, including transposed layouts. Preserve RotQuant’s [explicit probability tail](../rotquant/teacher_targets.py#L112-L129). Unsloth’s optional [teacher top-k loss](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/_qat_distill.py#L318-L343) normalises within the selected IDs, so its value cannot stand in for the held-out KL. When original weights are unavailable, retain the frozen teacher targets.

### 5. Reduce peak memory on the two specialist paths

- **Inkling.** [RotQuant recognises NVFP4 and MXFP8](../rotquant/special_sources.py#L115-L148), but [packing requires floating expert banks](../rotquant/special_experts.py#L25-L62) and [restoration writes floating weights](../rotquant/special_experts.py#L125-L146). Unsloth [inspects shard headers](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/inkling2_packed.py#L142-L186), [reads expert slices with scales](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/inkling2_packed.py#L239-L279) and [reorders both gate/up codes and scales](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/inkling2_packed.py#L309-L326). Implement a bounded source reader, validate each format against the original loader, and compare peak host and device memory. Report packed inference only once the measured forward pass consumes packed weights.
- **Clef.** [RotQuant processes one decision record at a time](../rotquant/special_eval.py#L63-L78). Unsloth [batches question and option spans](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/clef.py#L279-L312) and [masks padded options](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/clef.py#L402-L443). Group compatible records by token and option count, restore original ordering and require agreement on probabilities and labels, including [a deliberate negative control](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/test_decision_clef_head.py#L105-L163). Keep image inputs and per-record coverage matched.

### 6. Accelerate longer contexts without changing what is scored

[RotQuant’s rotated cache](../rotquant/kv_runtime.py#L47-L82) already appends pages and preserves recent tokens. Unsloth [buckets capacity](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/_kv_cache.py#L50-L64) and [invalidates captured graphs after any attempted group growth](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/_kv_cache.py#L175-L183). Apply this principle to descriptor buffers if profiling shows allocation or recapture overhead. Test page boundaries, partial growth failure and prompt reuse with [static-cache parity checks](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/test_growable_kv_cache.py#L145-L215).

If packing multiple Qwen4 documents into one forward pass, [reset the n-gram and dilated convolution history](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/utils/packing.py#L1743-L1784) and [pass explicit document boundaries to indexed attention](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/utils/packing.py#L2392-L2423). Require packed versus separate logits and losses to agree, following [the independent-document test](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/tests/utils/test_qwen4_exp_ple_packing.py#L177-L218). Exclude transitions between documents from the scored targets. Keep the [frozen teacher stream](../scripts/qwen4_fidelity_eval.py#L149-L158) unchanged until that comparison passes.

### 7. Avoid rewriting unchanged tensors during recovery

Unsloth [refuses incompatible stream merges](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/gguf_stream_merge.py#L793-L831) and [copies unchanged byte ranges around edited tensors](https://github.com/unslothai/unsloth/blob/8c34ad18012484807fa4b03acc3bf8f3f7582661/unsloth/models/gguf_stream_merge.py#L1368-L1393). RotQuant already [reuses immutable correction artifacts](../scripts/qwen4_route_patch.py#L116-L153). Extend that idea to the [GGUF body exporter](../scripts/qwen4_gguf_body.py#L135-L182) when offsets and encoded lengths permit it. Write a fresh file, verify unaffected ranges and compare full logits after reload. A changed layout requires a fresh export.

## How the optimiser should use these findings

Add measured role coverage, rare-expert counts, route replay error, actual kernel usage and peak memory to the development record. Feed only these and development scores to the [bounded proposal policy](../rotquant/study.py#L43-L132). Hold the source revision, development split, runtime and total byte budget constant for each comparison. Preserve each trial separately. Freeze the selected artifact, then evaluate once on fresh holdouts. Publish the full size, perplexity delta and uncertainty, teacher KL, top-1 agreement, routing drift, sustained decode, prefill and memory with their hardware and context. A faster fallback path or a smaller first shard cannot establish a win for a proposed kernel or whole checkpoint.
