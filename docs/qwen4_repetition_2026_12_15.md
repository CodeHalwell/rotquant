# Why Qwen4 repeated imports on Metal

**For coding, use the 15 GB release or enable Repetition protection for
12 GB.** In Studio, go to Chat → Settings → Generation settings, tick
**Repetition protection** and select **Save settings**. This applies
llama.cpp's DRY sampler to that model. The 12 GB profile now starts with
protection enabled. Explicit saved choices take precedence. See the separate
[weight-level recovery test](qwen4_loopfix_2026_12_15.md).
The [published packages](qwen4_quantisation_provenance.md) are unchanged.

The strongest evidence points to the 12 GB model's English confidence
correction. It changes how likely the model is to continue an import list
versus starting a new line. A controlled change to just that correction
eliminated the failures. The repeated text was present in the raw server
stream before Studio displayed it.

## What happened

All three models saw the same four [coding prompts](../rotquant/repetition.py).
They covered a vLLM gateway, a short FastAPI proxy with imports, CSV totals
and HTTPX retries. The original screenshot showed part of a reply. Its
prompt and random seed were unavailable. These are matched reproductions
using new prompts, followed by a separate test of the visible import fragment.

| Model | Finished across six primary chats | Short proxy answers with a capped copy | Exact cycles in the three proxy answers | Finished cleanly with DRY on the proxy |
| --- | ---: | ---: | ---: | ---: |
| 11.994 GB | 2/6 | 3/3 | 1/3 | 3/3 |
| 14.998 GB | 5/6 | 0/3 | 0/3 | 3/3 |
| Unsloth UD-IQ2_M | 5/6 | 0/3 | 0/3 | 3/3 |

Each primary set contains the longer gateway, CSV and retry tasks at seed 1
with a 1,024-token cap plus the proxy at seeds 1, 17 and 42 with 2,048 tokens.
The longer gateway hit the cap on every model without detectable repetition.
The initial 1,024-token proxy trial prompted the extended test and is only
counted as a control. This is development evidence on one problematic task,
not an estimate of how often all coding chats fail.

On 12 GB, seed 1 copied a 132-token passage after 246 tokens. Seed 17 repeated
a 92-token cycle at least three times. Seed 42 copied 373 tokens after 938.
All three ran out of tokens. A separate single-seed trial with thinking off
and one with a simple repeat penalty of 1.12 both stopped. Those results
alone cannot identify the trigger. DRY was tested on all three seeds. A clean
finish here means a stop with visible output and no detected cycle or long
copy. Generated code was never executed or graded for functional correctness.

## Isolating the trigger

The [calibration](../scripts/qwen4_confidence.py) was fitted on English C4.
It includes a multiplier on ordinary logits and adjustments based on token
features, probability, concentration and newline probability. The 12 GB
diagnostics retained the same graph, table, routers, experts, scales and
output projection. Only the final 7,946,240 bytes of the GGUF changed.

| Intervention | Proxy replies with repeated passages | Import continuations with exact cycles |
| --- | ---: | ---: |
| Published 12 GB | 3/3 | 2/2 |
| Replace the correction with the identity | 0/3 | 0/2 |
| Keep the 1.090407 multiplier alone | 0/3 | 0/2 |
| Keep the feature adjustments alone | 1/3 | 2/2 |
| Use the 12 GB trellis table with the 15 GB backbone | 0/3 | 0/2 |
| Published 15 GB | 0/3 | 0/2 |
| Unsloth UD-IQ2_M | 0/3 | 0/2 |

The feature-only run at seed 17 eventually stopped despite a 22-token
cycle. The feature adjustments were sufficient to reproduce the import
loops. The complete correction failed more often on the short proxy. These
interventions isolate a group of coefficients, not a single learned weight.
Changing the table alone did not reproduce the problem. No diagnostic variant
was requalified on fresh perplexity or promoted.

For the [prefix tests](../scripts/qwen4_repetition.py) we supplied a synthetic
partial reply ending in the problematic import list, with zero, one or two
additional copies of the fragment. We scored only the next 160 generated
tokens. The two seeded continuations on 12 GB entered cycles of 10 and 20
tokens. The zero-copy control did not cross the exact-cycle threshold. DRY
prevented both detected cycles.

With one copy, the published and neutral variants first generated the same
three tokens, ` json, os`. At the next step only a comma survived sampling
on the release. With neutral calibration, a double newline retained 2.94%
probability and was selected. With two copies, the double newline had 0.91%
on the release and 6.49% when neutral. Again one continued the list and
the other left it. For both release loops the final 40 steps each had just
one surviving token. These are post-sampling probabilities, measured after
top-p filtering. They do not imply raw softmax certainty.

## Interpretation for optimisation

Perplexity scores predictions after known text. The model can still get
stuck after feeding its own predictions back in. Keep both measurements.
For the next calibration, include code in development data, compare against
the neutral output and run the unprotected screen before spending fresh
holdouts. A protective sampler can mask a regression in the weights.

The [dense optimiser](studies.md#check-for-repeated-coding-output) now runs
a shorter, greedy screen during selection and again on the packed reload.
Both paths reject exact cycles and newly capped repeated blocks. The native
Qwen4 comparison uses the longer sampled screen below. Artificial prefixes
and sampler experiments stay diagnostic. The fresh BF16 fidelity checks
remain [separate](qwen4_fidelity_2026-12-15.md).

## Repeat the comparison

The [measurement record](../research/results/qwen4_repetition_2026_12_15.json)
contains server, model, tokenizer and request digests, per-answer metrics and
the first differing decisions. There were 48 chat completions and 42 prefix
continuations. The higher-precision reference is a quantised UD-IQ2_M,
26.613 GB from two pinned shards. The [control exporter](../scripts/qwen4_iq2_control.py)
removed unused multi-token prediction and split fused projections for the
same Metal runtime. It compared all 1,022 retained payloads byte for byte.
The served GGUF was 26.126 GB with its original IQ4_NL table.

Use the same patched server for each model in turn with alias
`rotquant-qwen4-35b-a3b-hybrid`, one slot, 8,192 context, batch and microbatch
128, two decode threads, eight batch threads, Metal offload, no context
shift and a 512-token reasoning budget. Studio labels this budget Low.
The template returned by the server still names its default effort high.
The replay uses the same template and explicit budget across all arms.
Balanced uses temperature 0.7, top-p 0.95, no top-k or min-p filtering and
no repeat or presence penalty. DRY changes only its multiplier (0.8), base
(1.75), allowed length (5) and history (256).

From the checkout, with the evaluation environment prepared, create a fresh
run directory. Set `TOKENIZER` to the pinned Qwen4 tokenizer JSON. Use the
following function once per server, passing its label and local port.

```bash
RUN=$(mktemp -d runs/qwen4-repetition-XXXXXXXX)
record_coding_run() {
    uv run --offline --no-sync python -m scripts.qwen4_repetition \
        --output "$RUN/$1" --port "$2" &&
    uv run --offline --no-sync python -m scripts.qwen4_repetition \
        --output "$RUN/$1-prefix" --port "$2" --probe
}
# Run each line only while the named model is loaded.
record_coding_run iq2 38686
record_coding_run 12gb 38681
record_coding_run 15gb 38682
uv run --offline --no-sync python -m scripts.qwen4_repetition_report "$RUN" \
    --tokenizer "$TOKENIZER" --reference iq2 --candidates 12gb 15gb \
    --output "$RUN/report.json" --require-pass
```

The last command saves the report first, then exits unsuccessfully if a
candidate fails. The expected rejection on these recordings is `12gb`.
Repeating the comparison with only `15gb` should pass. Raw streams and
generations stay in the local run directory. To isolate the correction,
use the [APFS diagnostic exporter](../scripts/qwen4_head_ablation.py) on
the verified 12 GB release. Record the three chat cases with
`--cases extended seed17 seed42`, record all prefixes and pass the names
via `--diagnostics` to keep these variants out of candidate selection.
