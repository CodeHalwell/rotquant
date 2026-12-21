# Qwen4 12 GB coding recovery on Metal

**The neutral candidate passed the coding repetition check with DRY off.**
It keeps the published model's quantised backbone, n-gram table, router and
expert gains, output scales and PLE adjustment. The last 7,946,240 bytes of the
GGUF now apply the identity in the existing confidence graph. The [earlier
diagnosis](qwen4_repetition_2026_12_15.md) isolated this adjustment as the
trigger. This candidate still inherits the published model's upstream
quantisation. The [fresh holdout](#fresh-holdout) measured a **1.9847%
perplexity increase**. The one-sided 95% upper bound reached **2.8509%**,
so the candidate remains experimental.

| Matched development check | Published 12 GB | Neutral 12 GB | UD-IQ2_M reference |
| --- | ---: | ---: | ---: |
| Completed primary replies | 2/6 | 5/6 | 5/6 |
| Short proxy replies with a capped copy | 3/3 | 0/3 | 0/3 |
| Repeated cycles after seeded import fragments | 2/2 | 0/2 | 0/2 |

The rebuilt checkpoint ran 12 chat requests and six import continuations on
the same Metal server. The three proxy replies finished with 277, 321 and
213 visible tokens, matching the earlier neutral intervention byte for byte
by response digest. The longer gateway request reached the 1,024-token cap
on every model without a detected cycle. The [new measurements](../research/results/qwen4_loopfix_2026_12_15.json)
reuse the verified [earlier reference](../research/results/qwen4_repetition_2026_12_15.json).
These are development prompts and the test does not execute generated code.

Studio now enables **Repetition protection** by default for the published
12 GB profile. An explicitly saved off setting still wins. Other profiles
are unchanged. This protection uses the DRY sampler and requires no change
to the release on disk.

## Fresh holdout

The [paired evaluation](../research/results/qwen4_loopfix_fidelity_12gb_2026_12_15.json)
compared the exact neutral package on Apple M5 Max Metal with the original
BF16 model evaluated in FP32 on a Colab T4. Both scored the same 512 English
C4 documents from shard `00519`, with 128 tokens per document and 65,024
next-token predictions. The original ledger recorded zero overlaps for
both source URLs and token windows. A separate check found no shared
13-token sequences with the previous 12 GB and 15 GB holdouts.

| Measure | Result | Paired 95% interval |
| --- | ---: | ---: |
| Perplexity, teacher → neutral | 15.86177 → 16.17657 | |
| Perplexity increase | +1.9847% | +0.9752% to +3.0254% |
| Teacher top-1 agreement | 74.24% | 73.74% to 74.70% |
| Teacher top-64 plus tail KL | 0.29742 nats | 0.28620 to 0.30900 |

The [confirmation test](qwen4_fidelity.md#interpret-the-report) requires
both the point estimate and the one-sided 95% upper bound to be below 2%.
Only the point estimate passed. The table shows two-sided intervals from
2,000 paired document resamples with seed 17. KL combines the remaining
vocabulary into one bucket and gives a lower bound on full-vocabulary KL.
The earlier releases used different documents, so these numbers cannot
isolate the effect of neutralising the confidence head on perplexity.

The same run directory holds `frozen/lock.json`, `teacher/manifest.json`
and `scored/report.json`. The report matches the linked evidence byte for
byte. The Mac scored all windows in one pass with all 41 layers on Metal.

## Load the candidate

The original local run stored the complete candidate under
`runs/qwen4-loopfix-20261215-MnfWjvtI/neutral` and raw evidence under the
adjacent `replay/` directory. The package is 11,994,454,503 bytes. To
regenerate it, set `SOURCE` to the published 12 GB package and `SERVER` to
the existing patched Metal llama-server. Use a fresh folder on the same
APFS volume as the release.

```sh
RUN=$(mktemp -d runs/qwen4-loopfix-XXXXXXXX)
PIN=b381d2bb79144eebb22fb6683861124eb54c6de2c2e587f528612e59fabf58a3
uv run --offline --no-sync python -m scripts.qwen4_loopfix \
  --model "$SOURCE" --output "$RUN/neutral"
uv run --offline --no-sync python -m scripts.qwen4_hybrid serve \
  --model "$RUN/neutral" --digest "$PIN" --server "$SERVER" \
  --alias rotquant-qwen4-35b-a3b-hybrid --port 38689 --ctx-size 8192 \
  --decode-threads 2 --reasoning-budget 512
```

For a Colab machine that has the published package, copy
[`qwen4_loopfix_portable.py`](../scripts/qwen4_loopfix_portable.py) and
[`qwen4_cuda_replay.py`](../scripts/qwen4_cuda_replay.py) to the same directory.
With torch, safetensors and 12 GB of free space, run
`python qwen4_loopfix_portable.py --model "$SOURCE" --output "$RUN/neutral"`
in place of the APFS export. Both exporters produced the same manifest and
fully verified tensor payloads locally. Each verifier accepts only the
specified manifest digest for this new profile.
