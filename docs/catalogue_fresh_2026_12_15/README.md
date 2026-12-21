# RotQuant model catalogue

[Machine-readable manifest](manifest.json) · [Individual measurements](cards/)

| Card | Model | Tier | Evidence | GB | Effective bits/weight | PPL change | 95% interval or upper bound | Frontier |
|---|---|---|---|---:|---:|---:|---:|---|
| [01](cards/01.md) | Qwen/Qwen4-35B-A3B | — | historical | 11.994455 | 1.728 | +1.975% | +0.964% to +3.049% | — |
| [02](cards/02.md) | Qwen/Qwen4-35B-A3B | — | historical | 14.998010 | 2.161 | -0.366% | -1.496% to +0.798% | — |
| [03](cards/03.md) | Qwen/Qwen4-35B-A3B | — | unconfirmed | 11.994455 | 1.728 | +1.480% | ≤ +2.359% | — |
| [04](cards/04.md) | Qwen/Qwen4-35B-A3B | — | verified | 14.998010 | 2.161 | +1.262% | ≤ +1.994% | — |

![Complete model size and relative perplexity change. Point numbers match the table.](frontier.svg)

Lower values are better on both axes. Decimal GB counts complete exports. Effective bits divide all package bits by all source parameters in scope. RQ labels describe recipe tiers. Missing values and incomparable trials use an em dash.

Only trials with matching source, selection windows and target counts within one development study enter a frontier. Each verified row passed its own fresh confirmation with a one-sided 95% upper bound below +2%. Evaluation speed and memory describe the scoring workload.

The historical Qwen4 results use separate English C4 samples and two-sided intervals. The 12 GB interval crosses +2%. The 15 GB point estimate is lower than the teacher’s PPL, and its interval includes zero. Neither historical score establishes a head-to-head win.
