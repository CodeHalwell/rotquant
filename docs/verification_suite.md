# Verify compressed models on public data

Use the registry from a repository checkout with the evaluation extra. The [source adapters](../rotquant/eval/suite_sources.py) pin every Hub commit, configuration and split. Run `uv run --extra eval python -m scripts.verification_suite list` for the machine-readable registry. Dataset licences reflect the corresponding Hub cards. MATH-500 and this RULER variant lack a card licence declaration. Check upstream terms before use or redistribution. Keep input and label files private.

These are RotQuant subsets with a documented scoring protocol. Public tasks may have appeared in pretraining. Reserve confirmation for one locked pair of models and use only selection results to propose experiments.

## Text for automatic compression

```bash
uv run --extra eval python -m scripts.verification_suite corpus wikitext \
  --count 12 --batch 0 --output runs/text-001
uv run --extra eval python -m rotquant recipe recipes/local-dense.json \
  --model ./models/my-decoder --data runs/text-001/development.jsonl \
  --holdout-data runs/text-001/confirmation.jsonl --holdout-ledger runs/text.sqlite3
```

`--count` is the number of distinct documents **per role**. [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) uses complete articles from train, validation and test for calibration, selection and confirmation respectively. [C4](https://huggingface.co/datasets/allenai/c4) English validation and [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) sample-10BT training text use a deterministic three-way hash partition. The exporter excludes duplicate normalised text and repeated URLs in each stream. It advances only the confirmation batch. Keep count and minimum length fixed when incrementing `--batch`. The [compression SDK](compression_sdk.md) enforces reuse checks on tokenised documents and windows.

For the published Qwen4 hybrids use the dedicated [Qwen4 fidelity protocol](qwen4_fidelity.md). It also excludes historical C4 shards, shared spans and earlier calibration inputs.

## Compare a pair of predictions

```bash
uv run --extra eval python -m scripts.verification_suite prepare banking77 clinc150 bfcl api_bank \
  --role selection --count 8 --ledger runs/tasks.sqlite3 --output runs/decisions-001
```

Keep the printed SHA-256 as `PIN`. The output contains the following files.

- `manifest.json` binds the protocol, upstream revisions, roles, counts, model pins and hashes.
- `prompts.jsonl` contains only IDs, task names, prompts and optional choices or relative image paths. Give this file to model adapters.
- `cases.jsonl` contains references for grading. Do not include it in a model prompt or optimisation input.
- `images/` contains content-addressed PNG files for visual tasks.

A model adapter writes one JSON object per ID in any order. Use `{"id":"...","probabilities":[0.2,0.8]}` in option order for typed decisions or `{"id":"...","text":"2","truncated":false}` for text. Generated choice indices start at **1**. The internal reference index starts at 0. The scorer also accepts unique exact option text. Integer indices take precedence. Truncation counts as a miss.

For example, use the selection `prompts.jsonl` with the Clef experiment to obtain `teacher.jsonl` and `candidate.jsonl`. Score them with the same ledger.

```bash
uv run --extra eval python -m scripts.verification_suite score \
  --suite runs/decisions-001 --pin "$PIN" --ledger runs/tasks.sqlite3 \
  --teacher runs/clef-trial/teacher.jsonl --candidate runs/clef-trial/candidate.jsonl \
  --output runs/clef-trial/task-report.json
```

The Python API accepts a callback for an existing runtime. For instance, a typed decision predictor can wrap a local function that returns a probability per option.

```python
from rotquant.eval import suite

batch = suite.prepare(
    ["banking77"], output="runs/selection-002", ledger="runs/tasks.sqlite3",
    count=77, role="selection",
)
inputs = {"suite": batch["directory"], "pin": batch["pin"]}
for name, classify in (("teacher", classify_original), ("candidate", classify_export)):
    suite.predict(
        **inputs, output=f"runs/selection-002/{name}.jsonl",
        predictor=lambda case, call=classify: {
            "probabilities": call(case["prompt"], case["options"])
        },
    )
report = suite.score(
    **inputs, teacher="runs/selection-002/teacher.jsonl",
    candidate="runs/selection-002/candidate.jsonl",
    ledger="runs/tasks.sqlite3", output="runs/selection-002/report.json",
)
```

## Confirmation and isolation

At preparation time set `--role confirmation --teacher-sha256 "$TEACHER" --candidate-sha256 "$EXPORT"` with the actual model manifest digests. Each corresponding prediction row must include `model_sha256`. In Python pass `model_sha256=` to `suite.predict`. The adapter is responsible for verifying the loaded weights. The suite checks the declared model identities, case IDs, complete coverage, image content, data integrity and the original SQLite reservation.

Selection and confirmation are partitioned by stable input hashes. Cases sharing the same source document, image or API-Bank dialogue are grouped. The ledger reserves case aliases during preparation. A confirmation can be scored once, including across copies of the same run directory when using the shared ledger. A failed scoring attempt can consume a reservation. Advance `--batch` and use a new output path for each independent confirmation. Exhaustion fails explicitly. Related paraphrases can still span partitions.

## What each score means

| Tasks | Protocol |
| --- | --- |
| [gsm8k](https://huggingface.co/datasets/openai/gsm8k), [math500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Final numeric line beginning with `####` for GSM8K. Exact final LaTeX for MATH-500, without symbolic equivalence. |
| [arc](https://huggingface.co/datasets/allenai/ai2_arc), [mmlu_pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | ARC-Challenge and MMLU-Pro test choices. |
| [banking77](https://huggingface.co/datasets/PolyAI/banking77), [clinc150](https://huggingface.co/datasets/clinc/clinc_oos) | Intent accuracy and macro-F1 over observed or predicted classes. Round-robin sampling across intents, including CLINC's out-of-scope category. |
| [bfcl](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard), [api_bank](https://huggingface.co/datasets/liminghao1630/API-Bank) | Tool selection only on BFCL v3 multiple and API-Bank level 1 with multiple available tools. No tool execution or argument grading. |
| [longbench](https://huggingface.co/datasets/zai-org/LongBench-v2), [ruler](https://huggingface.co/datasets/lighteval/RULER-8192-Qwen-3) | LongBench v2 choice accuracy and RULER NIAH single-key retrieval on the Qwen-3 8K variant. Record actual token counts for each model. |
| [mmmu](https://huggingface.co/datasets/MMMU/MMMU), [mathvista](https://huggingface.co/datasets/AI4Math/MathVista), [docvqa](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA) | MMMU Accounting validation choices or exact free answers, MathVista testmini exact answers, DocVQA validation ANLS. |
| [cruxeval_o](https://huggingface.co/datasets/cruxeval-org/cruxeval) | Existing bounded typed-literal checker. The model predicts output without executing code. |
| [humaneval](https://huggingface.co/datasets/openai/openai_humaneval), [mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp), [ifeval](https://huggingface.co/datasets/google/IFEval) | Use an isolated external runner for code pass@1 or strict prompt-level IFEval. Supply `id`, Boolean `passed` and identical `grader_sha256` for both arms. The suite imports these grades and never executes generated programs. |

Each task reports teacher and candidate scores, paired change, case-level 95% bootstrap interval and regression counts. Scores and deltas are fractions. Typed predictions additionally report top-1 agreement, teacher KL in nats, ten-bin expected calibration error and Brier score. Lost probability support produces `infinite_kl: true` and a null KL value. A small sample is a mechanics check. Decide task thresholds and sample sizes before the full comparison.
