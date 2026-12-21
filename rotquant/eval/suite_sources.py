"""Versioned public data sources and input adapters for RotQuant verification.

The licence strings are the Hub card declarations. No benchmark text, model
response, grader or dataset script is executed by this loader.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    license: str | None
    config: str
    split: str
    metric: str


# A split is the upstream source, independent of the RotQuant evaluation role.
SOURCES = {
    "wikitext": Source(
        "Salesforce/wikitext",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "CC-BY-SA-3.0, GFDL",
        "wikitext-2-raw-v1",
        "test",
        "corpus",
    ),
    "c4": Source(
        "allenai/c4",
        "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
        "ODC-By",
        "en",
        "validation",
        "corpus",
    ),
    "fineweb": Source(
        "HuggingFaceFW/fineweb",
        "9bb295ddab0e05d785b879661af7260fed5140fc",
        "ODC-By",
        "sample-10BT",
        "train",
        "corpus",
    ),
    "gsm8k": Source(
        "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "MIT", "main", "test", "numeric"
    ),
    "math500": Source(
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        None,
        "default",
        "test",
        "exact",
    ),
    "arc": Source(
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "CC-BY-SA-4.0",
        "ARC-Challenge",
        "test",
        "choice",
    ),
    "mmlu_pro": Source(
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "MIT",
        "default",
        "test",
        "choice",
    ),
    "banking77": Source(
        "PolyAI/banking77",
        "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
        "CC-BY-4.0",
        "default",
        "test",
        "intent",
    ),
    "clinc150": Source(
        "clinc/clinc_oos",
        "155b9c710419136e17307b80d0a13e68cd46b4ec",
        "CC-BY-3.0",
        "plus",
        "test",
        "intent",
    ),
    "bfcl": Source(
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "Apache-2.0",
        "BFCL_v3_multiple",
        "multiple",
        "tool_selection",
    ),
    "api_bank": Source(
        "liminghao1630/API-Bank",
        "12e8158b7628c168f07e8f31fbbe3445e99f44cf",
        "MIT",
        "test-data/level-1-api.json",
        "level-1-api",
        "tool_selection",
    ),
    "longbench": Source(
        "zai-org/LongBench-v2",
        "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9",
        "Apache-2.0",
        "default",
        "train",
        "choice",
    ),
    "ruler": Source(
        "lighteval/RULER-8192-Qwen-3",
        "20332844dad052074010dc43056402f179ee2be2",
        None,
        "default",
        "niah_single_1",
        "exact",
    ),
    "mathvista": Source(
        "AI4Math/MathVista",
        "2b6ad69445fbb5695c9b165475e8decdbeb97747",
        "CC-BY-SA-4.0",
        "default",
        "testmini",
        "exact",
    ),
    "docvqa": Source(
        "lmms-lab-encoder/DocVQA",
        "539088ef8a8ada01ac8e2e6d4e372586748a265e",
        "Apache-2.0",
        "DocVQA",
        "validation",
        "anls",
    ),
    "mmmu": Source(
        "MMMU/MMMU",
        "876ce5cb130f7f7e290ce4d9984357737d4db5cf",
        "Apache-2.0",
        "Accounting",
        "validation",
        "visual_answer",
    ),
    "cruxeval_o": Source(
        "cruxeval-org/cruxeval",
        "b96af0450242eb4da433032b90998f25588a5d0f",
        "MIT",
        "default",
        "test",
        "typed_literal",
    ),
    "ifeval": Source(
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "Apache-2.0",
        "default",
        "train",
        "external_prompt_strict",
    ),
    "humaneval": Source(
        "openai/openai_humaneval",
        "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "MIT",
        "openai_humaneval",
        "test",
        "external_pass_at_1",
    ),
    "mbpp": Source(
        "google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "CC-BY-4.0",
        "full",
        "test",
        "external_pass_at_1",
    ),
}


def _raw_rows(source):
    from huggingface_hub import hf_hub_download

    def fetch(name):
        return Path(
            hf_hub_download(source.repo, name, revision=source.revision, repo_type="dataset")
        )

    if source.metric == "tool_selection" and source.split == "multiple":
        name = source.config + ".json"
        with fetch(name).open() as prompts, fetch("possible_answer/" + name).open() as labels:
            for a, b in zip(prompts, labels, strict=True):
                item, truth = json.loads(a), json.loads(b)
                if item["id"] != truth["id"] or len(truth["ground_truth"]) != 1:
                    raise ValueError("BFCL prompt or label mismatch")
                yield {**item, "correct_tool": next(iter(truth["ground_truth"][0]))}
    else:
        for row in json.loads(fetch(source.config).read_bytes()):
            # The tool-selection probe excludes trivial single-option questions.
            names = [
                json.loads(line)["name"]
                for line in row["instruction"].splitlines()
                if line.lstrip().startswith('{"name":')
            ]
            if not names:
                raise ValueError("No API-Bank schema found")
            if len(names) > 1:
                yield dict(row, options=names)


def load_rows(task, *, split=None):
    """Read the exact revision. Streaming limits large corpora and image downloads."""
    from datasets import load_dataset

    src = SOURCES[task]
    if task in {"bfcl", "api_bank"}:
        yield from _raw_rows(src)
        return
    ds = load_dataset(
        src.repo, src.config, revision=src.revision, split=split or src.split, streaming=True
    )
    if task == "wikitext":
        from ..auto_eval import _wiki_articles

        for text in _wiki_articles(ds, lambda: None):
            yield {"text": text}
        return
    if src.metric == "intent":
        key = "intent" if task == "clinc150" else "label"
        options = list(ds.features[key].names)
        if len(options) != (151 if task == "clinc150" else 77):
            raise ValueError("Unexpected intent vocabulary")
        for row in ds:
            yield dict(row, options=options, answer=row[key])
        return
    yield from ds


def adapt(task, row):
    """Return (prompt, expected value, optional options, image objects, source group)."""
    options, images, group = None, [], None
    if task in {"gsm8k", "cruxeval_o", "ifeval"}:
        # Use the same guarded zero-shot protocol as the original public task run.
        from scripts.public_task_suite import make_item

        item = make_item(task, row, 0)
        prompt, answer = item["prompt"], item.get("oracle", item.get("answer"))
    elif task == "math500":
        prompt, answer = row["problem"] + "\nReturn just the final answer in LaTeX.", row["answer"]
    elif task == "arc":
        prompt, options = row["question"], row["choices"]["text"]
        answer = row["choices"]["label"].index(row["answerKey"])
    elif task == "mmlu_pro":
        prompt, options, answer = row["question"], row["options"], row["answer_index"]
    elif task in {"banking77", "clinc150"}:
        prompt, options, answer = row["text"], row["options"], row["answer"]
    elif task == "bfcl":
        options = [x["name"] for x in row["function"]]
        prompt = (
            row["question"][0][0]["content"] + "\n" + json.dumps(row["function"], sort_keys=True)
        )
        answer = options.index(row["correct_tool"])
    elif task == "api_bank":
        prompt = row["instruction"] + "\n" + row["input"]
        options = row["options"]
        match = re.search(r"\[([A-Za-z0-9_]+)\(", row["expected_output"])
        if not match:
            raise ValueError("Unrecognised API-Bank request")
        answer, group = options.index(match[1]), row["file"]
    elif task == "longbench":
        prompt = row["context"] + "\n" + row["question"]
        options = [row["choice_" + letter] for letter in "ABCD"]
        answer, group = "ABCD".index(row["answer"]), row["context"]
    elif task == "ruler":
        prompt, answer = row["input"], row["outputs"]
        if len(answer) != 1:
            raise ValueError("Expected a single retrieval target")
    elif task == "mathvista":
        prompt, images, answer = row["query"], [row["decoded_image"]], row["answer"]
    elif task == "docvqa":
        prompt, images, answer = row["question"], [row["image"]], row["answers"]
        group = row["docId"]
    elif task == "mmmu":
        prompt, answer = row["question"], row["answer"]
        images = [row[f"image_{i}"] for i in range(1, 8) if row.get(f"image_{i}") is not None]
        if row["question_type"] == "multiple-choice":
            options = ast.literal_eval(row["options"])
            answer = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".index(answer)
    elif task == "humaneval":
        prompt, answer = row["prompt"], {k: row[k] for k in ("task_id", "entry_point", "test")}
    elif task == "mbpp":
        prompt = row["text"]
        answer = {k: row[k] for k in ("task_id", "test_list", "test_setup_code")}
    else:
        raise ValueError(f"No task adapter for {task}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing prompt")
    if options is not None:
        if (
            not isinstance(options, list)
            or len(options) < 2
            or any(not isinstance(x, str) or not x.strip() for x in options)
            or type(answer) is not int
            or not 0 <= answer < len(options)
        ):
            raise ValueError(f"Invalid choice labels in {task}")
    elif not answer:
        raise ValueError("Missing reference answer")
    return prompt, answer, options, images, group
