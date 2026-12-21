"""Create an untrained, synthetic Llama and development text for Studio's CPU example."""

import json
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

DOCUMENTS = (
    (
        "calibration",
        (
            "The morning train leaves the city at nine. It crosses the old bridge and stops "
            "at a small station beside the river."
        ),
    ),
    (
        "calibration",
        (
            "A baker opens the shop before sunrise. She puts fresh bread on the counter "
            "and writes the price of each loaf on a card."
        ),
    ),
    (
        "selection",
        (
            "On the way home from the station a child sees a red boat. The boat turns "
            "under the bridge and follows the river to the sea."
        ),
    ),
    (
        "selection",
        (
            "At the market a farmer sells apples and pears. A visitor buys two pears "
            "and a loaf of bread for the train ride home."
        ),
    ),
)


def _save_model(path: Path) -> None:
    import torch
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    words = pre_tokenizers.Whitespace()
    vocabulary = {word for _, text in DOCUMENTS for word, _ in words.pre_tokenize_str(text.lower())}
    tokens = ["<unk>", "<s>", "</s>", "<pad>", *sorted(vocabulary)]
    tokenizer = Tokenizer(
        models.WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token="<unk>")
    )
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = words
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        model_max_length=128,
    )
    config = LlamaConfig(
        vocab_size=len(fast),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        pad_token_id=fast.pad_token_id,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(3)
        LlamaForCausalLM(config).save_pretrained(path)
    fast.save_pretrained(path)


def create_example() -> dict[str, str]:
    runs = Path.cwd() / "runs"
    examples = runs / "studio-examples"
    for folder in (runs, examples):
        if folder.is_symlink():
            raise ValueError(f"Expected a local example directory at {folder}")
        folder.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="example-", dir=examples))
    model = root / "synthetic-llama"
    data = root / "development.jsonl"
    recipe = root / "recipe.json"
    _save_model(model)
    with data.open("x", encoding="utf-8") as stream:
        for role, text in DOCUMENTS:
            print(json.dumps({"split": role, "text": text}), file=stream)
    specification = {
        "format": "rotquant-recipe-v1",
        "model": f"./{model.name}",
        "data": data.name,
        "output_root": "results",
        "cache_dir": "cache",
        "offline": True,
        "settings": {
            "target_device": "cpu",
            "dtype": "float32",
            "bits": [3, 4],
            "group_size": 16,
            "rotation_trials": 1,
            "refine_sites": 0,
            "context_length": 32,
            "eval_length": 32,
            "calibration_tokens": 32,
            "teacher_top_k": 8,
            "kv_cache": "fp16",
            "history": False,
            "max_ppl_increase": 0.02,
            "compute_budget": 120,
        },
    }
    with recipe.open("x", encoding="utf-8") as stream:
        print(json.dumps(specification, indent=2), file=stream)
    return {
        "format": "rotquant-studio-example-v1",
        "model": str(model),
        "data": str(data),
        "recipe": str(recipe),
    }


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    # Studio treats stdout as one machine-readable receipt.
    with redirect_stdout(sys.stderr):
        receipt = create_example()
    print(json.dumps(receipt))
