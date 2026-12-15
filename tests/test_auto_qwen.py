"""Offline integration of the complete hybrid Qwen compression and cache path."""

import json

import pytest
import torch

from rotquant.auto import CompressionConfig, compress
from rotquant.checkpoint import verify_checkpoint


@pytest.mark.parametrize("policy", ["k4v4", "adaptive"])
def test_auto_compress_hybrid_qwen_reloads_and_probes_real_packed_kv(tmp_path, policy):
    pytest.importorskip("transformers.models.qwen3_5")
    pytest.importorskip("safetensors")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    source = tmp_path / "source"
    cfg = Qwen3_5TextConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=128,
        tie_word_embeddings=True,
        eos_token_id=96,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(104)
        model = Qwen3_5ForCausalLM(cfg).eval()
    model.save_pretrained(source)
    backend = Tokenizer(WordLevel({f"t{i}": i for i in range(97)}, unk_token="t0"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="t0", pad_token="t0", eos_token="t96"
    )
    tokenizer.save_pretrained(source)
    data = tmp_path / "documents.jsonl"
    documents = []
    for offset, split in enumerate(("calibration", "selection", "test", "long_test")):
        length = 64 if split == "long_test" else 32
        text = " ".join(f"t{1 + (i * 7 + offset * 11) % 95}" for i in range(length))
        documents.append(json.dumps({"split": split, "text": text}))
    data.write_text("\n".join(documents), encoding="utf-8")

    output = tmp_path / "run"
    report = compress(
        source,
        output_dir=output,
        cache_dir=tmp_path / "cache",
        local_files_only=True,
        data=data,
        settings=CompressionConfig(
            target_device="cpu",
            dtype="float16",
            bits=(4,),
            group_size=32,
            calibration_tokens=8,
            max_trials=1,
            rotation_trials=1,
            refine_sites=0,
            eval_length=64,
            context_length=64,
            kv_cache=policy,
            max_ppl_increase=0.2,
        ),
    )

    assert report["status"] == "passed" and report["qualified"]
    assert report["vocabulary"]["mode"] == 6
    assert report["held_out"]["test"]["tokens"] == 31
    assert report["held_out"]["long_test"]["tokens"] == 63
    assert report["cache_plan"]["kv_layers"] == report["cache_plan"]["recurrent_layers"] == 1
    lock = json.loads((output / "selection-lock.json").read_text())
    assert "model.layers.0.linear_attn.in_proj_qkv" in lock["projections"]
    assert "model.layers.1.self_attn.q_proj" in lock["projections"]
    verify_checkpoint(output / "model", expected_manifest_sha256=lock["manifest_sha256"])

    runtime = report["runtime"]
    assert runtime["policy"] == policy and runtime["passes_cache"]
    assert runtime["comparison"] == "paired" and not runtime["estimated"]
    assert runtime["prompt_tokens"] + runtime["decode_tokens"] == 64
    assert runtime["packed_tokens"] == 64 - 4 - 32
    if policy == "adaptive":
        assert runtime["cache_storage"]["codes"] == runtime["precision"]["code_bytes"]
        assert 2 <= runtime["precision"]["code_bits_per_element"] <= 3
        assert runtime["cache_storage"]["codes"] <= runtime["packed_tokens"] * 24
    else:
        assert runtime["cache_storage"]["codes"] == runtime["packed_tokens"] * 32
    assert runtime["cache_storage"]["non_kv"] > 0
    assert runtime["cache_bytes"] < runtime["dense"]["cache_bytes"]
    assert runtime["increase_vs_source"] == pytest.approx(
        runtime["perplexity"] / report["reference_probe"]["perplexity"] - 1
    )
