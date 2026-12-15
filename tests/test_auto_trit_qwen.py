"""Offline hybrid Qwen3.5 round trip with two distinct PTQ1_0 vocabulary owners."""

import json
import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from rotquant import auto
from rotquant.auto_bank import VariantBank
from rotquant.checkpoint import load_packed_model, verify_checkpoint
from rotquant.trit_vocab import TritEmbedding, TritHead
from rotquant.trits import TritLinear


def _source(path):
    pytest.importorskip("transformers.models.qwen3_5")
    pytest.importorskip("safetensors")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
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
        tie_word_embeddings=False,
        eos_token_id=96,
        pad_token_id=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(104)
        model = Qwen3_5ForCausalLM(config).eval()
        assert model.lm_head.weight is not model.get_input_embeddings().weight
        model.save_pretrained(path)
    backend = Tokenizer(models.WordLevel({f"t{i}": i for i in range(97)}, unk_token="t0"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="t0", pad_token="t0", eos_token="t96"
    ).save_pretrained(path)


def test_auto_ternary_untied_qwen_roundtrip_and_new_scalar_width(tmp_path, monkeypatch):
    source = tmp_path / "source"
    _source(source)
    data = tmp_path / "data.jsonl"
    cases = {
        split: [1 + (i * 7 + offset * 11) % 95 for i in range(32 if split == "long_test" else 16)]
        for offset, split in enumerate(("calibration", "selection", "test", "long_test"))
    }
    data.write_text(
        "\n".join(
            json.dumps({"split": split, "text": " ".join(f"t{i}" for i in ids)})
            for split, ids in cases.items()
        )
    )
    settings = auto.CompressionConfig(
        bits=("ternary",),
        vocabulary="ternary",
        target_device="cpu",
        dtype="float16",
        group_size=32,
        calibration_tokens=8,
        rotation_trials=1,
        refine_sites=0,
        max_trials=1,
        context_length=32,
        eval_length=32,
        kv_cache="fp16",
        max_ppl_increase=1.0,
        max_bytes=2_000_000,
    )

    def run(name, config):
        return auto.compress(
            source,
            data=data,
            settings=config,
            output_dir=tmp_path / name,
            cache_dir=tmp_path / "bank",
            local_files_only=True,
        )

    prompt = torch.tensor([cases["test"]])
    saved_logits = []
    save = auto.save_packed_checkpoint

    def capture(model, *args, **kwargs):
        with torch.inference_mode():
            saved_logits.append(model(input_ids=prompt, use_cache=False).logits.clone())
        return save(model, *args, **kwargs)

    monkeypatch.setattr(auto, "save_packed_checkpoint", capture)
    report = run("ternary", settings)
    assert report["qualified"] and report["status"] == "passed"
    assert report["calibration"]["fitted"] == report["projections"] > 0
    assert report["vocabulary"]["mode"] == "ptq1_0"
    assert report["vocabulary"]["tied"] is False
    assert report["vocabulary"]["packed_bytes"] == 2 * (97 * 28 + 64)
    assert report["costs"]["minimum_tensor_bytes"] == report["plan"]["minimum_tensor_bytes"]
    output = tmp_path / "ternary"
    lock = json.loads((output / "selection-lock.json").read_text())
    assert {entry["format"] for entry in lock["projections"].values()} == {"ptq1_0"}
    manifest = verify_checkpoint(output / "model", expected_manifest_sha256=lock["manifest_sha256"])
    assert manifest["format_version"] == 4 and not manifest["quantized_modules"]
    trits = manifest["trits"]
    assert trits["encoding"] == "ptq1_0" and trits["vocabulary"]["tied"] is False
    assert trits["vocabulary"]["embedding"]["name"] == "model.embed_tokens"
    assert trits["vocabulary"]["head"]["name"] == "lm_head"
    assert {item["name"] for item in trits["modules"]} == set(lock["projections"])
    model = load_packed_model(output / "model", device="cpu", dtype=torch.float16, fallback=False)
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    assert isinstance(embedding, TritEmbedding) and isinstance(head, TritHead)
    assert embedding.owner is not head.owner
    assert not torch.equal(embedding.owner.blocks, head.owner.blocks)
    packed = [m for m in model.modules() if isinstance(m, TritLinear)]
    assert len(packed) == report["projections"] + 2
    assert all(m._fp_cache is None and m.blocks.dtype == torch.uint8 for m in packed)
    with torch.inference_mode():
        for split in ("test", "long_test"):
            ids = torch.tensor([cases[split]])
            logits = model(input_ids=ids, use_cache=False).logits
            assert torch.isfinite(logits).all()
            if split == "test":
                torch.testing.assert_close(logits, saved_logits[0], rtol=0, atol=0)
            nll = F.cross_entropy(logits[0, :-1].float(), ids[0, 1:]).item()
            held = report["held_out"][split]
            assert held["passed"] and held["tokens"] == ids.numel() - 1
            assert held["ppl"] == pytest.approx(math.exp(nll), rel=1e-5)
        generated = model.generate(
            input_ids=prompt, do_sample=False, min_new_tokens=2, max_new_tokens=2
        )
        assert generated.shape == (1, prompt.shape[1] + 2)
        assert generated[0, -2].item() == saved_logits[0][0, -1].argmax().item()

    def no_repack(*args, **kwargs):
        pytest.fail("repacked an existing ternary projection or vocabulary tile")

    monkeypatch.setattr(VariantBank, "fit_ternary", no_repack)
    monkeypatch.setattr(TritLinear, "from_linear", no_repack)
    warm = run("mixed", replace(settings, bits=("ternary", 2)))
    assert warm["status"] == "regression_only" and not warm["qualified"]
    assert not warm["holdout"]["fresh"] and warm["calibration"]["sample_reused"]
    assert warm["calibration_key"] == report["calibration_key"]
    assert warm["calibration"]["reused"] == warm["calibration"]["fitted"] == report["projections"]
    assert warm["vocabulary"] == report["vocabulary"]
