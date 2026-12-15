"""Compare the streamed evaluator to an actual two-layer hybrid HF forward pass."""

import copy
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rotquant.checkpoint import save_packed_checkpoint
from rotquant.linear import QuantLinear
from rotquant.quantize import QuantConfig
from rotquant.rotate import RandomizedHadamard
from rotquant.vocabulary import VocabularyConfig, install_packed_vocabulary, quantize_vocabulary
from scripts.preflight_packed_validation import tiny_model
from scripts.qwen35_mixed_budget import Bank, assemble
from scripts.qwen35_mixed_eval import (
    evaluate,
    forward_layer,
    nll_per_document,
    packed_vocabulary,
    prepare_layer,
    summarise,
)


@pytest.fixture
def source():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(833)
        model = tiny_model(dtype=torch.float16)
    assert model.config.text_config.layer_types == ["linear_attention", "full_attention"]
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    return model


def _documents(rows):
    return [{"input_ids": row.tolist(), "source_row": 12 + i} for i, row in enumerate(rows)]


def _hf_nll(model, ids):
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    # Take the next-token log probabilities directly, without the evaluator's CE path.
    targets = ids[:, 1:, None]
    nll = -logits[:, :-1].float().log_softmax(-1).gather(-1, targets).squeeze(-1)
    return nll.double().mean(-1)


def _check_scores(scores, expected, ids):
    assert scores["tokens"] == ids.numel() - len(ids)
    assert scores["source_rows"] == list(range(12, 12 + len(ids)))
    assert scores["document_nll"] == pytest.approx(expected.tolist(), abs=1e-6)
    assert scores["nll"] == pytest.approx(expected.mean().item(), abs=1e-6)
    assert scores["ppl"] == pytest.approx(math.exp(expected.mean().item()), rel=1e-6)


@torch.inference_mode()
def test_streamed_fp16_matches_direct_hf_across_doc_and_logit_chunks(source):
    rng = torch.Generator().manual_seed(27)
    rows = {
        "short": torch.randint(1, 125, (3, 13), generator=rng),
        "long": torch.randint(1, 125, (3, 73), generator=rng),
    }
    scores = evaluate(
        source.config.text_config,
        {name: _documents(ids) for name, ids in rows.items()},
        source=SimpleNamespace(get_tensor=source.state_dict().__getitem__),
        device="cpu",
        max_batch_tokens=30,
    )
    for name, ids in rows.items():
        _check_scores(scores["fp16"][name], _hf_nll(source, ids), ids)


@torch.inference_mode()
def test_suffix_never_changes_the_prefix_in_either_streamed_layer(source):
    text = source.model.language_model
    ids = torch.arange(1, 33).repeat(2, 1)
    ids[1, 17:] += 49
    x = text.embed_tokens(ids)
    state = source.state_dict()
    for i in range(text.config.num_hidden_layers):
        layer = prepare_layer(text.config, i, state.__getitem__, {}, "cpu")
        x = forward_layer(layer, text.rotary_emb, x, batch=2)
        assert torch.equal(x[0, :17], x[1, :17])
        assert not torch.equal(x[0, 17:], x[1, 17:])
    expected = text(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    torch.testing.assert_close(text.norm(x), expected.last_hidden_state, rtol=0, atol=0)


def _save_donor(source, owner, bits, path):
    model = copy.deepcopy(source)
    install_packed_vocabulary(model, owner)
    config = QuantConfig(bits=bits, group_size=128, scale_bits=8)
    # Include GDN, a paired MLP and full-attention projections. Every matrix
    # has distinct signs, including matrices sharing the same input tensor.
    names = [
        "0.linear_attn.in_proj_qkv",
        "0.mlp.gate_proj",
        "0.mlp.up_proj",
        "1.self_attn.q_proj",
        "1.self_attn.k_proj",
        "1.mlp.down_proj",
    ]
    for i, key in enumerate(names):
        parent, attr = key.rsplit(".", 1)
        module = model.model.language_model.layers.get_submodule(parent)
        linear = getattr(module, attr)
        rotation = RandomizedHadamard(linear.in_features, block=128, seed=bits * 100 + i)
        setattr(module, attr, QuantLinear.from_linear(linear, config, weight_rotation=rotation))
    save_packed_checkpoint(model, path, model_loader="multimodal_lm")
    return model.eval()


@torch.no_grad()
def test_streamed_mixed_donors_match_packed_hf_and_shared_vocabulary(source, tmp_path):
    owner = quantize_vocabulary(
        source.get_input_embeddings().weight, VocabularyConfig(bits=6, chunk_rows=32, seed=42)
    )
    owner.projection_mode = "dense_equivalent"
    paths = {f"w{bits}": tmp_path / f"w{bits}" for bits in (3, 4)}
    w3, w4 = (_save_donor(source, owner, bits, paths[f"w{bits}"]) for bits in (3, 4))
    ids = torch.tensor([[1, 32, 31, 64, 32, 96, 128], [128, 98, 31, 99, 64, 1, 32]])
    expected_w4 = _hf_nll(w4, ids)
    with Bank(paths) as bank:
        table = packed_vocabulary(bank)
        assert torch.equal(table[ids], owner.lookup(ids))
        hidden = source.get_input_embeddings()(ids)
        torch.testing.assert_close(
            F.linear(hidden, table), owner.project(hidden), atol=1e-5, rtol=0
        )
        baseline = dict.fromkeys(bank.specs["w4"], "w4")
        mixed = dict(baseline)
        for key in mixed:
            if key.endswith(("in_proj_qkv", "gate_proj", "k_proj", "down_proj")):
                mixed[key] = "w3"
                parent, attr = key.rsplit(".", 1)
                setattr(w4.get_submodule(parent), attr, w3.get_submodule(key))
        expected_mixed = _hf_nll(w4, ids)
        assert not torch.allclose(expected_w4, expected_mixed)
        with pytest.raises(ValueError, match='exactly'):
            assemble(bank, {}, tmp_path/'incomplete')
        assembled = tmp_path/'assembled'
        assemble(bank, mixed, assembled)
        with Bank({'w4': assembled}) as saved:
            assert torch.equal(packed_vocabulary(saved), table)
            for name, donor in mixed.items():
                original, signs = bank.matrix(donor, name)
                restored, stored_signs = saved.matrix('w4', name)
                assert torch.equal(signs, stored_signs)
                assert torch.equal(original.dequantize(), restored.dequantize())
        actual = evaluate(
            source.config.text_config,
            {"test": _documents(ids)},
            device="cpu",
            bank=bank,
            recipes={"mixed": mixed, "w4": baseline},
            source=SimpleNamespace(get_tensor=source.state_dict().__getitem__),
            max_batch_tokens=7,
        )
    _check_scores(actual["fp16"]["test"], _hf_nll(source, ids), ids)
    _check_scores(actual["w4"]["test"], expected_w4, ids)
    _check_scores(actual["mixed"]["test"], expected_mixed, ids)


def test_next_token_alignment_and_token_weighted_perplexity():
    docs = _documents([torch.tensor([1, 0]), torch.tensor([0, 1, 0, 1])])
    losses = []
    for doc in docs:
        ids = torch.tensor([doc["input_ids"]])
        losses.extend(nll_per_document(torch.eye(2)[ids], ids, torch.eye(2), chunk=1))
    assert losses == pytest.approx([math.log1p(math.e)] * 2)
    metrics = summarise(docs, [1.0, 2.0])
    assert metrics["tokens"] == 4
    assert metrics["ppl"] == pytest.approx(math.exp(1.75))


def test_rejects_noncausal_unmasked_backend(source):
    config = source.config.text_config
    config._attn_implementation = "eager"
    with pytest.raises(ValueError, match="SDPA"):
        evaluate(config, {}, device="cpu", source=source)


def test_rejects_ignored_labels_untied_weights_and_non_fp16_source(source):
    config = source.config.text_config
    rows = {"test": _documents(torch.tensor([[1, -100]]))}
    with pytest.raises(ValueError, match="token IDs"):
        evaluate(config, rows, device="cpu", source=source)
    rows["test"][0]["input_ids"] = [1, 3]
    state = source.state_dict()
    with pytest.raises(ValueError, match="original FP16"):
        evaluate(config, rows, device="cpu", source=SimpleNamespace(get_tensor=lambda k: state[k].float()))
    config.tie_word_embeddings = False
    with pytest.raises(ValueError, match="tied vocabulary"):
        evaluate(config, rows, device="cpu", source=source)
