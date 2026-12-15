"""A pinned warm start must preserve the exact quantised fit and source identity."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from rotquant.auto_bank import VariantBank
from rotquant.auto_prior import import_prior, prior_vocabulary
from rotquant.checkpoint import save_packed_checkpoint
from rotquant.vocabulary import VocabularyConfig, install_packed_vocabulary, quantize_vocabulary


@pytest.fixture
def prior(tmp_path, request):
    tf = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from safetensors import safe_open
    from safetensors.torch import save_file

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        config = tf.LlamaConfig(
            vocab_size=65,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        source = tf.AutoModelForCausalLM.from_config(config, dtype=torch.float16).eval()
        donor = copy.deepcopy(source)
        selected, samples, expected = {}, {}, {}
        bank = VariantBank(tmp_path / "bank", "sample-and-model")
        shared = getattr(request, "param", False)
        for projection, bits in (("gate_proj", 3), ("up_proj", 5)):
            name = "model.layers.0.mlp." + projection
            layer = selected[name] = source.get_submodule(name)
            x = samples[name] = torch.randn(15, layer.in_features)
            (expected[name],) = bank.fit(
                name, layer, (bits,), seed=31 if shared else bits, group_size=128, activations=x
            )
            donor.set_submodule(name, bank.load(expected[name]))
        if shared:
            mlp = donor.model.layers[0].mlp
            mlp.up_proj.act_rotation = mlp.gate_proj.act_rotation
        owner = quantize_vocabulary(
            source.get_input_embeddings().weight, VocabularyConfig(bits=6, chunk_rows=32)
        )
        owner.projection_mode = "dense_equivalent"
        install_packed_vocabulary(donor, owner)
        root = tmp_path / "prior"
        saved = save_packed_checkpoint(donor, root, model_loader="causal_lm")
        save_file(samples, tmp_path / "sample.safetensors")
    with safe_open(tmp_path / "sample.safetensors", framework="pt") as sample:
        yield SimpleNamespace(
            path=root,
            digest=saved["manifest_sha256"],
            source=source,
            selected=selected,
            donor=donor,
            bank=bank,
            expected=expected,
            sample=sample,
            settings=SimpleNamespace(vocabulary="auto"),
        )


def _import(p, **kwargs):
    return import_prior(
        p.path,
        kwargs.get("digest", p.digest),
        p.source,
        p.bank,
        p.sample,
        kwargs.get("selected", p.selected),
        lambda: None,
        kwargs.get("progress", lambda _: None),
    )


@pytest.mark.parametrize("prior", [False, True], indirect=True, ids=["independent", "shared"])
@torch.no_grad()
def test_prior_exact_rescore_reuse_and_tied_vocabulary(prior, monkeypatch):
    progress = []
    variants = _import(prior, progress=progress.append)
    assert progress and variants.keys() == prior.expected.keys()
    for name, variant in variants.items():
        original = prior.expected[name]
        assert variant.key != original.key
        assert (variant.score, variant.bits, variant.nbytes) == (
            original.score,
            original.bits,
            original.nbytes,
        )
        assert prior.source.get_submodule(name) is prior.selected[name]
        restored = prior.bank.load(variant)
        expected = prior.donor.get_submodule(name)
        assert torch.equal(restored.act_rotation.signs, expected.act_rotation.signs)
        for field in ("scales", "scale_steps", "scale_offsets"):
            assert torch.equal(getattr(restored.qweight, field), getattr(expected.qweight, field))
        assert torch.equal(restored.qweight.packed.data, expected.qweight.packed.data)
        assert torch.equal(restored.qweight.codebook.centroids, expected.qweight.codebook.centroids)

    monkeypatch.setattr("rotquant.auto_prior._score_prior", lambda *_: pytest.fail("rescored"))
    assert _import(prior) == variants
    report = prior_vocabulary(prior.path, prior.digest, prior.source, prior.settings)
    expected_owner = prior.donor.get_input_embeddings().owner
    assert report == {
        "mode": 6,
        "packed_bytes": expected_owner.packed_bytes(),
        "fingerprint": expected_owner.fingerprint,
    }
    owner = prior.source.get_input_embeddings().owner
    assert owner is prior.source.get_output_embeddings().owner
    assert owner.projection_mode == expected_owner.projection_mode
    for name, variant in variants.items():
        prior.source.set_submodule(name, prior.bank.load(variant))
    ids = torch.tensor([[1, 2, 32, 64]])
    assert torch.equal(prior.source(ids).logits, prior.donor(ids).logits)


def test_prior_rejects_unpinned_partial_and_different_source(prior):
    with pytest.raises(ValueError, match="pinned"):
        _import(prior, digest=None)
    with pytest.raises(ValueError, match="manifest"):
        _import(prior, digest="0" * 64)
    with pytest.raises(ValueError, match="coverage"):
        _import(prior, selected={})
    embedding = prior.source.get_input_embeddings()
    with torch.no_grad():
        embedding.weight[0, 1] += 1
    with pytest.raises(ValueError, match="vocabulary"):
        _import(prior)
    with pytest.raises(ValueError, match="vocabulary"):
        prior_vocabulary(prior.path, prior.digest, prior.source, prior.settings)
    assert prior.source.get_input_embeddings() is embedding
    assert prior.source.get_output_embeddings().weight is embedding.weight


def test_prior_rechecks_packed_integrity_before_cache_reuse(prior):
    _import(prior)
    with (prior.path / "rotquant_packed.safetensors").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="integrity"):
        _import(prior)
    with pytest.raises(ValueError, match="integrity"):
        prior_vocabulary(prior.path, prior.digest, prior.source, prior.settings)
